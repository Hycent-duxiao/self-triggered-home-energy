"""Hybrid SAC baseline over the joint modes of a masked hybrid action space.

This is the external Hybrid SAC comparison adapted to the masked hybrid interface
(:mod:`hybrid_space`). The actor has one joint categorical distribution over the
product of all factors' branches and one action-associated Gaussian parameter head
per powered branch.  Physical
and task feasibility and exact-alias masks are consumed, but a nonzero
command-deadband support restriction is deliberately *not* part of this baseline.

The discrete expectation is evaluated exactly for all joint modes.  The critic
receives a canonical representation consisting of the joint one-hot mode and
only the continuous parameters that the selected mode actually executes.
That representation removes inactive-parameter aliases without giving the
baseline the proposed disjoint-support policy.

Reference: Delalleau et al., "Discrete and Continuous Action Representation for
Practical RL in Video Games", AAAI RLG Workshop 2020 (Hybrid SAC).
"""

from __future__ import annotations

import copy
from typing import Any, ClassVar

import numpy as np
import torch as th
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F

from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.sac import SAC
from stable_baselines3.sac.policies import SACPolicy

from agents.common import attach_layout, constant, draw, mlp
from agents.fast_rl import min_q_candidates, polyak_update
from agents.recorded import RecordedLearning
from hybrid_space import HybridLayout


LOG_STD_MIN = -10.0
LOG_STD_MAX = 2.0


def joint_action_repr_dim(layout: HybridLayout) -> int:
    """Critic action: one-hot joint mode plus the parameter slots."""
    return layout.joint_count + layout.n_slots


def factor_mask_to_joint(layout: HybridLayout, mask: th.Tensor) -> th.Tensor:
    """Convert the per-factor branch masks to one joint-mode mask.

    The joint index is factor-major (first factor slowest), as in
    ``layout.joint_tuples``: the outer product followed by a row-major reshape.
    """
    if mask.ndim != 2 or mask.shape[1] != layout.mask_dim:
        raise ValueError(f'factor mask must have shape [batch, {layout.mask_dim}]')
    factors = th.split(mask, layout.branch_sizes, dim=1)
    joint = factors[0]
    for factor in factors[1:]:
        joint = (joint[:, :, None] * factor[:, None, :]).reshape(mask.shape[0], -1)
    if mask.device.type == 'cpu' and th.any(joint.sum(dim=1) < 0.5):   # on a GPU the question would take longer
        raise RuntimeError('each state must retain at least one feasible joint mode')
    return joint


class HybridSACActor(nn.Module):
    """One joint-mode categorical actor with one parameter head per powered branch."""

    def __init__(
        self,
        layout: HybridLayout,
        observation_space: spaces.Box,
        features_extractor: nn.Module,
        features_dim: int,
        hidden: list[int],
        activation: type[nn.Module],
    ):
        super().__init__()
        self.layout = layout
        obs_dim = int(np.prod(observation_space.shape))
        if obs_dim < layout.mask_dim:
            raise ValueError(
                f'Hybrid SAC observation is missing the final {layout.mask_dim} factor masks')
        self.features_extractor = features_extractor
        self.trunk, latent_dim = mlp(features_dim, hidden, activation)
        self.joint_logits = nn.Linear(latent_dim, layout.joint_count)
        self.power_mean = nn.Linear(latent_dim, layout.n_heads)
        self.power_log_std = nn.Linear(latent_dim, layout.n_heads)

        nn.init.zeros_(self.joint_logits.weight)
        nn.init.zeros_(self.joint_logits.bias)
        nn.init.zeros_(self.power_mean.weight)
        nn.init.zeros_(self.power_mean.bias)
        nn.init.zeros_(self.power_log_std.weight)
        nn.init.constant_(self.power_log_std.bias, -1.0)

        tuples = th.tensor(layout.joint_tuples, dtype=th.long)
        active_heads = th.zeros((layout.joint_count, layout.n_heads), dtype=th.float32)
        for head, (device, branch) in enumerate(layout.heads):
            active_heads[:, head] = (tuples[:, device] == branch).float()
        self.register_buffer('joint_tuples', tuples, persistent=False)
        self.register_buffer('active_heads', active_heads, persistent=False)
        self.register_buffer(
            'joint_one_hots', th.eye(layout.joint_count), persistent=False)

    def distribution_parameters(
        self, obs: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        flat_obs = obs.float().flatten(start_dim=1)
        latent = self.trunk(self.features_extractor(obs.float()))
        raw_logits = self.joint_logits(latent)
        joint_mask = factor_mask_to_joint(self.layout, self.layout.mask_tail(flat_obs))
        logits = raw_logits.masked_fill(joint_mask < 0.5, -1e9)
        mean = self.power_mean(latent)
        log_std = self.power_log_std(latent).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return logits, mean, log_std, joint_mask

    def _power_sample(
        self,
        mean: th.Tensor,
        log_std: th.Tensor,
        deterministic: bool,
        generator: th.Generator | None,
    ) -> tuple[th.Tensor, th.Tensor]:
        if deterministic:
            power = th.tanh(mean)
            return power, th.zeros_like(power)
        noise = th.randn(
            mean.shape, dtype=mean.dtype, device=mean.device,
            generator=generator,
        )
        pre_tanh = mean + log_std.exp() * noise
        power = th.tanh(pre_tanh)
        normal = th.distributions.Normal(mean, log_std.exp())
        log_prob = normal.log_prob(pre_tanh) - th.log(1 - power.pow(2) + 1e-6)
        return power, log_prob

    def all_action_reprs(self, power_all: th.Tensor) -> th.Tensor:
        """Return canonical actions for all modes, shape ``[B, J, J + slots]``."""
        batch_size = power_all.shape[0]
        active = self.active_heads.unsqueeze(0)
        slot_heads = [constant(tuple(heads), power_all.device) for _, _, _, heads in self.layout.slot_heads]
        powers = [(power_all[:, None, heads] * active[:, :, heads]).sum(dim=2, keepdim=True) for heads in slot_heads]
        one_hots = self.joint_one_hots.unsqueeze(0).expand(batch_size, -1, -1)
        return th.cat((one_hots, *powers), dim=2)

    def sample(
        self,
        obs: th.Tensor,
        deterministic: bool = False,
        generator: th.Generator | None = None,
    ) -> dict[str, th.Tensor]:
        logits, mean, log_std, joint_mask = self.distribution_parameters(obs)
        distribution = th.distributions.Categorical(logits=logits)
        if deterministic:
            joint_index = logits.argmax(dim=1)
        else:
            joint_index = draw(distribution.probs, generator)

        power_all, power_log_prob_all = self._power_sample(
            mean, log_std, deterministic, generator)
        conditional_log_prob_by_joint = power_log_prob_all @ self.active_heads.T
        all_reprs = self.all_action_reprs(power_all)
        batch_index = th.arange(obs.shape[0], device=obs.device)
        action_repr = all_reprs[batch_index, joint_index]

        branch_tuple = self.joint_tuples[joint_index]
        branch_values = []
        for column, size in enumerate(self.layout.branch_sizes):
            branch_values.append(
                2.0 * branch_tuple[:, column:column + 1].float() / float(size - 1) - 1.0
            )
        flat_action = th.cat(
            branch_values + [action_repr[:, self.layout.joint_count:]], dim=1)

        probabilities = distribution.probs
        log_probabilities = F.log_softmax(logits, dim=1)
        expected_continuous_entropy = -(
            probabilities * conditional_log_prob_by_joint
        ).sum(dim=1, keepdim=True)
        expected_active_continuous_dims = (
            probabilities * self.active_heads.sum(dim=1).unsqueeze(0)
        ).sum(dim=1, keepdim=True)

        return {
            'action': flat_action,
            'action_repr': action_repr,
            'all_action_reprs': all_reprs,
            'joint_index': joint_index,
            'joint_mask': joint_mask,
            'joint_probabilities': probabilities,
            'joint_log_probabilities': log_probabilities,
            'conditional_log_prob_by_joint': conditional_log_prob_by_joint,
            'discrete_log_prob': distribution.log_prob(joint_index).unsqueeze(1),
            'continuous_log_prob': conditional_log_prob_by_joint[
                batch_index, joint_index].unsqueeze(1),
            'discrete_entropy': distribution.entropy().unsqueeze(1),
            'expected_continuous_entropy': expected_continuous_entropy,
            'expected_active_continuous_dims': expected_active_continuous_dims,
            'power_all': power_all,
            'power_log_prob_all': power_log_prob_all,
        }

    def forward(self, obs: th.Tensor, deterministic: bool = False) -> th.Tensor:
        return self.sample(obs, deterministic=deterministic)['action']

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)


class HybridSACCritic(nn.Module):
    """Twin scalar Q networks over canonical joint-mode actions."""

    def __init__(
        self,
        layout: HybridLayout,
        observation_space: spaces.Box,
        features_extractor: nn.Module,
        features_dim: int,
        hidden: list[int],
        activation: type[nn.Module],
        n_critics: int = 2,
    ):
        super().__init__()
        self.layout = layout
        self.features_extractor = features_extractor
        self.q_networks = nn.ModuleList()
        for _ in range(n_critics):
            trunk, latent_dim = mlp(
                features_dim + joint_action_repr_dim(layout), hidden, activation)
            self.q_networks.append(nn.Sequential(trunk, nn.Linear(latent_dim, 1)))

    def flat_to_repr(self, action: th.Tensor) -> th.Tensor:
        """Canonical joint-mode action from a flat Box action (unchanged if already canonical)."""
        layout = self.layout
        repr_dim = joint_action_repr_dim(layout)
        if action.shape[1] == repr_dim:
            return action
        if action.shape[1] != layout.action_dim:
            raise ValueError(
                f'critic expects {layout.action_dim} or {repr_dim} action dimensions')
        indices = []
        for column, size in enumerate(layout.branch_sizes):
            index = th.round(
                (action[:, column] + 1.0) * (size - 1) / 2.0
            ).long().clamp(0, size - 1)
            indices.append(index)
        joint_index = sum(index * radix for index, radix in zip(indices, layout.joint_radix))
        one_hot = F.one_hot(joint_index, layout.joint_count).float()
        powers = []
        for slot, factor, branches, _ in layout.slot_heads:
            active = th.zeros_like(indices[factor], dtype=th.bool)
            for branch in branches:
                active = active | (indices[factor] == branch)
            column = layout.n_factors + slot
            powers.append(action[:, column:column + 1] * active.float().unsqueeze(1))
        return th.cat([one_hot] + powers, dim=1)

    def forward(self, obs: th.Tensor, action: th.Tensor) -> tuple[th.Tensor, ...]:
        features = self.features_extractor(obs.float())
        action_repr = self.flat_to_repr(action)
        x = th.cat((features, action_repr), dim=1)
        return tuple(q(x) for q in self.q_networks)

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)


class HybridSACPolicy(SACPolicy):
    """SB3 policy container for :class:`HybridSACActor`."""

    def __init__(self, *args, layout: HybridLayout, **kwargs):
        self.layout = layout
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        return {**super()._get_constructor_parameters(), 'layout': self.layout}

    def _build(self, lr_schedule) -> None:
        actor_hidden = list(self.actor_kwargs['net_arch'])
        critic_hidden = list(self.critic_kwargs['net_arch'])
        activation = self.net_args['activation_fn']
        actor_features = self.make_features_extractor()
        critic_features = self.make_features_extractor()
        self.actor = HybridSACActor(
            self.layout,
            self.observation_space,
            actor_features,
            actor_features.features_dim,
            actor_hidden,
            activation,
        ).to(self.device)
        self.critic = HybridSACCritic(
            self.layout,
            self.observation_space,
            critic_features,
            critic_features.features_dim,
            critic_hidden,
            activation,
            n_critics=self.critic_kwargs['n_critics'],
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.actor.optimizer = self.optimizer_class(
            self.actor.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
        self.critic.optimizer = self.optimizer_class(
            self.critic.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
        self.critic_target.set_training_mode(False)


class HybridSAC(RecordedLearning, SAC):
    """Hybrid SAC over the joint device modes with exact discrete expectations."""

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        'MlpPolicy': HybridSACPolicy,
    }

    def __init__(
        self,
        *args,
        discrete_entropy_coef: float = 0.05,
        continuous_entropy_coef: float = 0.05,
        **kwargs,
    ):
        self.discrete_entropy_coef = float(discrete_entropy_coef)
        self.continuous_entropy_coef = float(continuous_entropy_coef)
        if self.discrete_entropy_coef < 0 or self.continuous_entropy_coef < 0:
            raise ValueError('entropy coefficients must be non-negative')
        # Temperature adaptation in vanilla SAC does not represent the two-part
        # hybrid entropy.  Both fixed coefficients are explicit baseline params.
        kwargs['ent_coef'] = 0.0
        kwargs['target_entropy'] = 0.0
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        attach_layout(self)
        super()._setup_model()

    def _sample_action(self, learning_starts: int, action_noise=None, n_envs: int = 1):
        """Use the feasible hybrid actor during replay warm-up."""
        assert self._last_obs is not None
        unscaled_action, _ = self.predict(self._last_obs, deterministic=False)
        scaled_action = self.policy.scale_action(unscaled_action)
        return self.policy.unscale_action(scaled_action), scaled_action

    def _all_mode_q(
        self,
        observations: th.Tensor,
        all_action_reprs: th.Tensor,
        critic: HybridSACCritic,
    ) -> th.Tensor:
        """Smaller Q value of every joint mode, [batch, modes]; gradients reach the powers only."""
        batch_size, joint_count = observations.shape[0], critic.layout.joint_count
        flat_reprs = all_action_reprs.reshape(
            batch_size * joint_count, joint_action_repr_dim(critic.layout))
        rows, powered = th.arange(batch_size * joint_count, device=observations.device), None
        if rows.device.type == 'cpu':                      # the other modes have no power and need no gradient
            powered = rows[(self.actor.active_heads.sum(dim=1) > 0).repeat(batch_size)]
        with th.no_grad():                                 # the state is encoded once
            features = critic.features_extractor(observations.float())
        return min_q_candidates(
            critic.q_networks, features, rows // joint_count, flat_reprs, powered,
            th.arange(joint_count, flat_reprs.shape[1], device=rows.device)).reshape(batch_size, joint_count)

    def _exact_soft_value(
        self,
        observations: th.Tensor,
        critic: HybridSACCritic,
    ) -> tuple[th.Tensor, dict[str, th.Tensor], th.Tensor]:
        sample = self.actor.sample(observations, deterministic=False)
        q_values = self._all_mode_q(
            observations, sample['all_action_reprs'], critic)
        values = (
            q_values
            - self.discrete_entropy_coef * sample['joint_log_probabilities']
            - self.continuous_entropy_coef
            * sample['conditional_log_prob_by_joint']
        )
        expected_value = (
            sample['joint_probabilities'] * values
        ).sum(dim=1, keepdim=True)
        return expected_value, sample, q_values

    LOGGED = ('critic_loss', 'actor_loss', 'discrete_entropy', 'continuous_entropy', 'active_continuous_dims',
              'feasible_branch_q_spread', 'normalized_td_rmse', 'q1_q2_disagreement')

    def _gradient_step(self, batch) -> th.Tensor:
        """One step of the critics, the actor and the targets; returns the values named in ``LOGGED``."""
        with th.no_grad():
            next_value, _, _ = self._exact_soft_value(batch.next_observations, self.critic_target)
            discounts = self.gamma if batch.discounts is None else batch.discounts
            target_q = batch.rewards + (1 - batch.dones) * discounts * next_value

        current_qs = self.critic(batch.observations, batch.actions)
        critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_qs)
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        self.critic.optimizer.step()

        with th.no_grad():
            td_mse = th.stack([(q - target_q).pow(2).mean() for q in current_qs]).mean()
            normalized_td_error = td_mse.sqrt() / target_q.pow(2).mean().sqrt().clamp_min(1e-6)
            q_disagreement = (current_qs[0] - current_qs[1]).abs().mean()

        for parameter in self.critic.parameters():
            parameter.requires_grad_(False)
        _, sample, q_values = self._exact_soft_value(batch.observations, self.critic)
        actor_objective = (self.discrete_entropy_coef * sample['joint_log_probabilities']
                           + self.continuous_entropy_coef * sample['conditional_log_prob_by_joint'] - q_values)
        actor_loss = (sample['joint_probabilities'] * actor_objective).sum(dim=1).mean()
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()
        for parameter in self.critic.parameters():
            parameter.requires_grad_(True)
        polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)

        with th.no_grad():
            feasible = sample['joint_mask'] > 0.5
            q_spread = (q_values.masked_fill(~feasible, -th.inf).max(dim=1).values
                        - q_values.masked_fill(~feasible, th.inf).min(dim=1).values).mean()
            return th.stack([value.detach().double() for value in (
                critic_loss, actor_loss, sample['discrete_entropy'].mean(), sample['expected_continuous_entropy'].mean(),
                sample['expected_active_continuous_dims'].mean(), q_spread, normalized_td_error, q_disagreement)])

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])
        for _ in range(gradient_steps):
            for name, value in zip(self.LOGGED, self.learn_from(self.replay_buffer.sample(batch_size))):
                self.logger.record_mean(f'train/{name}', value)
        self._n_updates += gradient_steps
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        return ['policy', 'actor.optimizer', 'critic.optimizer'], []
