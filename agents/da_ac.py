"""DA-AC baseline over the joint modes of a masked hybrid action space.

The joint mode set is the product of all factors' branches (:mod:`hybrid_space`).

The implementation follows the official hybrid-control DA-AC data flow:

* the deterministic actor outputs distribution parameters ``U=(p, mean,
  normalized_log_std)``;
* the environment receives a primitive hybrid action sampled from ``U``;
* replay stores both ``U`` and the sampled primitive action;
* Interpolated Critic Learning (ICL) trains a twin critic between ``U`` and an
  approximate delta distribution at the sampled action;
* the current actor (not an actor target) supplies Bellman targets, and actor
  plus target-critic updates are delayed as in the official TD3-based code.

Physical/task feasibility and exact aliases are represented by the shared joint-mode
mask. A nonzero command deadband is not applied to this external baseline.

Reference implementation: https://github.com/hejm37/da-ac-hybrid
Paper: He, Mahmood, and White, "Distributions as Actions: A Unified Framework
for Diverse Action Spaces", ICLR 2026.
"""

from __future__ import annotations

import copy
from typing import Any, ClassVar

import numpy as np
import torch as th
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F

from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.td3 import TD3
from stable_baselines3.td3.policies import TD3Policy

from agents.clock import DiscountedReplay
from agents.common import attach_layout, mlp
from agents.fast_rl import polyak_update
from agents.hybrid_sac import factor_mask_to_joint
from hybrid_space import HybridLayout


def replay_slices(layout: HybridLayout) -> dict[str, slice]:
    """Fields of a replay action ``(U_t, A_t)``.

    ``U_t`` holds the joint-mode probabilities, the power means and the normalized
    log standard deviations; ``A_t`` the sampled mode (one-hot) and its powers.
    """
    sizes = {'probabilities': layout.joint_count, 'mean': layout.n_heads,
             'log_std': layout.n_heads, 'primitive_one_hot': layout.joint_count,
             'primitive_power': layout.n_heads}
    slices, start = {}, 0
    for name, size in sizes.items():
        slices[name] = slice(start, start + size)
        start += size
    slices['distribution'] = slice(0, slices['log_std'].stop)
    return slices


def distribution_dim(layout: HybridLayout) -> int:
    return replay_slices(layout)['distribution'].stop


def replay_action_dim(layout: HybridLayout) -> int:
    return replay_slices(layout)['primitive_power'].stop


class DAACReplayBuffer(DiscountedReplay, ReplayBuffer):
    """SB3 replay buffer whose action field stores ``(U_t, A_t)``."""

    def __init__(self, *args, replay_action_dim: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_dim = int(replay_action_dim)
        self.actions = np.zeros(
            (self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32)


class DAACActor(nn.Module):
    """Deterministic actor over hybrid-action distribution parameters."""

    def __init__(
        self,
        layout: HybridLayout,
        observation_space: spaces.Box,
        features_extractor: nn.Module,
        features_dim: int,
        hidden: list[int],
        activation: type[nn.Module],
        min_std: float,
        max_std: float,
    ):
        super().__init__()
        if not 0 < min_std <= max_std:
            raise ValueError('DA-AC requires 0 < min_std <= max_std')
        if int(np.prod(observation_space.shape)) < layout.mask_dim:
            raise ValueError(
                f'DA-AC observation is missing the final {layout.mask_dim} factor masks')
        self.layout = layout
        self.features_extractor = features_extractor
        self.trunk, latent_dim = mlp(features_dim, hidden, activation)
        self.discrete_logits = nn.Linear(latent_dim, layout.joint_count)
        self.mean_parameter = nn.Linear(latent_dim, layout.n_heads)
        self.log_std_parameter = nn.Linear(latent_dim, layout.n_heads)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.log_std_scale = float((np.log(max_std) - np.log(min_std)) / 2.0)
        self.log_std_shift = float((np.log(max_std) + np.log(min_std)) / 2.0)

        nn.init.zeros_(self.discrete_logits.weight)
        nn.init.zeros_(self.discrete_logits.bias)
        nn.init.zeros_(self.mean_parameter.weight)
        nn.init.zeros_(self.mean_parameter.bias)
        nn.init.zeros_(self.log_std_parameter.weight)
        nn.init.zeros_(self.log_std_parameter.bias)

        tuples = th.tensor(layout.joint_tuples, dtype=th.long)
        active_heads = th.zeros((layout.joint_count, layout.n_heads))
        for head, (device, branch) in enumerate(layout.heads):
            active_heads[:, head] = (tuples[:, device] == branch).float()
        self.register_buffer('joint_tuples', tuples, persistent=False)
        self.register_buffer('active_heads', active_heads, persistent=False)

    def distribution_parameters(
        self, obs: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        flat_obs = obs.float().flatten(start_dim=1)
        latent = self.trunk(self.features_extractor(obs.float()))
        mask = factor_mask_to_joint(self.layout, self.layout.mask_tail(flat_obs))
        logits = self.discrete_logits(latent).masked_fill(mask < 0.5, -1e9)
        probabilities = F.softmax(logits, dim=1)
        mean_parameter = th.tanh(self.mean_parameter(latent))
        normalized_log_std = th.tanh(self.log_std_parameter(latent))
        return probabilities, mean_parameter, normalized_log_std, mask

    def random_distribution_parameters(
        self, obs: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """Official-style random distribution exploration, respecting hard masks."""
        flat_obs = obs.float().flatten(start_dim=1)
        mask = factor_mask_to_joint(self.layout, self.layout.mask_tail(flat_obs))
        logits = th.randn(
            (obs.shape[0], self.layout.joint_count), device=obs.device,
        ).masked_fill(mask < 0.5, -1e9)
        probabilities = F.softmax(logits, dim=1)
        mean_parameter = 2.0 * th.rand(
            (obs.shape[0], self.layout.n_heads), device=obs.device,
        ) - 1.0
        normalized_log_std = 2.0 * th.rand(
            (obs.shape[0], self.layout.n_heads), device=obs.device,
        ) - 1.0
        return probabilities, mean_parameter, normalized_log_std, mask

    def scale_log_std(self, normalized_log_std: th.Tensor) -> th.Tensor:
        return normalized_log_std * self.log_std_scale + self.log_std_shift

    def sample_from_parameters(
        self,
        probabilities: th.Tensor,
        mean_parameter: th.Tensor,
        normalized_log_std: th.Tensor,
        deterministic: bool,
    ) -> dict[str, th.Tensor]:
        if deterministic:
            joint_index = probabilities.argmax(dim=1)
            sampled_power = mean_parameter
        else:
            joint_index = th.multinomial(
                probabilities, 1, replacement=True).squeeze(1)
            std = self.scale_log_std(normalized_log_std).exp()
            sampled_power = (mean_parameter + th.randn_like(std) * std).clamp(-1.0, 1.0)

        tuple_index = self.joint_tuples[joint_index]
        selected_active_heads = self.active_heads[joint_index]
        # The primitive endpoint used by ICL is canonical: parameters that do
        # not affect the sampled device modes are exactly zero.
        effective_parameter_vector = sampled_power * selected_active_heads
        powers = [effective_parameter_vector[:, list(heads)].sum(dim=1, keepdim=True)
                  for _, _, _, heads in self.layout.slot_heads]
        branch_values = []
        for column, size in enumerate(self.layout.branch_sizes):
            branch_values.append(
                2.0 * tuple_index[:, column:column + 1].float() / float(size - 1) - 1.0)
        flat_action = th.cat(branch_values + powers, dim=1)
        primitive_one_hot = F.one_hot(
            joint_index, self.layout.joint_count).float()
        distribution_action = th.cat((
            probabilities, mean_parameter, normalized_log_std,
        ), dim=1)
        replay_action = th.cat((
            distribution_action, primitive_one_hot, effective_parameter_vector,
        ), dim=1)
        return {
            'action': flat_action,
            'replay_action': replay_action,
            'distribution_action': distribution_action,
            'joint_index': joint_index,
            'primitive_one_hot': primitive_one_hot,
            'primitive_power': effective_parameter_vector,
        }

    def sample(
        self,
        obs: th.Tensor,
        deterministic: bool = False,
        random_distribution: bool = False,
    ) -> dict[str, th.Tensor]:
        if random_distribution:
            parameters = self.random_distribution_parameters(obs)
        else:
            parameters = self.distribution_parameters(obs)
        probabilities, mean, normalized_log_std, mask = parameters
        result = self.sample_from_parameters(
            probabilities, mean, normalized_log_std, deterministic)
        result.update({
            'joint_probabilities': probabilities,
            'mean_parameter': mean,
            'normalized_log_std': normalized_log_std,
            'joint_mask': mask,
        })
        return result

    def forward(self, obs: th.Tensor, deterministic: bool = False) -> th.Tensor:
        return self.sample(obs, deterministic=deterministic)['action']

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)


class DAACCritic(nn.Module):
    """Twin critic over state and distribution parameters U."""

    def __init__(
        self,
        distribution_dim: int,
        features_extractor: nn.Module,
        features_dim: int,
        hidden: list[int],
        activation: type[nn.Module],
        n_critics: int = 2,
    ):
        super().__init__()
        self.distribution_dim = int(distribution_dim)
        self.features_extractor = features_extractor
        self.q_networks = nn.ModuleList()
        for _ in range(n_critics):
            trunk, latent_dim = mlp(
                features_dim + self.distribution_dim, hidden, activation)
            self.q_networks.append(nn.Sequential(trunk, nn.Linear(latent_dim, 1)))

    def forward(
        self, obs: th.Tensor, distribution_action: th.Tensor,
    ) -> tuple[th.Tensor, ...]:
        if distribution_action.shape[1] != self.distribution_dim:
            raise ValueError(
                f'DA-AC critic expects {self.distribution_dim} distribution parameters')
        features = self.features_extractor(obs.float())
        x = th.cat((features, distribution_action), dim=1)
        return tuple(q(x) for q in self.q_networks)

    def q1(self, obs: th.Tensor, distribution_action: th.Tensor) -> th.Tensor:
        features = self.features_extractor(obs.float())
        x = th.cat((features, distribution_action), dim=1)
        return self.q_networks[0](x)

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)


class DAACPolicy(TD3Policy):
    """SB3 policy container for the DA-AC actor and distribution critic."""

    def __init__(self, *args, layout: HybridLayout, min_std: float = 0.05, max_std: float = 0.2,
                 **kwargs):
        self.layout = layout
        self.da_min_std = float(min_std)
        self.da_max_std = float(max_std)
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        return {**super()._get_constructor_parameters(), 'layout': self.layout,
                'min_std': self.da_min_std, 'max_std': self.da_max_std}

    def _build(self, lr_schedule) -> None:
        actor_hidden = list(self.actor_kwargs['net_arch'])
        critic_hidden = list(self.critic_kwargs['net_arch'])
        activation = self.net_args['activation_fn']
        actor_features = self.make_features_extractor()
        critic_features = self.make_features_extractor()
        self.actor = DAACActor(
            self.layout,
            self.observation_space,
            actor_features,
            actor_features.features_dim,
            actor_hidden,
            activation,
            self.da_min_std,
            self.da_max_std,
        ).to(self.device)
        # SB3 expects this attribute, but DA-AC deliberately never uses or
        # updates an actor target.  The current actor supplies Bellman targets.
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic = DAACCritic(
            distribution_dim(self.layout),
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
        self.actor_target.set_training_mode(False)
        self.critic_target.set_training_mode(False)

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        # Vanilla TD3 ignores ``deterministic`` because its actor has no output
        # distribution.  DA-AC does sample a primitive action from U during
        # interaction, but public ``predict`` is used for validation and must
        # reproduce the official greedy/mean evaluation rule.
        return self.actor(observation, deterministic=True)


class DAAC(TD3):
    """DA-AC with the official objective over the masked joint device modes."""

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        'MlpPolicy': DAACPolicy,
    }

    def __init__(
        self,
        *args,
        min_std: float = 0.05,
        max_std: float = 0.2,
        interpolation: bool = True,
        uniform_exploration_steps: int = 5000,
        **kwargs,
    ):
        if isinstance(uniform_exploration_steps, bool):
            raise TypeError('uniform_exploration_steps must be an integer')
        if int(uniform_exploration_steps) < 0:
            raise ValueError('uniform_exploration_steps must be non-negative')
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.interpolation = bool(interpolation)
        self.uniform_exploration_steps = int(uniform_exploration_steps)
        policy_kwargs = dict(kwargs.pop('policy_kwargs', {}) or {})
        policy_kwargs['min_std'] = self.min_std
        policy_kwargs['max_std'] = self.max_std
        kwargs['policy_kwargs'] = policy_kwargs
        kwargs.setdefault('replay_buffer_class', DAACReplayBuffer)
        # These vanilla-TD3 target-noise settings are unused; recording zeros
        # prevents a saved config from suggesting otherwise.
        kwargs['target_policy_noise'] = 0.0
        kwargs['target_noise_clip'] = 0.0
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        layout = attach_layout(self)
        self.replay_buffer_kwargs = {**self.replay_buffer_kwargs,
                                     'replay_action_dim': replay_action_dim(layout), 'gamma': self.gamma}
        super()._setup_model()
        if not isinstance(self.replay_buffer, DAACReplayBuffer):
            raise TypeError('DAAC requires DAACReplayBuffer')

    def _sample_action(self, learning_starts: int, action_noise=None, n_envs: int = 1):
        """Return primitive environment action and replay-only ``(U_t,A_t)``."""
        assert self._last_obs is not None
        obs_tensor, _ = self.policy.obs_to_tensor(self._last_obs)
        # The official option is defined in interaction steps, here base steps of the environment.
        random_distribution = getattr(self, 'base_steps', self.num_timesteps) < self.uniform_exploration_steps
        with th.no_grad():
            sample = self.actor.sample(
                obs_tensor,
                deterministic=False,
                random_distribution=random_distribution,
            )
        return (
            sample['action'].cpu().numpy(),
            sample['replay_action'].cpu().numpy(),
        )

    def _unpack_replay_action(
        self, replay_action: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        layout = self.actor.layout
        if replay_action.shape[1] != replay_action_dim(layout):
            raise ValueError(
                f'DA-AC replay action must have {replay_action_dim(layout)} dimensions')
        slices = replay_slices(layout)
        return (replay_action[:, slices['distribution']], replay_action[:, slices['primitive_one_hot']],
                replay_action[:, slices['primitive_power']])

    @staticmethod
    def interpolate_distribution(
        distribution: th.Tensor,
        primitive_one_hot: th.Tensor,
        primitive_power: th.Tensor,
        weight: th.Tensor,
    ) -> th.Tensor:
        """ICL interpolation from behavior U toward its sampled primitive A."""
        if weight.ndim != 2 or weight.shape[1] != 1:
            raise ValueError('ICL weight must have shape [batch, 1]')
        delta_distribution = th.cat((
            primitive_one_hot,
            primitive_power,
            -th.ones_like(primitive_power),
        ), dim=1)
        return (1.0 - weight) * distribution + weight * delta_distribution

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate([
            self.actor.optimizer,
            self.critic.optimizer,
        ])

        actor_losses: list[float] = []
        critic_losses: list[float] = []
        normalized_td_errors: list[float] = []
        q_disagreements: list[float] = []
        categorical_entropies: list[float] = []
        standard_deviations: list[float] = []
        interpolation_weights: list[float] = []

        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(
                batch_size, env=self._vec_normalize_env)
            distribution, primitive_one_hot, primitive_power = (
                self._unpack_replay_action(replay_data.actions))
            discounts = (
                replay_data.discounts
                if replay_data.discounts is not None
                else self.gamma
            )
            self._n_updates += 1

            with th.no_grad():
                next_probs, next_mean, next_log_std, _ = (
                    self.actor.distribution_parameters(replay_data.next_observations))
                next_distribution = th.cat((
                    next_probs, next_mean, next_log_std,
                ), dim=1)
                if self.interpolation:
                    weight = th.rand((batch_size, 1), device=self.device)
                    critic_distribution = self.interpolate_distribution(
                        distribution, primitive_one_hot, primitive_power, weight)
                    interpolation_weights.append(weight.mean().item())
                else:
                    critic_distribution = distribution
                    interpolation_weights.append(0.0)
                target_qs = self.critic_target(
                    replay_data.next_observations, next_distribution)
                target_q = th.min(th.cat(target_qs, dim=1), dim=1, keepdim=True).values
                target_q = (
                    replay_data.rewards
                    + (1 - replay_data.dones) * discounts * target_q
                )

            current_qs = self.critic(
                replay_data.observations, critic_distribution)
            critic_loss = sum(F.mse_loss(q, target_q) for q in current_qs)
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            with th.no_grad():
                td_mse = th.stack([
                    (q - target_q).pow(2).mean() for q in current_qs
                ]).mean()
                target_rms = target_q.pow(2).mean().sqrt().clamp_min(1e-6)
                normalized_td_errors.append((td_mse.sqrt() / target_rms).item())
                if len(current_qs) == 2:
                    q_disagreements.append(
                        (current_qs[0] - current_qs[1]).abs().mean().item())

            if self._n_updates % self.policy_delay == 0:
                probabilities, mean, normalized_log_std, _ = (
                    self.actor.distribution_parameters(replay_data.observations))
                actor_distribution = th.cat((
                    probabilities, mean, normalized_log_std,
                ), dim=1)
                actor_loss = -self.critic.q1(
                    replay_data.observations, actor_distribution).mean()
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                self.actor.optimizer.step()
                actor_losses.append(actor_loss.item())

                # Official DA-AC updates only the target critic; there is no
                # actor target in the Bellman target or Polyak update.
                polyak_update(
                    self.critic.parameters(), self.critic_target.parameters(), self.tau)

                with th.no_grad():
                    entropy = -(
                        probabilities * probabilities.clamp_min(1e-12).log()
                    ).sum(dim=1)
                    categorical_entropies.append(entropy.mean().item())
                    standard_deviations.append(
                        self.actor.scale_log_std(normalized_log_std).exp().mean().item())

            critic_losses.append(critic_loss.item())

        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/critic_loss', np.mean(critic_losses))
        if actor_losses:
            self.logger.record('train/actor_loss', np.mean(actor_losses))
        self.logger.record('train/icl_enabled', float(self.interpolation))
        self.logger.record(
            'train/icl_interpolation_weight', np.mean(interpolation_weights))
        if categorical_entropies:
            self.logger.record(
                'train/distribution_categorical_entropy',
                np.mean(categorical_entropies),
            )
            self.logger.record(
                'train/distribution_parameter_std', np.mean(standard_deviations))
        self.logger.record(
            'train/normalized_td_rmse', np.mean(normalized_td_errors))
        if q_disagreements:
            self.logger.record(
                'train/q1_q2_disagreement', np.mean(q_disagreements))

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        return ['policy', 'actor.optimizer', 'critic.optimizer'], []
