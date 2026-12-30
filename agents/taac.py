"""Temporally abstract actor-critic (TAAC) for a gated set-point interface.

Algorithm reference: Yu et al., NeurIPS 2021; ALF commit fb30ce1,
alf/algorithms/taac_algorithm.py (Apache-2.0).

Environment interface: the action is ``[gate, set point (n entries)]`` in [-1, 1],
where a positive gate sends the new set point and a negative one repeats the
previous set point, and the observation ends with the n entries of the set point
that repeating would keep.

The gate is the sampled-action-conditioned Boltzmann comparison of two Qs,
not an independently learned trigger head. The actor uses the detached update
probability; the critic uses compare-through sequence targets, as in TAAC.
Sending a command may carry its own cost, so Q also observes the gate.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.sac.policies import SACPolicy, Actor
from stable_baselines3.common.buffers import ReplayBuffer

from agents.clock import DiscountedReplay
from agents.common import draw
from agents.fast_rl import polyak_update
from agents.recorded import RecordedLearning


def paired_actions(observations, proposal):
    """Repeat and update actions for a proposed set point; the observation ends with the previous one."""
    previous = observations[..., -proposal.shape[-1]:]
    shape = (*previous.shape[:-1], 1)
    repeat = th.cat((-th.ones(shape, device=previous.device), previous), dim=-1)
    update = th.cat((th.ones(shape, device=proposal.device), proposal), dim=-1)
    return repeat, update


class TAACPolicy(SACPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # Two adaptive temperatures, initialized to one as in the author code.
        self.log_temperatures = nn.Parameter(th.zeros(2, device=self.device))
        self.temperature_optimizer = th.optim.Adam([self.log_temperatures], lr=lr_schedule(1))

    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        kwargs['action_space'] = spaces.Box(-1, 1, (self.action_space.shape[0] - 1,), np.float32)
        return Actor(**kwargs).to(self.device)

    def gate_distribution(self, obs, proposal):
        repeat, update = paired_actions(obs, proposal)
        q0 = th.cat(self.critic(obs, repeat), dim=1).min(dim=1).values
        q1 = th.cat(self.critic(obs, update), dim=1).min(dim=1).values
        qs = th.stack((q0, q1), dim=1)
        temperature = self.log_temperatures[0].detach().exp().clamp_min(1e-10)
        return Categorical(logits=qs.detach() / temperature), qs

    def _predict(self, observation, deterministic=False):
        proposal = self.actor(observation, deterministic=deterministic)
        gate, _ = self.gate_distribution(observation, proposal)
        decision = gate.probs.argmax(dim=1) if deterministic else gate.sample()
        repeat, update = paired_actions(observation, proposal)
        return th.where(decision[:, None].bool(), update, repeat)


class Fragments(NamedTuple):
    """Contiguous transitions, [batch, transitions, ...]."""
    observations: th.Tensor
    next_observations: th.Tensor
    actions: th.Tensor
    rewards: th.Tensor
    dones: th.Tensor
    discounts: th.Tensor


class SequenceReplayBuffer(DiscountedReplay, ReplayBuffer):
    """Uniform contiguous fragments, excluding the circular-buffer discontinuity."""
    def sample_sequences(self, batch_size, length):
        if self.n_envs != 1 or self.optimize_memory_usage:
            raise ValueError('TAAC sequences require one environment and explicit next observations')
        count = self.buffer_size if self.full else self.pos
        if count < length:
            raise ValueError('not enough transitions for a sequence')
        start = np.random.randint(0, count - length + 1, size=batch_size)
        offset = self.pos if self.full else 0
        indices = (start[:, None] + np.arange(length)[None, :] + offset) % self.buffer_size
        return Fragments(*(self.to_torch(getattr(self, name)[indices, 0]) for name in Fragments._fields))


def compare_through_returns(rewards, dones, values_next, behavior_gate_next,
                            sampled_gate_next, discounts):
    """Bootstrap at the first behavior OR current-policy update, or fragment end.

    Inputs are [batch, transitions]. Rewards and discounts belong to s_t -> s_{t+1}.
    A terminal transition never bootstraps, even if the next replay row is the
    reset of another episode. The last available next state always bootstraps.
    """
    result = th.empty_like(rewards)
    carry = values_next[:, -1]
    for t in reversed(range(rewards.shape[1])):
        stop = behavior_gate_next[:, t].bool() | sampled_gate_next[:, t].bool()
        if t == rewards.shape[1] - 1:
            stop = th.ones_like(stop)
        future = th.where(stop, values_next[:, t], carry)
        carry = rewards[:, t] + discounts[:, t] * (1 - dones[:, t]) * future
        result[:, t] = carry
    return result


class TAAC(RecordedLearning, SAC):
    policy_aliases = {'MlpPolicy': TAACPolicy}
    ACTS_WITH = ('actor.', 'critic.', 'log_temperatures')   # the gate compares two Q values
    LOGGED = ('actor_loss', 'critic_loss', 'beta_temperature', 'action_temperature')

    def __init__(self, *args, sequence_transitions=3, **kwargs):
        # Official simple-control configuration uses four state rows, hence
        # three transitions contributing critic losses in each fragment.
        self.sequence_transitions = int(sequence_transitions)
        if self.sequence_transitions < 2:
            raise ValueError('TAAC requires multi-step compare-through fragments')
        kwargs['replay_buffer_class'] = SequenceReplayBuffer
        kwargs['ent_coef'] = 0.0  # SAC's temperature is replaced by TAAC's pair.
        kwargs['target_entropy'] = 0.0
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        self.replay_buffer_kwargs = {**self.replay_buffer_kwargs, 'gamma': self.gamma}
        super()._setup_model()

    def optimizers(self):
        return [*super().optimizers(), self.policy.temperature_optimizer]

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.num_timesteps >= learning_starts:
            return super()._sample_action(learning_starts, action_noise, n_envs)
        proposal = np.stack([self.action_space.sample()[1:] for _ in range(n_envs)])
        decision = np.random.randint(0, 2, size=(n_envs, 1))
        values = np.where(decision, proposal, self._last_obs[:, -proposal.shape[1]:])
        action = np.concatenate((2 * decision - 1, values), axis=1).astype(np.float32)
        return action, action.copy()

    @th.no_grad()
    def _sequence_targets(self, batch):
        b, length = batch.rewards.shape
        obs = batch.next_observations.reshape(b * length, -1)
        proposal, _ = self.actor.action_log_prob(obs)
        distribution, _ = self.policy.gate_distribution(obs, proposal)
        repeat, update = paired_actions(obs, proposal)
        target0 = th.cat(self.critic_target(obs, repeat), dim=1).min(dim=1).values
        target1 = th.cat(self.critic_target(obs, update), dim=1).min(dim=1).values
        values = (distribution.probs * th.stack((target0, target1), dim=1)).sum(dim=1)
        # TAAC's reference critic uses environment rewards and its beta-weighted
        # target Q, without inserting the ordinary SAC -alpha log(pi) term.
        behavior = th.ones_like(batch.dones)
        behavior[:, :-1] = (batch.actions[:, 1:, 0] > 0).float()
        return compare_through_returns(
            batch.rewards, batch.dones, values.reshape(b, length),
            behavior, draw(distribution.probs).reshape(b, length), batch.discounts)

    def _gradient_step(self, batch):
        """One step of the critics, the actor, the temperatures and the targets; the values named in ``LOGGED``."""
        target_beta_entropy = -0.05 * math.log(0.05) - 0.95 * math.log(0.95)
        target_action_entropy = (self.action_space.shape[0] - 1) * math.log(0.2)
        targets = self._sequence_targets(batch).reshape(-1, 1)
        observations = batch.observations.reshape(-1, self.observation_space.shape[0])
        actions = batch.actions.reshape(-1, self.action_space.shape[0])
        q = self.critic(observations, actions)
        critic_loss = sum(F.mse_loss(value, targets) for value in q)
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        self.critic.optimizer.step()

        # Q's parameters are fixed during actor improvement; derivatives
        # through the sampled proposal remain available.
        for parameter in self.critic.parameters():
            parameter.requires_grad_(False)
        proposal, log_prob = self.actor.action_log_prob(observations)
        beta, qs = self.policy.gate_distribution(observations, proposal)
        alpha = self.policy.log_temperatures[1].detach().exp()
        actor_loss = (alpha * log_prob - beta.probs[:, 1].detach() * qs[:, 1]).mean()
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()
        for parameter in self.critic.parameters():
            parameter.requires_grad_(True)

        entropy_error = th.stack((beta.entropy().mean() - target_beta_entropy,
                                  -log_prob.mean() - target_action_entropy)).detach()
        temperature_loss = (self.policy.log_temperatures * entropy_error).sum()
        self.policy.temperature_optimizer.zero_grad()
        temperature_loss.backward()
        self.policy.temperature_optimizer.step()
        polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
        return th.cat((th.stack((actor_loss, critic_loss)), self.policy.log_temperatures.exp())).detach()

    def train(self, gradient_steps, batch_size=64):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.optimizers())
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample_sequences(batch_size, self.sequence_transitions)
            for name, value in zip(self.LOGGED, self.learn_from(batch)):
                self.logger.record_mean(f'train/{name}', value)
        self._n_updates += gradient_steps
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')

    def _get_torch_save_params(self):
        names, variables = super()._get_torch_save_params()
        return names + ['policy.temperature_optimizer'], variables
