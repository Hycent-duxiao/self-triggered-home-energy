"""Soft actor-critic with the gradient step of Stable-Baselines3, in a form that can be recorded on a GPU."""

from __future__ import annotations

import torch as th
from stable_baselines3 import SAC
from torch.nn import functional as F

from agents.fast_rl import polyak_update
from agents.recorded import RecordedLearning


class RecordedSAC(RecordedLearning, SAC):
    """SAC with an automatic temperature. Its results equal those of ``stable_baselines3.SAC`` bit for bit."""

    LOGGED = ('ent_coef', 'ent_coef_loss', 'critic_loss', 'actor_loss')

    def _setup_model(self) -> None:
        super()._setup_model()
        if self.ent_coef_optimizer is None or self.use_sde or self.target_update_interval != 1 or self.batch_norm_stats:
            raise ValueError('only SAC with an automatic temperature and without its other options')

    def optimizers(self) -> list[th.optim.Optimizer]:
        return [*super().optimizers(), self.ent_coef_optimizer]

    def _gradient_step(self, batch) -> th.Tensor:
        """One step of the temperature, the critics, the actor and the targets; the values named in ``LOGGED``."""
        actions, log_prob = self.actor.action_log_prob(batch.observations)
        log_prob = log_prob.reshape(-1, 1)
        ent_coef = th.exp(self.log_ent_coef.detach())
        ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
        self.ent_coef_optimizer.zero_grad()
        ent_coef_loss.backward()
        self.ent_coef_optimizer.step()

        with th.no_grad():
            next_actions, next_log_prob = self.actor.action_log_prob(batch.next_observations)
            next_q = th.cat(self.critic_target(batch.next_observations, next_actions), dim=1).min(1, keepdim=True).values
            next_q = next_q - ent_coef * next_log_prob.reshape(-1, 1)
            target = batch.rewards + (1 - batch.dones) * batch.discounts * next_q
        critic_loss = 0.5 * sum(F.mse_loss(q, target) for q in self.critic(batch.observations, batch.actions))
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        self.critic.optimizer.step()

        q = th.cat(self.critic(batch.observations, actions), dim=1).min(1, keepdim=True).values
        actor_loss = (ent_coef * log_prob - q).mean()
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()
        polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
        return th.stack([value.detach().double().squeeze() for value in (ent_coef, ent_coef_loss, critic_loss, actor_loss)])

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.optimizers())
        for _ in range(gradient_steps):
            for name, value in zip(self.LOGGED, self.learn_from(self.replay_buffer.sample(batch_size))):
                self.logger.record_mean(f'train/{name}', value)
        self._n_updates += gradient_steps
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
