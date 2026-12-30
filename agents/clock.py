"""Training clock in base steps, for decisions of any length.

Warm-up and gradient steps are counted in base steps of the environment, not in decisions, so every method learns the
same amount from the same simulated time. A decision reports how many base steps it covered (``decision_steps``) and
the discount of the value that follows it (``discount``) in its step info; both default to a single base step.

:class:`UpdateClockMixin` must be the first base of an algorithm, because algorithms override the same methods.
"""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer


class DiscountedReplay:
    """Mixin of a replay buffer that also stores the discount after every decision."""

    def __init__(self, *args, gamma: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.gamma = float(gamma)   # of a decision that covers one base step
        self.discounts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        self.discounts[self.pos] = [info.get('discount', self.gamma) for info in infos]
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        samples = super()._get_samples(batch_inds, env)   # one environment
        return samples._replace(discounts=self.to_torch(self.discounts[batch_inds, 0].reshape(-1, 1)))


class DiscountedReplayBuffer(DiscountedReplay, ReplayBuffer):
    pass


class UpdateClockMixin:
    """Random or exploratory warm-up for ``warmup_steps`` base steps, then one gradient step per
    ``base_steps_per_update`` base steps.

    A decision that covers many base steps is followed by all updates that fell due inside it; a short one may be
    followed by none. With one base step per decision this is the schedule of Stable-Baselines3 with
    ``learning_starts=warmup_steps`` and ``train_freq=base_steps_per_update``.
    """

    def __init__(self, *args, warmup_steps: int = 20_000, base_steps_per_update: int = 4, **kwargs):
        self.warmup_steps, self.base_steps_per_update = int(warmup_steps), int(base_steps_per_update)
        self.base_steps = 0
        super().__init__(*args, learning_starts=0, train_freq=1, gradient_steps=1, **kwargs)

    def _setup_model(self) -> None:
        if self.replay_buffer_class is None:
            self.replay_buffer_class, self.replay_buffer_kwargs = DiscountedReplayBuffer, {'gamma': self.gamma}
        super()._setup_model()

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # The algorithms ask whether num_timesteps < learning_starts.
        warm = self.base_steps < self.warmup_steps
        return super()._sample_action(self.num_timesteps + 1 if warm else 0, action_noise, n_envs)

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        self.base_steps += int(infos[0].get('decision_steps', 1))
        super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        due = (self.base_steps - self.warmup_steps) // self.base_steps_per_update - self._n_updates
        if due > 0:
            super().train(due, batch_size)
