"""Warm-up and gradient steps counted in base steps (agents/clock.py)."""

import unittest
from unittest import mock

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import SAC

from agents.clock import DiscountedReplayBuffer
from agents.fast_rl import polyak_update
from agents.registry import ClockedSAC

th.set_num_threads(1)
GAMMA = .9


class Decisions(gym.Env):
    """A random walk whose decisions cover the given numbers of base steps in turn."""

    def __init__(self, lengths=None):
        self.observation_space = gym.spaces.Box(-10, 10, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)   # holds the random numbers of the warm-up
        self.lengths, self.count = lengths, 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position, self.steps = np.zeros(3, np.float32), 0
        return self.position.copy(), {}

    def step(self, action):
        self.steps += 1
        self.position = np.clip(self.position + self.np_random.normal(size=3) * .1 + action.sum(), -10, 10).astype(np.float32)
        info = {}
        if self.lengths:
            n = self.lengths[self.count % len(self.lengths)]
            info = {'decision_steps': n, 'discount': GAMMA ** n}
        self.count += 1
        return self.position.copy(), -float(np.abs(self.position).sum()), self.steps >= 17, False, info


def model(kind, env, **kwargs):
    return kind('MlpPolicy', env, gamma=GAMMA, batch_size=16, buffer_size=500, seed=3, device='cpu',
                policy_kwargs={'net_arch': [16]}, **kwargs)


class ClockTest(unittest.TestCase):
    @mock.patch('stable_baselines3.sac.sac.polyak_update', polyak_update)   # the same up to rounding
    def test_single_steps_give_the_schedule_of_stable_baselines(self):
        """SAC of the library is the reference: same first update, same number, same parameters."""
        for warmup, every in ((40, 4), (41, 4), (30, 1)):
            native = model(SAC, Decisions(), learning_starts=warmup, train_freq=every, gradient_steps=1)
            ours = model(ClockedSAC, Decisions(), warmup_steps=warmup, base_steps_per_update=every)
            for m in (native, ours):
                np.random.seed(5)
                th.manual_seed(5)
                m.learn(200)
            if warmup % every == 0:
                self.assertEqual(ours._n_updates, native._n_updates)
                np.testing.assert_array_equal(ours.replay_buffer.actions, native.replay_buffer.actions)
                for a, b in zip(ours.policy.parameters(), native.policy.parameters()):
                    th.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(ours._n_updates, (200 - warmup) // every)

    def test_long_decisions_are_followed_by_all_updates_due(self):
        lengths = (1, 7, 12, 2, 3)
        ours, counted = model(ClockedSAC, Decisions(lengths), warmup_steps=50, base_steps_per_update=4), []
        train = ours.train

        def record(gradient_steps, batch_size=64):
            train(gradient_steps, batch_size)
            counted.append((ours.base_steps, ours._n_updates))
        ours.train = record
        ours.learn(60)
        steps = np.cumsum([lengths[k % 5] for k in range(60)])
        self.assertEqual([c[0] for c in counted], steps.tolist())
        self.assertEqual([c[1] for c in counted], np.maximum(0, (steps - 50) // 4).tolist())

    def test_the_warm_up_acts_at_random_until_its_last_base_step(self):
        ours, uses = model(ClockedSAC, Decisions((5, 6)), warmup_steps=50, base_steps_per_update=4), []
        predict = ours.predict
        ours.predict = lambda *a, **k: (uses.append(ours.base_steps), predict(*a, **k))[1]
        ours.learn(30)
        starts = np.concatenate([[0], np.cumsum([(5, 6)[k % 2] for k in range(29)])])
        self.assertEqual(uses, [s for s in starts if s >= 50])

    def test_every_decision_keeps_its_discount(self):
        ours = model(ClockedSAC, Decisions((1, 7, 12)), warmup_steps=10_000)
        ours.learn(30)
        self.assertIsInstance(ours.replay_buffer, DiscountedReplayBuffer)
        batch = ours.replay_buffer._get_samples(np.arange(30))
        np.testing.assert_allclose(batch.discounts.numpy().ravel(), [GAMMA ** (1, 7, 12)[k % 3] for k in range(30)], rtol=1e-6)
        plain = model(ClockedSAC, Decisions(), warmup_steps=10_000)
        plain.learn(30)
        np.testing.assert_allclose(plain.replay_buffer._get_samples(np.arange(30)).discounts.numpy(), GAMMA, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
