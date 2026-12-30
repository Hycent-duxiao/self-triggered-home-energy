import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch as th

from hem.layout import LAYOUT
from agents.da_ac import DAAC, DAACReplayBuffer, distribution_dim, replay_action_dim, replay_slices


OBS_DIM = 4 + LAYOUT.observation_tail_dim
# AC hold/cool and WM off masked: 2*2*3 feasible joint modes.
FACTOR_MASK = [0, 1, 0, 1,  1, 0, 1,  1, 1, 1]
JOINT_BRANCH_COUNT, JOINT_RADIX = LAYOUT.joint_count, LAYOUT.joint_radix
DA_DISTRIBUTION_DIM, DA_REPLAY_ACTION_DIM = distribution_dim(LAYOUT), replay_action_dim(LAYOUT)
SLICES = replay_slices(LAYOUT)
PROB_SLICE, MEAN_SLICE, LOG_STD_SLICE = SLICES['probabilities'], SLICES['mean'], SLICES['log_std']
PRIMITIVE_ONE_HOT_SLICE = SLICES['primitive_one_hot']
FEASIBLE_JOINT_MODES = 12


class _MaskEnv(gym.Env):
    observation_space = gym.spaces.Box(-100.0, 100.0, shape=(OBS_DIM,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(LAYOUT.action_dim,), dtype=np.float32)
    hybrid_layout = LAYOUT

    def __init__(self):
        self.steps = 0

    @staticmethod
    def observation():
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[-LAYOUT.mask_dim:] = FACTOR_MASK
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self.observation(), {}

    def step(self, action):
        self.steps += 1
        reward = -float(np.square(action).sum())
        return self.observation(), reward, False, self.steps >= 20, {}


class DAACTest(unittest.TestCase):
    @staticmethod
    def make_model(env, **kwargs):
        return DAAC(
            'MlpPolicy', env, policy_kwargs={'net_arch': [16, 16]},
            buffer_size=200, learning_starts=5, batch_size=8,
            train_freq=1, gradient_steps=1, policy_delay=2,
            uniform_exploration_steps=0, device='cpu', seed=7,
            **kwargs,
        )

    def test_replay_stores_distribution_and_primitive_action(self):
        env = _MaskEnv()
        model = self.make_model(env)
        self.assertIsInstance(model.replay_buffer, DAACReplayBuffer)
        self.assertEqual(model.replay_buffer.actions.shape[-1], DA_REPLAY_ACTION_DIM)
        model.learn(1)
        stored = th.tensor(model.replay_buffer.actions[0, 0])
        self.assertAlmostEqual(stored[PROB_SLICE].sum().item(), 1.0, places=5)
        self.assertAlmostEqual(
            stored[PRIMITIVE_ONE_HOT_SLICE].sum().item(), 1.0, places=5)
        self.assertEqual(stored[:DA_DISTRIBUTION_DIM].numel(), DA_DISTRIBUTION_DIM)

    def test_actor_probability_support_respects_joint_mask(self):
        env = _MaskEnv()
        model = self.make_model(env)
        observation, _ = env.reset()
        obs_tensor, _ = model.policy.obs_to_tensor(observation[None, :])
        probabilities, _, _, mask = model.actor.distribution_parameters(obs_tensor)
        self.assertEqual(int(mask.sum().item()), FEASIBLE_JOINT_MODES)
        self.assertTrue(th.all(probabilities[mask < 0.5] == 0))
        self.assertAlmostEqual(probabilities.sum().item(), 1.0, places=6)

    def test_primitive_power_endpoint_zeros_inactive_heads(self):
        env = _MaskEnv()
        model = self.make_model(env)
        observation, _ = env.reset()
        obs_tensor, _ = model.policy.obs_to_tensor(observation[None, :])
        # Force AC hold / WM hold / EWH heat: only the EWH head is active.
        ewh = LAYOUT.index['EWH']
        probabilities = th.zeros((1, JOINT_BRANCH_COUNT))
        probabilities[0, 2 * JOINT_RADIX[ewh]] = 1.0
        mean = th.tensor([[0.2, 0.3, 0.4]])
        log_std = -th.ones_like(mean)
        sample = model.actor.sample_from_parameters(
            probabilities, mean, log_std, deterministic=True)
        expected = th.zeros_like(mean)
        head = LAYOUT.head_of[(ewh, 2)]
        expected[0, head] = mean[0, head]
        th.testing.assert_close(sample['primitive_power'], expected)

    def test_icl_interpolation_endpoints_are_exact(self):
        distribution = th.zeros((2, DA_DISTRIBUTION_DIM))
        distribution[:, 0] = 1.0
        distribution[:, MEAN_SLICE] = 0.3
        distribution[:, LOG_STD_SLICE] = 0.2
        one_hot = th.zeros((2, JOINT_BRANCH_COUNT))
        one_hot[:, 7] = 1.0
        power = th.tensor([[0.0, 0.4, -0.2]]).repeat(2, 1)
        at_behavior = DAAC.interpolate_distribution(
            distribution, one_hot, power, th.zeros((2, 1)))
        at_primitive = DAAC.interpolate_distribution(
            distribution, one_hot, power, th.ones((2, 1)))
        th.testing.assert_close(at_behavior, distribution)
        th.testing.assert_close(at_primitive[:, PROB_SLICE], one_hot)
        th.testing.assert_close(at_primitive[:, MEAN_SLICE], power)
        th.testing.assert_close(
            at_primitive[:, LOG_STD_SLICE], -th.ones_like(power))

    def test_training_updates_actor_and_never_updates_actor_target(self):
        env = _MaskEnv()
        model = self.make_model(env)
        actor_before = model.actor.discrete_logits.weight.detach().clone()
        target_before = model.actor_target.discrete_logits.weight.detach().clone()
        model.learn(30)
        self.assertGreater(
            (model.actor.discrete_logits.weight - actor_before).abs().max().item(), 0)
        th.testing.assert_close(
            model.actor_target.discrete_logits.weight, target_before)

    def test_training_save_load_round_trip(self):
        env = _MaskEnv()
        model = self.make_model(env)
        model.learn(30)
        observation, _ = env.reset()
        expected, _ = model.predict(observation, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = f'{tmp}/model'
            model.save(path)
            loaded = DAAC.load(path, env=env, device='cpu')
            actual, _ = loaded.predict(observation, deterministic=True)
        np.testing.assert_allclose(actual, expected)


if __name__ == '__main__':
    unittest.main()
