import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch as th

from hem.layout import LAYOUT
from agents.hybrid_sac import HybridSAC, factor_mask_to_joint, joint_action_repr_dim


OBS_DIM = 4 + LAYOUT.observation_tail_dim
# AC hold/cool and WM off masked: 2*2*3 feasible joint modes.
FACTOR_MASK = [0, 1, 0, 1,  1, 0, 1,  1, 1, 1]
FEASIBLE_JOINT_MODES = 12
JOINT_BRANCH_COUNT = LAYOUT.joint_count
JOINT_BRANCH_TUPLES = LAYOUT.joint_tuples
JOINT_ACTION_REPR_DIM = joint_action_repr_dim(LAYOUT)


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
        return self.observation(), 0.0, False, self.steps >= 20, {}


class HybridSACTest(unittest.TestCase):
    @staticmethod
    def make_model(env):
        return HybridSAC(
            'MlpPolicy', env, policy_kwargs={'net_arch': [16, 16]},
            buffer_size=200, learning_starts=5, batch_size=8,
            train_freq=1, gradient_steps=1, device='cpu', seed=7,
        )

    @staticmethod
    def branch_indices(action):
        return [
            int(round((float(action[i]) + 1) * (size - 1) / 2))
            for i, size in enumerate(LAYOUT.branch_sizes)
        ]

    def test_factor_mask_has_exact_outer_product_support(self):
        factor = th.tensor([FACTOR_MASK], dtype=th.float32)
        joint = factor_mask_to_joint(LAYOUT, factor)
        self.assertEqual(JOINT_BRANCH_COUNT, int(np.prod(LAYOUT.branch_sizes)))
        self.assertEqual(tuple(joint.shape), (1, JOINT_BRANCH_COUNT))
        self.assertEqual(int(joint.sum().item()), FEASIBLE_JOINT_MODES)
        for index, enabled in enumerate(joint[0].tolist()):
            expected = 1.0
            for device, branch in zip(LAYOUT.names, JOINT_BRANCH_TUPLES[index]):
                expected *= FACTOR_MASK[LAYOUT.mask_slices[device].start + branch]
            self.assertEqual(enabled, expected)

    def test_invalid_factor_masks_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'shape'):
            factor_mask_to_joint(LAYOUT, th.ones((1, 9)))
        with self.assertRaisesRegex(RuntimeError, 'at least one feasible'):
            factor_mask_to_joint(LAYOUT, th.zeros((1, LAYOUT.mask_dim)))

    def test_policy_never_samples_a_masked_factor_branch(self):
        env = _MaskEnv()
        model = self.make_model(env)
        observation, _ = env.reset()
        tail = observation[-LAYOUT.mask_dim:]
        masks = [tail[LAYOUT.mask_slices[device]] for device in LAYOUT.names]
        for _ in range(200):
            action, _ = model.predict(observation, deterministic=False)
            for mask, index in zip(masks, self.branch_indices(action)):
                self.assertEqual(mask[index], 1)

    def test_inactive_continuous_values_are_zero_in_critic_repr(self):
        env = _MaskEnv()
        model = self.make_model(env)
        # AC hold, WM hold, EWH idle; arbitrary replay powers must be ignored.
        flat = th.tensor([[-1.0, -1.0, 0.0, 0.7, -0.8]])
        representation = model.critic.flat_to_repr(flat)
        self.assertEqual(tuple(representation.shape), (1, JOINT_ACTION_REPR_DIM))
        th.testing.assert_close(representation[0, -LAYOUT.n_slots:],
                                th.zeros(LAYOUT.n_slots))

    def test_the_exact_value_scores_every_mode_with_the_critics(self):
        """Against the plain forward pass, one mode at a time: values and gradients to the powers."""
        model = self.make_model(_MaskEnv())
        model.learn(30)
        observations = th.randn(4, OBS_DIM)
        observations[:, -LAYOUT.mask_dim:] = th.tensor(FACTOR_MASK, dtype=th.float32)
        actions = model.actor.sample(observations)['all_action_reprs'].detach()
        self.assertEqual(tuple(actions.shape), (4, JOINT_BRANCH_COUNT, JOINT_ACTION_REPR_DIM))
        fast, plain = (actions.clone().requires_grad_() for _ in range(2))
        weight = th.randn(4, JOINT_BRANCH_COUNT)
        q = model._all_mode_q(observations, fast, model.critic)
        expected = th.stack([th.cat(model.critic(observations, plain[:, mode]), 1).min(1).values
                             for mode in range(JOINT_BRANCH_COUNT)], 1)
        th.testing.assert_close(q, expected, rtol=1e-5, atol=1e-5)
        (q * weight).sum().backward()
        (expected * weight).sum().backward()
        powered = model.actor.active_heads.sum(1) > 0
        powers = fast.grad[:, powered, JOINT_BRANCH_COUNT:]
        th.testing.assert_close(powers, plain.grad[:, powered, JOINT_BRANCH_COUNT:], rtol=1e-4, atol=1e-6)
        self.assertGreater(powers.abs().max().item(), 0)
        self.assertEqual(fast.grad.abs().sum().item(), fast.grad[..., JOINT_BRANCH_COUNT:].abs().sum().item())

    def test_discrete_entropy_matches_number_of_feasible_joint_modes(self):
        env = _MaskEnv()
        model = self.make_model(env)
        observation, _ = env.reset()
        obs_tensor, _ = model.policy.obs_to_tensor(observation[None, :])
        sample = model.actor.sample(obs_tensor)
        self.assertAlmostEqual(sample['discrete_entropy'].item(), np.log(FEASIBLE_JOINT_MODES), places=5)

    def test_training_and_save_load_round_trip(self):
        env = _MaskEnv()
        model = self.make_model(env)
        before = model.actor.joint_logits.weight.detach().clone()
        model.learn(30)
        delta = (model.actor.joint_logits.weight.detach() - before).abs()
        self.assertGreater(delta.max().item(), 0)
        observation, _ = env.reset()
        expected, _ = model.predict(observation, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = f'{tmp}/model'
            model.save(path)
            loaded = HybridSAC.load(path, env=env, device='cpu')
            actual, _ = loaded.predict(observation, deterministic=True)
        np.testing.assert_allclose(actual, expected)


if __name__ == '__main__':
    unittest.main()
