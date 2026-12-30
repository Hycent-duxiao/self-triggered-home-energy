"""Package boundaries: the agents know only the action-space contract, not the household."""

import ast
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th

from agents.registry import ALGORITHMS
from hybrid_space import CurrentCommand, Factor, HybridLayout

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('hybrid_space', 'hem', 'agents', 'pipeline', 'tools')
# Project packages each package may import (itself excepted).
ALLOWED = {
    'hybrid_space': set(),
    'hem': {'hybrid_space'},
    'agents': {'hybrid_space'},
    'pipeline': {'hybrid_space', 'hem', 'agents'},
    'tools': {'hem'},
}


def imported_packages(package: str) -> set[str]:
    found = set()
    for path in (ROOT / package).glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                found.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                found.add(node.module.split('.')[0])
    return found & set(PACKAGES) - {package}


class DependencyTest(unittest.TestCase):
    def test_packages_import_only_what_their_layer_allows(self):
        for package in PACKAGES:
            with self.subTest(package=package):
                self.assertLessEqual(imported_packages(package), ALLOWED[package])

    def test_the_contract_needs_no_learning_library(self):
        third_party = set()
        for path in (ROOT / 'hybrid_space').glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    third_party.add(node.module.split('.')[0])
        self.assertLessEqual(third_party, {'__future__', 'dataclasses', 'functools', 'itertools',
                                           'math', 'hybrid_space'})


# A toy plant with two units: a heater with one powered branch and a valve without power.
TOY = HybridLayout((
    Factor('heater', ('hold', 'off', 'on'), powered=(2,)),
    Factor('valve', ('hold', 'closed', 'open')),
))
FEATURES = 3


class ToyHybridEnv(gym.Env):
    """Random features, a deadband gap around a held heater power and random branch masks."""

    observation_space = gym.spaces.Box(-10.0, 10.0, (FEATURES + TOY.observation_tail_dim,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (TOY.action_dim,), np.float32)
    hybrid_layout = TOY

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.steps = 0

    def _observation(self):
        masks = (self.rng.random(TOY.mask_dim) < 0.6).astype(np.float32)
        for name in TOY.names:
            masks[TOY.mask_slices[name].start] = 1.0  # HOLD stays feasible
        deadband = np.array([0.4, 0.5], np.float32)
        return np.concatenate((self.rng.normal(size=FEATURES).astype(np.float32), deadband, masks))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self._observation(), {}

    def step(self, action):
        self.steps += 1
        heater = TOY.decode_branch(action[0], TOY.branch_sizes[0])
        reward = -abs(float(action[TOY.n_factors])) if heater == 2 else 0.0
        return self._observation(), reward, self.steps >= 20, False, {}


class ToyGatedEnv(gym.Env):
    """Gate plus a two-entry set point; the observation ends with the held set point."""

    observation_space = gym.spaces.Box(-10.0, 10.0, (FEATURES + 2,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.held, self.steps = np.zeros(2, np.float32), 0
        return np.concatenate((np.ones(FEATURES, np.float32), self.held)), {}

    def step(self, action):
        self.steps += 1
        if action[0] > 0:
            self.held = np.asarray(action[1:], np.float32)
        observation = np.concatenate((np.ones(FEATURES, np.float32), self.held))
        return observation, -float(np.abs(self.held).sum()), self.steps >= 20, False, {}


class ToyIntervalEnv(ToyHybridEnv):
    """The same plant with a self-chosen interval of one or three base steps."""

    hybrid_layout = HybridLayout((*TOY.factors, Factor('NEXT', ('1', '3'))))
    observation_space = gym.spaces.Box(-10.0, 10.0, (FEATURES + hybrid_layout.observation_tail_dim,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (hybrid_layout.action_dim,), np.float32)
    # The first two features show the command that the heater keeps under HOLD.
    current_commands = (CurrentCommand(factor=0, mode_column=0, modes=(None, 0, 1), power_column=1, rated_power=2.0),)

    def _observation(self):
        observation = np.concatenate((super()._observation(), np.ones(2, np.float32)))
        observation[:2] = self.rng.choice([0, 1]), self.rng.uniform(0, 2)
        return observation

    def step(self, action):
        steps, outcomes = (1, 3)[TOY.decode_branch(action[2], 2)], []
        for n in range(1, steps + 1):
            observation, reward, done, _, _ = super().step(np.delete(action, 2))
            outcomes.append((observation, reward, 0.99 ** n))
            if done:
                break
        return *outcomes[-1][:2], done, False, {
            'prefixes': outcomes[:-1], 'discount': outcomes[-1][2], 'decision_steps': len(outcomes)}


class GenericAlgorithmTest(unittest.TestCase):
    """Every algorithm trains, acts and reloads on a layout that is not the household's."""

    SMALL = {'warmup_steps': 10, 'base_steps_per_update': 5, 'batch_size': 8, 'buffer_size': 100, 'device': 'cpu',
             'seed': 1}
    EXTRA = {'da_ac': {'uniform_exploration_steps': 5}}
    ENVIRONMENTS = {'st_mhsac': ToyIntervalEnv, 'taac': ToyGatedEnv, 'sac': ToyGatedEnv}

    def test_each_algorithm_runs_on_a_toy_layout(self):
        th.set_num_threads(1)
        for name in ALGORITHMS:
            with self.subTest(algorithm=name):
                env = self.ENVIRONMENTS.get(name, ToyHybridEnv)()
                # SB3 writes into policy_kwargs, so every model gets its own dictionary.
                model = ALGORITHMS[name]('MlpPolicy', env, policy_kwargs={'net_arch': [16, 16]},
                                         **self.SMALL, **self.EXTRA.get(name, {}))
                model.learn(40)
                self.assertEqual(model._n_updates, (model.base_steps - 10) // 5)
                observation, _ = env.reset()
                action, _ = model.predict(observation, deterministic=True)
                self.assertEqual(action.shape, env.action_space.shape)
                with tempfile.TemporaryDirectory() as directory:
                    model.save(Path(directory) / 'model')
                    restored = type(model).load(Path(directory) / 'model', device='cpu')
                np.testing.assert_array_equal(restored.predict(observation, deterministic=True)[0], action)

    def test_an_environment_without_a_layout_is_refused(self):
        class Plain(ToyHybridEnv):
            hybrid_layout = None
        for name in ('st_mhsac', 'hybrid_sac', 'da_ac'):
            with self.subTest(algorithm=name), self.assertRaisesRegex(ValueError, 'hybrid_layout'):
                ALGORITHMS[name]('MlpPolicy', Plain(), **self.SMALL)

    def test_the_method_needs_the_interval_as_the_last_factor(self):
        with self.assertRaisesRegex(ValueError, 'NEXT'):
            ALGORITHMS['st_mhsac']('MlpPolicy', ToyHybridEnv(), **self.SMALL)


if __name__ == '__main__':
    unittest.main()
