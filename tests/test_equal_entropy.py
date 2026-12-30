"""The control with an equal entropy weight: only the dependence of the entropy bonus on the length is removed."""
import unittest

import numpy as np
import torch as th

from pipeline.config import resolve
from pipeline.train import build_env, make_model

SMALL = {'warmup_steps': 300, 'batch_size': 64, 'buffer_size': 2000}


def make(method, **options):
    run = resolve(method, 0)
    return make_model(run, build_env(run, 'train'), device='cpu', **{**SMALL, **options})


class EqualEntropyTest(unittest.TestCase):
    def test_the_weights(self):
        ours, equal, one = (make(m).interval_weights().double().numpy() for m in ('st_mhsac', 'equal_entropy', 'unweighted_entropy'))
        length = np.array([(1 - .99 ** n) / (1 - .99) for n in range(1, 13)])
        np.testing.assert_allclose(ours, length, rtol=1e-6)
        np.testing.assert_allclose(equal, np.full(12, length.mean()), rtol=1e-6)
        np.testing.assert_allclose(one, np.ones(12))
        self.assertAlmostEqual(.05 * length.mean(), .313, places=3)

    def test_the_interval_choice_keeps_its_temperature(self):
        p = th.softmax(th.randn(5, 12, dtype=th.float64), 1)
        ours, equal, one = (make(m)._interval_penalty(p) for m in ('st_mhsac', 'equal_entropy', 'unweighted_entropy'))
        th.testing.assert_close(ours, equal, rtol=1e-6, atol=0)
        self.assertGreater((ours / one).min().item(), 6)

    def test_the_bonus_enters_every_loss_with_the_same_weight(self):
        """Values of the intervals, the target and the command loss differ from those of ST-MHSAC by the weights alone."""
        ours, equal = make('st_mhsac'), make('equal_entropy')
        equal.policy.load_state_dict(ours.policy.state_dict())
        env = ours.get_env()
        obs = [env.reset()]
        for _ in range(63):
            obs.append(env.step(ours.predict(obs[-1])[0])[0])
        obs = th.as_tensor(np.concatenate(obs))
        w, mean = ours.interval_weights().double(), ours.interval_weights().double().mean()

        def values(model):
            th.manual_seed(3)
            return model._interval_values(obs, model._scorer(obs))
        th.manual_seed(3)
        rows = th.arange(len(obs)).repeat_interleave(12)
        uniform, points = ours._random_numbers(len(obs), 'cpu')
        entropy = ours.actor.commands(obs[rows], th.arange(12).repeat(len(obs)), uniform=uniform[rows], points=points[rows])['entropy']
        th.testing.assert_close(values(equal) - values(ours), .05 * (mean - w) * entropy.reshape(-1, 12).double(), rtol=0, atol=2e-4)

        def target(model):
            model._target_generator.manual_seed(4)
            return model._next_value(obs)
        sample = ours.actor.sample(obs, generator=th.Generator().manual_seed(4))
        expected = -.05 * (mean - w[sample['interval']])[:, None] * sample['log_prob'].double()
        th.testing.assert_close((target(equal) - target(ours)).double(), expected, rtol=0, atol=2e-4)


if __name__ == '__main__':
    unittest.main()
