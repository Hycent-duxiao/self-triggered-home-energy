"""The faster building blocks (agents/fast_rl.py) against the plain code they replace."""

import unittest

import torch as th
from stable_baselines3.common.utils import polyak_update as original_polyak_update
from torch import nn

from agents.fast_rl import min_q_candidates, polyak_update

th.set_num_threads(1)


def networks(count=2, hidden=(64, 32), features=16, actions=6, activation=nn.ReLU):
    result = []
    for _ in range(count):
        layers, last = [], features + actions
        for width in hidden:
            layers += [nn.Linear(last, width), activation()]
            last = width
        result.append(nn.Sequential(nn.Sequential(*layers), nn.Linear(last, 1)))
    return result


def plain(critics, features, rows, actions):
    return th.cat([q(th.cat([features[rows], actions], 1)) for q in critics], 1).min(1, keepdim=True).values


class FastTest(unittest.TestCase):
    def test_the_smaller_q_value_and_its_gradient(self):
        th.manual_seed(0)
        for hidden in ((64, 32), (256, 256)):
            critics, features = networks(hidden=hidden), th.randn(50, 16)
            rows, actions, weight = th.arange(50).repeat_interleave(13), th.randn(650, 6), th.randn(650, 1)
            grad_rows, grad_cols = th.arange(0, 650, 3), th.tensor([4, 5])
            a, b = actions.clone().requires_grad_(), actions.clone().requires_grad_()
            want, got = plain(critics, features, rows, a), min_q_candidates(critics, features, rows, b, grad_rows, grad_cols)
            th.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
            (want * weight).sum().backward()
            (got * weight).sum().backward()
            expected = th.zeros_like(actions)
            expected[grad_rows[:, None], grad_cols] = a.grad[grad_rows[:, None], grad_cols]
            th.testing.assert_close(b.grad, expected, atol=1e-5, rtol=1e-4)

    def test_what_it_cannot_do_is_refused(self):
        features, rows, actions = th.randn(4, 16), th.arange(4), th.randn(4, 6)
        with self.assertRaises(TypeError):
            min_q_candidates(networks(activation=nn.Tanh), features, rows, actions)
        with self.assertRaises(ValueError):   # the gradient of the state encoding would be lost
            min_q_candidates(networks(), features.requires_grad_(), rows, actions)

    def test_the_target_update(self):
        th.manual_seed(1)
        source, target = ([p.detach() for p in networks(1)[0].parameters()] for _ in range(2))
        reference = [t.clone() for t in target]
        for _ in range(100):
            polyak_update(source, target, .005)
            original_polyak_update(source, reference, .005)
        for a, b in zip(target, reference):
            th.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
