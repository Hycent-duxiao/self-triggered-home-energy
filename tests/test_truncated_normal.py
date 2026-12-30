"""Powers outside the deadband against SciPy and against numerical derivatives (agents/truncated_normal.py)."""

import unittest
from unittest import mock

import numpy as np
import torch as th
from gymnasium.spaces import Box
from scipy.special import log_ndtr, ndtri_exp

from agents import truncated_normal
from agents.truncated_normal import _InverseLogNormalCDF, reference_masses, truncated_powers

th.set_num_threads(1)


class TruncatedNormalTest(unittest.TestCase):
    def test_the_quantile_from_log_probabilities(self):
        logp = th.tensor([-1e-8, -.1, -1., -20., -40., -100., -1000., -1e6], dtype=th.float64)
        np.testing.assert_allclose(_InverseLogNormalCDF.apply(logp).numpy(), ndtri_exp(logp.numpy()), rtol=2e-9, atol=2e-9)
        points = th.tensor([-0.2, -5., -40., -100.], dtype=th.float64, requires_grad=True)
        th.autograd.gradcheck(_InverseLogNormalCDF.apply, (points,), atol=1e-7, rtol=1e-5)

    def test_powers_and_densities_of_both_tails(self):
        """Samples are quantiles of the Gaussian cut off at the bound; densities refer to the action coordinate."""
        mean = th.tensor([[.3, -.7, 2.]], dtype=th.float64)
        log_std = th.tensor([[-.8, .1, -1.]], dtype=th.float64)
        lower, upper = th.tensor([[.49, 0., .7]], dtype=th.float64), th.tensor([[.51, .1, 1.]], dtype=th.float64)
        uniform = th.tensor([[[.2, .8], [.3, .7], [.4, .6]]], dtype=th.float64)
        powers, densities = truncated_powers(mean, log_std, lower, upper, uniform)
        for head in range(3):
            for tail, sign in enumerate((1, -1)):
                bound = float((lower if tail == 0 else upper)[0, head])
                if bound in (0., 1.):
                    continue   # an empty tail
                m, s = float(mean[0, head]), float(log_std[0, head].exp())
                log_mass = log_ndtr(sign * (np.arctanh(2 * bound - 1) - m) / s)
                z = sign * ndtri_exp(log_mass + np.log(float(uniform[0, head, tail])))
                raw = m + s * z
                log_jacobian = 2 * (np.log(2) - raw - np.logaddexp(0., -2 * raw))   # of tanh
                density = -.5 * z * z - np.log(s) - .5 * np.log(2 * np.pi) - log_jacobian - log_mass
                self.assertAlmostEqual(float(powers[0, head, tail]), np.tanh(raw), places=6)
                self.assertAlmostEqual(float(densities[0, head, tail]), density, places=10)

    def test_without_a_deadband_the_upper_tail_is_the_whole_gaussian(self):
        rng = np.random.default_rng(0)
        mean, log_std, u = (th.as_tensor(rng.normal(size=(50, 3)) * .5) for _ in range(3))
        u = th.special.ndtr(u)
        none = th.zeros(50, 3)
        powers, densities = truncated_powers(mean, log_std, none, none, th.stack((u, u), -1))
        z = -th.special.ndtri(u)   # the upper tail counts quantiles from above
        latent = mean + log_std.exp() * z
        normal = th.distributions.Normal(mean, log_std.exp()).log_prob(latent) - th.log1p(-latent.tanh().square())
        th.testing.assert_close(powers[..., 1], latent.tanh(), atol=1e-6, rtol=0)
        th.testing.assert_close(densities[..., 1], normal, atol=1e-9, rtol=1e-9)
        masses, gap = reference_masses(none, none)
        th.testing.assert_close(masses, th.tensor([0., 1.], dtype=th.float64).expand(50, 3, 2))
        self.assertEqual(float(gap.max()), 0.0)

    def test_gradients(self):
        lower, upper = th.tensor([[.31, 0., .72]], dtype=th.float64), th.tensor([[.35, 0., 1.]], dtype=th.float64)
        uniform = th.tensor([[[.27, .71], [.2, .8], [.3, .6]]], dtype=th.float64)
        mean = th.tensor([[.2, -.4, .6]], dtype=th.float64, requires_grad=True)
        log_std = th.tensor([[-.5, -.3, .1]], dtype=th.float64, requires_grad=True)
        # Rounding to float32 steps has no derivative that finite differences could see.
        with mock.patch.object(truncated_normal, 'outward', lambda powers, lo, hi: powers):
            th.autograd.gradcheck(lambda m, s: truncated_powers(m, s, lower, upper, uniform), (mean, log_std),
                                  atol=2e-6, rtol=2e-5)

    def test_gradients_stay_finite_at_the_limits_of_the_parameters(self):
        for m, s in ((0., -10.), (20., -10.), (-20., 2.), (0., 2.)):
            mean = th.full((1, 3), m, dtype=th.float64, requires_grad=True)
            log_std = th.full((1, 3), s, dtype=th.float64, requires_grad=True)
            powers, densities = truncated_powers(mean, log_std, th.tensor([[0., .3, .98]]), th.tensor([[.02, .4, 1.]]),
                                                 th.full((1, 3, 2), .5, dtype=th.float64))
            (powers.sum() + densities.sum()).backward()
            self.assertTrue(all(th.isfinite(x).all() for x in (powers, densities, mean.grad, log_std.grad)), (m, s))

    def test_float32_powers_stay_outside_the_deadband(self):
        """The household decides in float64 with its own held power; the policy sees and gives float32 numbers."""
        rng, delta = np.random.default_rng(1), .03
        held = np.concatenate([rng.uniform(.001, .999, (4000, 3)), rng.uniform(.029, .035, (2000, 3)),
                               1 - rng.uniform(.029, .035, (2000, 3))])
        lower, upper = (held - delta).clip(0), (held + delta).clip(max=1)
        seen = [th.as_tensor(bound, dtype=th.float32) for bound in (lower, upper)]
        # Quantiles next to the bound: the hardest case.
        uniform = th.as_tensor(np.stack([1 - 10. ** rng.uniform(-16, -1, held.shape)] * 2, -1))
        powers, _ = truncated_powers(th.as_tensor(rng.normal(size=held.shape)), th.zeros(held.shape), *seen, uniform)
        action = powers.float().numpy()
        box = Box(-1, 1, action.shape, np.float32)
        action = box.low + .5 * (action + 1) * (box.high - box.low)   # as Stable-Baselines3 passes it on
        self.assertEqual(action.dtype, np.float32)
        distance = np.abs((action.astype(float) + 1) / 2 - held[..., None])
        exists = np.stack([lower > 0, upper < 1], -1)
        self.assertGreaterEqual(distance[exists].min(), delta)
        self.assertGreater(np.mean(distance[exists] < delta + 1e-6), .3)   # the test does reach the bounds

    def test_reference_masses(self):
        """Weights of the initial policy: the Gaussian N(0, exp(-1)^2) before the deadband is cut out."""
        lower, upper = th.tensor([[.49, 0., .7]], dtype=th.float64), th.tensor([[.51, .1, 1.]], dtype=th.float64)
        masses, gap = reference_masses(lower, upper)
        sample = np.tanh(np.random.default_rng(2).normal(size=400_000) * np.exp(-1)) / 2 + .5
        for head in range(3):
            lo, hi = float(lower[0, head]), float(upper[0, head])
            counted = np.mean(sample < lo), np.mean(sample > hi), np.mean((sample >= lo) & (sample <= hi))
            np.testing.assert_allclose([*masses[0, head], gap[0, head]], counted, atol=.004)


if __name__ == '__main__':
    unittest.main()
