"""Powers outside a deadband: the two tails of a tanh-Gaussian around the interval [lower, upper] in [0, 1].

Tail 0 lies below ``lower`` and tail 1 above ``upper``. ``lower`` = 0 empties tail 0 and ``upper`` = 1 tail 1;
``lower`` = ``upper`` = 0 leaves tail 1 with the whole Gaussian. Powers and densities refer to the coordinate
[-1, 1] of the action; computation is in float64 to keep small tail probabilities.
"""

from __future__ import annotations

import math

import torch as th
from torch.nn import functional as F

from agents.common import constant

EDGE = 2.0 ** -53   # uniform numbers stay inside (0, 1)
GRID = 2.0 ** 23    # float32 steps in [1, 2)


class _InverseLogNormalCDF(th.autograd.Function):
    """Normal quantile from log probability without underflow in the tails."""

    @staticmethod
    def forward(ctx, log_p):
        z = th.special.ndtri(log_p.clamp_min(-36).exp())
        # Newton on log Phi(z), initialized by the leading Gaussian tail term.
        extreme = log_p < -36.0
        on_gpu = log_p.device.type == 'cuda'     # there for every entry: to ask which are extreme would take longer
        if on_gpu or th.any(extreme):
            target = log_p.clamp_max(-36.0) if on_gpu else log_p[extreme]
            tail = -th.sqrt(-2.0 * target)
            for _ in range(4):      # reaches the precision of float64 for every log_p < -36
                log_cdf = th.special.log_ndtr(tail)
                cdf_over_pdf = (log_cdf + 0.5 * tail.square() + 0.5 * math.log(2 * math.pi)).exp()
                tail = tail - (log_cdf - target) * cdf_over_pdf
            if on_gpu:
                z = th.where(extreme, tail, z)
            else:
                z[extreme] = tail
        ctx.save_for_backward(z, log_p)
        return z

    @staticmethod
    def backward(ctx, grad):
        z, log_p = ctx.saved_tensors
        # dz/dlog(p) = Phi(z)/phi(z).
        return grad * (log_p + 0.5 * z.square() + 0.5 * math.log(2 * math.pi)).exp()


def truncated_powers(mean, log_std, lower, upper, uniform):
    """Power and log density of both tails, [batch, head, tail], at the quantiles ``uniform`` of each tail."""
    mean, log_std = mean.double(), log_std.double()
    lower, upper, uniform = lower.double(), upper.double(), uniform.double()
    std, sides = log_std.exp(), constant((1.0, -1.0), mean.device, mean.dtype)
    bounds = th.stack((lower, upper), -1)
    nonempty = th.stack((lower > 0, upper < 1), -1)
    whole = th.stack((lower == 1, upper == 0), -1)
    # Finite dummy endpoints prevent 0*inf in inactive autograd branches.
    inside = th.where((bounds > 0) & (bounds < 1), bounds, th.full_like(bounds, 0.5))
    log_mass = th.special.log_ndtr((th.atanh(2 * inside - 1) - mean[..., None]) / std[..., None] * sides)
    log_mass = th.where(whole | ~nonempty, th.zeros_like(log_mass), log_mass)
    z = _InverseLogNormalCDF.apply(log_mass + uniform.log()) * sides
    latent = mean[..., None] + std[..., None] * z
    log_density = (-0.5 * z.square() - log_std[..., None] - 0.5 * math.log(2 * math.pi)
                   - 2 * (math.log(2) - latent - F.softplus(-2 * latent)))
    return outward(latent.tanh(), lower, upper), log_density - log_mass


def outward(powers, lower, upper):
    """Powers as float32 actions that stay outside the deadband.

    The bounds are float32 observations of float64 numbers, and a float32 action is rounded again on its way to the
    household (a + 1 - 1). Multiples of 1/GRID survive that rounding. The next but one outside an observed bound also
    covers the error of the observation. Densities and gradients remain those of the continuous policy
    (straight-through, below 1e-6).
    """
    lo = ((2 * lower - 1) * GRID).floor().sub(1).div(GRID).clamp_min(-1)
    hi = ((2 * upper - 1) * GRID).ceil().add(1).div(GRID).clamp_max(1)
    rounded = powers.float().double()
    corrected = th.stack((th.minimum(rounded[..., 0], lo), th.maximum(rounded[..., 1], hi)), -1)
    corrected = th.where((upper > lower)[..., None], corrected, rounded)
    return powers + (corrected - powers).detach()


def reference_masses(lower, upper):
    """Probability of both tails and of the deadband under the reference proposal N(0, exp(-1)^2)."""
    bounds = th.stack((lower.double(), upper.double()), -1)
    inside = th.where((bounds > 0) & (bounds < 1), bounds, th.full_like(bounds, .5))
    mass = th.special.log_ndtr(th.atanh(2 * inside - 1) * math.e * constant((1.0, -1.0), lower.device, th.float64)).exp()
    empty, whole = th.stack((lower <= 0, upper >= 1), -1), th.stack((lower >= 1, upper <= 0), -1)
    mass = mass.masked_fill(empty, 0.0).masked_fill(whole, 1.0)
    return mass, (1 - mass.sum(-1)).clamp(0, 1)
