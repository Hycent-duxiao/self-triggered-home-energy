"""Helpers shared by the hybrid-action algorithms."""

from __future__ import annotations

from functools import lru_cache

import torch as th
from torch import nn

from hybrid_space import HybridLayout


@lru_cache(maxsize=None)
def constant(values: tuple, device: th.device, dtype: th.dtype | None = None) -> th.Tensor:
    """The tensor of ``values``, made once: a recorded step (agents/recorded.py) cannot copy from the CPU."""
    return th.tensor(values, dtype=dtype, device=device)


def pick(p, points):
    """Index at the quantile ``points``, [..., 1], of the probabilities in the last dimension of ``p``."""
    cumulative = p.cumsum(-1)
    return (cumulative < points * cumulative[..., -1:]).sum(-1).clamp(max=p.shape[-1] - 1)


def draw(p, generator=None):
    """One index per row, drawn with the probabilities ``p``."""
    if p.device.type == 'cpu':
        return th.multinomial(p, 1, generator=generator).squeeze(1)
    # The checks of multinomial wait for the GPU.
    return pick(p, th.rand((len(p), 1), dtype=th.float64, device=p.device, generator=generator))


def mlp(input_dim: int, hidden: list[int], activation: type[nn.Module]) -> tuple[nn.Sequential, int]:
    """Hidden layers with ``activation`` after each; returns the network and its output width."""
    layers: list[nn.Module] = []
    last = input_dim
    for width in hidden:
        layers.extend((nn.Linear(last, width), activation()))
        last = width
    return nn.Sequential(*layers), last


def attach_layout(algorithm) -> HybridLayout:
    """Pass the environment's hybrid action layout to the policy of ``algorithm``.

    The environment exposes it as ``hybrid_layout``. It becomes a policy argument,
    so a saved model is restored with its layout and needs no environment.
    """
    layout = algorithm.policy_kwargs.get('layout')
    if layout is None:
        if algorithm.env is None:
            raise ValueError(f'{type(algorithm).__name__} needs an environment with a hybrid_layout')
        layout = algorithm.env.get_attr('hybrid_layout')[0]
        if not isinstance(layout, HybridLayout):
            raise ValueError(f'{type(algorithm).__name__} needs an environment with a hybrid_layout')
        algorithm.policy_kwargs = {**algorithm.policy_kwargs, 'layout': layout}
    if algorithm.action_space.shape != (layout.action_dim,):
        raise ValueError(f'{type(algorithm).__name__} needs the {layout.action_dim}-dimensional hybrid '
                         f'action of its layout, got {algorithm.action_space.shape}')
    return layout
