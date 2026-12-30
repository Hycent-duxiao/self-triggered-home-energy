"""Masked hybrid action space: the contract between an environment and the agents.

An action has one discrete *factor* per controllable unit. Branch 0 of every unit
is HOLD: nothing is transmitted and the unit keeps its last command. Every other
branch transmits a command, and some of them carry a continuous parameter in
[-1, 1] (for example a power set point) produced by a conditional *head* of its own.
A factor may also stand for a choice that is no command, such as the time of the
next decision; its branches are all alternatives, and there may be only one.

With a command deadband, the admissible parameter values of a head split into a
lower and an upper interval around the held value, so the executed action of a
factor is one of its *components*: an atom (HOLD or a branch without parameter), or
one side (0 lower, 1 upper) of a parameterized branch.

Vectors exchanged with the environment:

* action, ``action_dim`` entries: the branch code of every factor (branches equally
  spaced on [-1, 1]), then one parameter *slot* per factor with parameterized
  branches, holding the coordinate of its active head (ignored otherwise);
* observation tail, ``observation_tail_dim`` entries at the end of the observation:
  the deadband interval [lower, upper] of every head in [0, 1] coordinates
  (``deadband_dim``), then the 0/1 masks of the feasible branches (``mask_dim``).

Critic action (``action_repr_dim``): the one-hot branch of every factor, then the
parameter slots, zero when the selected branch carries no parameter.

The module depends on no environment and no learning library.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import cached_property


@dataclass(frozen=True)
class Factor:
    """One discrete factor: branch names (branch 0 is HOLD) and parameterized branches."""

    name: str
    branches: tuple[str, ...]
    powered: tuple[int, ...] = ()

    def __post_init__(self):
        if not self.branches:
            raise ValueError(f'{self.name}: a factor needs at least one branch')
        if len(set(self.powered)) != len(self.powered) or not all(
                0 < branch < len(self.branches) for branch in self.powered):
            raise ValueError(f'{self.name}: powered branches must be distinct command branches')


@dataclass(frozen=True)
class CurrentCommand:
    """Where an observation shows the command that a unit keeps executing under HOLD.

    ``modes[branch]`` is the mode that a branch transmits (None for HOLD, 0 without power). The observation holds the
    current mode in ``mode_column`` and the current power, in the unit of ``rated_power``, in ``power_column``.
    """

    factor: int
    mode_column: int
    modes: tuple[int | None, ...]
    power_column: int
    rated_power: float


@dataclass(frozen=True)
class HybridLayout:
    """Shapes and indices of a masked hybrid action space with ``factors``."""

    factors: tuple[Factor, ...]

    def __post_init__(self):
        if not self.factors:
            raise ValueError('a hybrid layout needs at least one factor')
        if len({factor.name for factor in self.factors}) != len(self.factors):
            raise ValueError('factor names must be unique')

    # Factors and branch masks.
    @cached_property
    def names(self) -> tuple[str, ...]:
        return tuple(factor.name for factor in self.factors)

    @cached_property
    def index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.names)}

    @cached_property
    def n_factors(self) -> int:
        return len(self.factors)

    @cached_property
    def branch_sizes(self) -> tuple[int, ...]:
        return tuple(len(factor.branches) for factor in self.factors)

    @cached_property
    def mask_dim(self) -> int:
        return sum(self.branch_sizes)

    @cached_property
    def mask_slices(self) -> dict[str, slice]:
        ends = list(itertools.accumulate(self.branch_sizes))
        return {name: slice(end - size, end)
                for name, size, end in zip(self.names, self.branch_sizes, ends)}

    # Conditional parameter heads and their deadband intervals.
    @cached_property
    def heads(self) -> tuple[tuple[int, int], ...]:
        """(factor, branch) of every head, factor-major."""
        return tuple((i, branch) for i, factor in enumerate(self.factors) for branch in factor.powered)

    @cached_property
    def n_heads(self) -> int:
        return len(self.heads)

    @cached_property
    def head_of(self) -> dict[tuple[int, int], int]:
        return {pair: head for head, pair in enumerate(self.heads)}

    @cached_property
    def deadband_dim(self) -> int:
        return 2 * self.n_heads

    # Parameter slots of the action.
    @cached_property
    def slot_factors(self) -> tuple[int, ...]:
        """Factors that own a parameter slot, in slot order."""
        return tuple(i for i, factor in enumerate(self.factors) if factor.powered)

    @cached_property
    def slot_of(self) -> dict[int, int]:
        return {factor: slot for slot, factor in enumerate(self.slot_factors)}

    @cached_property
    def n_slots(self) -> int:
        return len(self.slot_factors)

    @cached_property
    def slot_heads(self) -> tuple[tuple[int, int, tuple[int, ...], tuple[int, ...]], ...]:
        """(slot, factor, its powered branches, their heads) of every slot."""
        return tuple(
            (slot, i, self.factors[i].powered,
             tuple(self.head_of[(i, branch)] for branch in self.factors[i].powered))
            for slot, i in enumerate(self.slot_factors))

    # Vector sizes.
    @cached_property
    def action_dim(self) -> int:
        return self.n_factors + self.n_slots

    @cached_property
    def action_repr_dim(self) -> int:
        return self.mask_dim + self.n_slots

    @cached_property
    def observation_tail_dim(self) -> int:
        return self.deadband_dim + self.mask_dim

    # Executed components under a deadband.
    @cached_property
    def components(self) -> tuple[tuple[tuple[int, int, int], ...], ...]:
        """Per factor: (branch, head or -1, side or -1) of every component."""
        return tuple(
            tuple(component
                  for branch in range(len(factor.branches))
                  for component in (
                      ((branch, self.head_of[(i, branch)], 0), (branch, self.head_of[(i, branch)], 1))
                      if branch in factor.powered else ((branch, -1, -1),)))
            for i, factor in enumerate(self.factors))

    @cached_property
    def component_counts(self) -> tuple[int, ...]:
        return tuple(len(components) for components in self.components)

    @cached_property
    def n_components(self) -> int:
        return sum(self.component_counts)

    # Joint modes: the product of all factors' branches.
    @cached_property
    def joint_count(self) -> int:
        return math.prod(self.branch_sizes)

    @cached_property
    def joint_tuples(self) -> tuple[tuple[int, ...], ...]:
        """Branch of every factor in each joint mode; the first factor varies slowest."""
        return tuple(itertools.product(*(range(size) for size in self.branch_sizes)))

    @cached_property
    def joint_radix(self) -> tuple[int, ...]:
        """Place value of every factor in the joint mode index."""
        return tuple(math.prod(self.branch_sizes[i + 1:]) for i in range(self.n_factors))

    # Observation tail and branch codes.
    def mask_tail(self, observation):
        """Branch masks: the last ``mask_dim`` entries (NumPy or torch, any batch shape)."""
        return observation[..., -self.mask_dim:]

    def deadband_tail(self, observation):
        """Deadband intervals, which precede the branch masks."""
        return observation[..., -self.observation_tail_dim:-self.mask_dim]

    @staticmethod
    def branch_code(branch: int, size: int) -> float:
        """Action entry of ``branch`` among ``size`` equally spaced codes on [-1, 1] (-1 for a single branch)."""
        return 2.0 * branch / max(size - 1, 1) - 1.0

    @staticmethod
    def decode_branch(value: float, size: int) -> int:
        """Nearest branch of an action entry (inverse of :meth:`branch_code`)."""
        scaled = (min(max(float(value), -1.0), 1.0) + 1.0) * (size - 1) / 2.0
        return int(min(max(round(scaled), 0), size - 1))
