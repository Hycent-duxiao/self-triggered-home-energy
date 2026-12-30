"""Decision timing of a controller: when it decides next, while all devices hold.

One step of these wrappers is one decision that covers several 5-min base steps. Inside it every device receives
HOLD; the runtime shield may still force a command, such as switching the AC off when the last occupant leaves. A
change of occupancy or the end of the episode ends a decision early.

* :class:`ChosenInterval`: every action also chooses the interval to the next decision (the extra factor NEXT of the
  hybrid layout, all branches feasible).
* :class:`FixedInterval`: a decision every ``steps`` base steps.

With ``gamma`` (training) the reward of a decision is the discounted sum over its base steps and
:class:`ChosenInterval` charges ``decision_cost``. Without it (evaluation) rewards are summed plainly and no decision
is charged, so the return is that of the base steps. The step info holds the number of base steps covered
(``decision_steps``), the discount of the value that follows (``discount``) and the proposed commands of every base
step (``proposals``).
"""

from __future__ import annotations

import gymnasium
import numpy as np

from hem.layout import LAYOUT
from hybrid_space import Factor, HybridLayout

NEXT = 'NEXT'
HOLD_ALL = {name: {'control': 0, 'state_expectation': 0, 'power_expectation': 0.0} for name in LAYOUT.names}


def extend(layout: HybridLayout, intervals: tuple[int, ...]) -> HybridLayout:
    """``layout`` and the factor NEXT, whose branch b waits ``intervals[b]`` base steps."""
    return HybridLayout((*layout.factors, Factor(NEXT, tuple(str(steps) for steps in intervals))))


class DecisionTiming(gymnasium.Wrapper):
    """Applies one action for several base steps."""

    def __init__(self, env, *, gamma: float | None):
        super().__init__(env)
        self.gamma = gamma

    def _decide(self, action, steps: int):
        """Applies ``action`` for up to ``steps`` base steps.

        Returns the observation, the reward sum and the discount after every base step covered, and the end flags and
        info of the last one.
        """
        raw, gamma = self.env.unwrapped, 1.0 if self.gamma is None else self.gamma
        occupancy = raw.state['occupancy_history'][-1]
        # An interface between this wrapper and the household extends the observation of a held step, too.
        complete = getattr(self.env, 'observation', lambda obs: obs)
        obs, reward, terminated, truncated, info = self.env.step(action)
        outcomes, proposals = [(obs, float(reward), gamma)], [info['shield']['proposed_device_action']]
        weight = 1.0
        while (len(outcomes) < steps and not (terminated or truncated)
               and raw.state['occupancy_history'][-1] == occupancy):
            weight *= gamma
            obs, reward, terminated, truncated, info = raw.step_commands(
                {name: dict(command) for name, command in HOLD_ALL.items()})
            total = outcomes[-1][1] + weight * float(reward)
            outcomes.append((complete(obs), total, gamma ** (len(outcomes) + 1)))
            proposals.append(info['shield']['proposed_device_action'])
        return outcomes, terminated, truncated, {
            **info, 'proposals': proposals, 'decision_interval': steps, 'decision_steps': len(outcomes),
            'discount': outcomes[-1][2]}


class ChosenInterval(DecisionTiming):
    """Semi-Markov view of the household with a self-chosen decision interval.

    In training the info also lists the outcome after every base step but the last (``prefixes``): what the same
    commands with a shorter interval would have given.
    """

    def __init__(self, env, intervals: tuple[int, ...], *, gamma: float | None, decision_cost: float):
        super().__init__(env, gamma=gamma)
        self.intervals = tuple(int(steps) for steps in intervals)
        if list(self.intervals) != sorted(set(self.intervals)) or self.intervals[0] < 1:
            raise ValueError('intervals must be increasing positive numbers of base steps')
        self.hybrid_layout = extend(env.get_wrapper_attr('hybrid_layout'), self.intervals)
        self.decision_cost = 0.0 if gamma is None else float(decision_cost)
        self.next_index = self.hybrid_layout.index[NEXT]
        size = env.observation_space.shape[0] + len(self.intervals)
        self.observation_space = gymnasium.spaces.Box(-1e5, 1e5, (size,), np.float32)
        self.action_space = gymnasium.spaces.Box(-1, 1, (self.hybrid_layout.action_dim,), np.float32)

    def observation(self, obs):
        # NEXT is the last factor, so its masks are the last entries.
        return np.concatenate([obs, np.ones(len(self.intervals))]).astype(np.float32)

    def observation_normalization(self):
        offsets, scales = self.env.get_wrapper_attr('observation_normalization')()
        count = len(self.intervals)
        return np.concatenate([offsets, np.zeros(count)]), np.concatenate([scales, np.ones(count)])

    def interval_of(self, action) -> int:
        return self.intervals[self.hybrid_layout.decode_branch(action[self.next_index], len(self.intervals))]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        outcomes, terminated, truncated, info = self._decide(
            np.delete(action, self.next_index), self.interval_of(action))
        outcomes = [(self.observation(obs), total - self.decision_cost, discount) for obs, total, discount in outcomes]
        info['prefixes'] = outcomes[:-1] if self.gamma is not None else []
        return *outcomes[-1][:2], terminated, truncated, info


class FixedInterval(DecisionTiming):
    """A decision every ``steps`` base steps, for a controller that chooses commands only."""

    def __init__(self, env, steps: int, *, gamma: float | None):
        super().__init__(env, gamma=gamma)
        self.steps = int(steps)

    def step(self, action):
        outcomes, terminated, truncated, info = self._decide(action, self.steps)
        return *outcomes[-1][:2], terminated, truncated, info
