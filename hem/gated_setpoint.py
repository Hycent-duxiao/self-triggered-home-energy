"""Gated set-point interface of the household, used by TAAC.

The action is one global gate followed by a complete set point of every device, in
the order and format of the every-step interface (mode scores, then the power
coordinate of powered devices). A positive gate sends the new set point to every
device; otherwise the previous one is repeated and no command is transmitted. The
observation ends with the set point currently registered in the devices, so a
controller can propose to repeat it.
"""

from __future__ import annotations

import gymnasium
import numpy as np

from hem.gym_env import DEVICE_NAMES, HouseholdEnv, score_action_dim

SETPOINT_SIZES = tuple(score_action_dim(name, 'every_step') for name in DEVICE_NAMES)
SETPOINT_DIM = sum(SETPOINT_SIZES)


class GatedSetpointEnv(gymnasium.Wrapper):
    """One act/repeat gate over the trigger interface; the runtime shield still applies.

    The registered set point is read back from the devices after every step, reset
    with the household.
    """

    def __init__(self, env: HouseholdEnv):
        super().__init__(env)
        if env.unwrapped.control_mode != 'trigger':
            raise ValueError('the gated set-point interface wraps the trigger interface')
        self.action_space = gymnasium.spaces.Box(-1, 1, (1 + SETPOINT_DIM,), np.float32)
        size = env.observation_space.shape[0] + SETPOINT_DIM
        self.observation_space = gymnasium.spaces.Box(-1e5, 1e5, (size,), np.float32)
        self.previous_setpoint = np.zeros(SETPOINT_DIM, np.float32)

    def observation_normalization(self) -> tuple[np.ndarray, np.ndarray]:
        offsets, scales = self.env.unwrapped.observation_normalization()
        return (np.concatenate((offsets, np.zeros(SETPOINT_DIM, np.float32))),
                np.concatenate((scales, np.ones(SETPOINT_DIM, np.float32))))

    def _registered_setpoint(self) -> np.ndarray:
        hem = self.unwrapped.hem_env

        def mode_scores(index, count):
            scores = -np.ones(count, np.float32)
            scores[index] = 1
            return scores

        return np.concatenate((
            mode_scores(int(hem.AC.state) + 1, 3),
            [2 * float(hem.AC.command_power) / hem.AC.nominal_power - 1],
            mode_scores(int(hem.WM.state), 2),
            mode_scores(int(hem.EWH.command_state), 2),
            [2 * float(hem.EWH.command_power) / hem.EWH.nominal_power - 1],
        )).astype(np.float32)

    def observation(self, observation):
        self.previous_setpoint = self._registered_setpoint()
        return np.concatenate((observation, self.previous_setpoint)).astype(np.float32)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return self.observation(observation), info

    def step(self, action):
        action = np.asarray(action, np.float32)
        if action.shape != (1 + SETPOINT_DIM,) or not np.isfinite(action).all():
            raise ValueError(f'the action must be a finite gate plus {SETPOINT_DIM} set-point entries')
        update = bool(action[0] > 0)
        setpoint = action[1:] if update else self.previous_setpoint
        gate = np.array([-1, 1] if update else [1, -1], np.float32)
        parts, start = [], 0
        for size in SETPOINT_SIZES:
            parts += [gate, setpoint[start:start + size]]
            start += size
        observation, reward, terminated, truncated, info = self.env.step(np.concatenate(parts))
        info['setpoint_update'] = int(update)
        return self.observation(observation), reward, terminated, truncated, info
