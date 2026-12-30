"""Gymnasium interface of the household environment.

One flat action vector controls all three devices. Three command interfaces are
supported (``control_mode``):

* ``masked_hybrid``: one discrete branch per device (HOLD or a dispatch mode) plus a
  power slot per powered branch; the observation ends with the deadband metadata
  and the branch masks of the current state. The structure follows the contract
  in :mod:`hybrid_space` and is exposed as ``hybrid_layout`` (:data:`hem.layout.LAYOUT`).
* ``trigger``: per device, two send/hold scores, mode scores and a power value.
* ``every_step``: per device, mode scores and a power value; every step dispatches.

Proposed commands pass the runtime shield (:class:`hem.shield.SafetyShield`) before
they reach the physical model. The step reward is the sum of the components of
:class:`hem.reward.HouseholdReward`; ``reward_history`` keeps them per step.
"""

from __future__ import annotations

import copy

import gymnasium
import numpy as np

from hem_world.core import HEMEnv
from hem.layout import BRANCH_MODES, LAYOUT, mode_of
from hem.reward import HouseholdReward
from hem.shield import HEMActionConstraints, SafetyShield
from hybrid_space import CurrentCommand

CONTROL_MODES = ('every_step', 'trigger', 'masked_hybrid')
DEVICE_NAMES = list(LAYOUT.names)

# Operating modes per device for the continuous-score interfaces, in score order.
SCORE_MODES = {'AC': (-1, 0, 1), 'WM': (0, 1), 'EWH': (0, 1)}
HAS_POWER = {'AC': True, 'WM': False, 'EWH': True}
# Fixed engineering offset and scale of the observation variables, so that no statistic
# is fitted on the data. The first matching rule wins; other entries (flags, modes,
# occupancy, phases, deadband intervals and masks) are left unchanged.
OBSERVATION_NORMALIZATION = (
    (lambda name: 'temperature_error' in name, 0.0, 1.0),
    (lambda name: name.startswith('EWH') and 'temperature' in name, 55.0, 10.0),
    (lambda name: 'temperature' in name, 24.0, 10.0),
    (lambda name: 'solar_radiation' in name, 0.0, 1000.0),
    (lambda name: name == 'episode_remaining_steps', 0.0, 2016.0),
    (lambda name: 'deadline_slack' in name, 0.0, 1440.0),
    (lambda name: 'minutes' in name or name == 'minute_of_hour', 0.0, 60.0),
    (lambda name: name == 'hour_of_day', 0.0, 24.0),
    (lambda name: name == 'day_of_week', 0.0, 7.0),
    (lambda name: 'price' in name, 0.0, 50.0),                        # cents/kWh
    (lambda name: name == 'home_electrical_cost', 0.0, 10.0),         # cents per step
    (lambda name: name in ('EWH_draw_l', 'EWH_energy'), 0.0, 10.0),
    (lambda name: 'power' in name or 'base_load' in name, 0.0, 5.0),  # kW
)
ACTION_INTERFACE_KEYS = frozenset({
    'policy_feasibility_mask', 'policy_alias_mask', 'policy_deadband_fraction', 'policy_retention',
    'runtime_shield', 'runtime_alias_filter', 'runtime_deadband_fraction'})


def score_action_dim(device: str, control_mode: str) -> int:
    """Action entries of ``device`` in the trigger or every-step interface."""
    size = len(SCORE_MODES[device]) + int(HAS_POWER[device])
    return size + 2 if control_mode == 'trigger' else size


class ActionDecoder:
    """Translate flat policy actions into device commands."""

    def __init__(self, hem_env: HEMEnv):
        self.hem_env = hem_env

    def unit_to_power(self, device: str, mode: int, value: float) -> float:
        """Map a coordinate in [-1, 1] to the power range of ``mode`` (0 when idle)."""
        if mode == 0:
            return 0.0
        rated_power = float(getattr(self.hem_env, device).nominal_power)
        if device == 'WM':
            return rated_power
        return (float(np.clip(value, -1.0, 1.0)) + 1.0) / 2.0 * rated_power

    def decode_scores(self, device: str, action: np.ndarray, control_mode: str) -> dict:
        """Decode the trigger or every-step action of one device."""
        offset = 2 if control_mode == 'trigger' else 0
        control = int(np.argmax(action[:2])) if control_mode == 'trigger' else 1
        modes = SCORE_MODES[device]
        mode = modes[int(np.argmax(action[offset:offset + len(modes)]))]
        power_value = action[offset + len(modes)] if HAS_POWER[device] else 0.0
        return {'control': control, 'state_expectation': int(mode),
                'power_expectation': self.unit_to_power(device, mode, power_value)}

    def decode_masked_hybrid(self, action: np.ndarray) -> dict[str, dict]:
        """Decode a hybrid action: branch 0 is HOLD; unused power slots are ignored."""
        action = np.asarray(action)
        if action.shape != (LAYOUT.action_dim,):
            raise ValueError(f'hybrid action must have shape ({LAYOUT.action_dim},), got {action.shape}')
        commands = {}
        for index, device in enumerate(LAYOUT.factors):
            branch = LAYOUT.decode_branch(action[index], len(device.branches))
            if branch == 0:
                commands[device.name] = {'control': 0, 'state_expectation': 0, 'power_expectation': 0.0}
                continue
            mode = mode_of(device.name, branch)
            if device.name == 'WM':
                power = self.unit_to_power('WM', mode, 0.0)
            elif branch in device.powered:
                slot = LAYOUT.n_factors + LAYOUT.slot_of[index]
                power = self.unit_to_power(device.name, mode, action[slot])
            else:
                power = 0.0
            commands[device.name] = {'control': 1, 'state_expectation': mode, 'power_expectation': power}
        return commands


class HouseholdEnv(gymnasium.Env):
    """Single-agent Gymnasium environment over :class:`hem_world.core.HEMEnv`."""

    metadata = {'name': 'HouseholdEnv'}

    def __init__(self, *, config: dict, data_start_end: tuple[int, int], episode_time_steps: int,
                 mode: str, random_seed: int, control_mode: str, action_interface: dict,
                 reward_params: dict, data_split: dict, initial_state: dict | None = None,
                 random_episode_split: bool = True, rolling_episode_split: bool = True):
        super().__init__()
        if control_mode not in CONTROL_MODES:
            raise ValueError(f'control_mode must be one of {CONTROL_MODES}, got {control_mode!r}')
        if set(action_interface) != ACTION_INTERFACE_KEYS:
            raise ValueError(f'action_interface must contain exactly {sorted(ACTION_INTERFACE_KEYS)}')
        self.control_mode = control_mode
        self.action_interface = action_interface
        self.policy_feasibility_mask = bool(action_interface['policy_feasibility_mask'])
        self.policy_alias_mask = bool(action_interface['policy_alias_mask'])
        self.policy_retention = bool(action_interface['policy_retention'])
        width = action_interface['policy_deadband_fraction']     # None: the policy knows no deadband
        self.policy_deadband_fraction = None if width is None else float(width)
        self.runtime_alias_filter = bool(action_interface['runtime_alias_filter'])
        self.runtime_deadband_fraction = float(action_interface['runtime_deadband_fraction'])
        self.shield_enabled = bool(action_interface['runtime_shield'])
        if control_mode != 'masked_hybrid' and (
                self.policy_feasibility_mask or self.policy_alias_mask or self.policy_deadband_fraction is not None):
            raise ValueError('only the masked hybrid interface can use policy masks')
        if control_mode == 'masked_hybrid' and not (self.policy_feasibility_mask or self.shield_enabled):
            raise ValueError('an unmasked hybrid policy needs the runtime shield')
        if not self.policy_retention and (
                not self.policy_feasibility_mask or self.policy_alias_mask or self.policy_deadband_fraction is not None):
            raise ValueError('without retention the masks have to offer the repeats, and the policy has no deadband')

        self.hem_env = HEMEnv(
            config=config, data_start_end=data_start_end, mode=mode, data_split=data_split,
            episode_time_steps=episode_time_steps, random_episode_split=random_episode_split,
            rolling_episode_split=rolling_episode_split, random_seed=random_seed,
            initial_state=initial_state)
        self.action_constraints = HEMActionConstraints(self.hem_env)
        self.shield = SafetyShield(
            self.action_constraints, enabled=self.shield_enabled,
            initial_action=self.hem_env.init_action,
            canonicalize_aliases=self.runtime_alias_filter,
            deadband_fraction=self.runtime_deadband_fraction)
        self.decoder = ActionDecoder(self.hem_env)
        self.reward_function = HouseholdReward(config, reward_params)

        obs_dim = len(self.hem_env.AMI.observation_variables)
        # Structure of the masked hybrid action space for the controllers (None otherwise).
        self.hybrid_layout = LAYOUT if control_mode == 'masked_hybrid' else None
        if control_mode == 'masked_hybrid':
            # The deadband bounds are always part of the input (zeros without a deadband), so it has the
            # same dimension for every deadband.
            obs_dim += LAYOUT.observation_tail_dim
            action_dim = LAYOUT.action_dim
        else:
            action_dim = sum(score_action_dim(name, control_mode) for name in DEVICE_NAMES)
        self.observation_space = gymnasium.spaces.Box(-1e5, 1e5, (obs_dim,), np.float32)
        self.action_space = gymnasium.spaces.Box(-1, 1, (action_dim,), np.float32)
        self.state = self.hem_env.AMI.running_buffer
        self.reward_history: dict[str, list[float]] = {}

    @property
    def current_commands(self) -> tuple[CurrentCommand, ...]:
        """Where the masked hybrid observation shows the current commands of the devices with a power."""
        if not (self.policy_feasibility_mask and self.policy_alias_mask):
            raise RuntimeError('the current mode of the water heater is read from its branch masks')
        names = list(self.hem_env.AMI.observation_variables)
        # The commanded mode of the water heater is no variable of its own, but IDLE is a feasible branch exactly
        # while it is heating.
        heating = len(names) + LAYOUT.deadband_dim + LAYOUT.mask_slices['EWH'].start + 1
        return tuple(
            CurrentCommand(LAYOUT.index[device], column, BRANCH_MODES[device],
                           names.index(f'{device}_command_power'), float(self.action_constraints.rated_power(device)))
            for device, column in (('AC', names.index('AC_state')), ('EWH', heating)))

    def observation_normalization(self) -> tuple[np.ndarray, np.ndarray]:
        """Fixed offsets and divisors that bring every observation entry to order one."""
        offsets = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        scales = np.ones_like(offsets)
        for index, name in enumerate(self.hem_env.AMI.observation_variables):
            for rule, offset, scale in OBSERVATION_NORMALIZATION:
                if rule(name):
                    offsets[index], scales[index] = offset, scale
                    break
        return offsets, scales

    def reseed(self, seed: int) -> None:
        """Reset every random stream owned by the environment."""
        self.hem_env.reseed(int(seed))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.reseed(seed)
            self.action_space.seed(seed)
        self.hem_env.reset()
        self.shield.reset(self.hem_env.init_action)
        self.state = self.hem_env.AMI.running_buffer
        self.reward_history = {}
        return self._observe(), {}

    def step(self, action: np.ndarray):
        return self.step_commands(self._decode(action))

    def step_commands(self, proposed: dict[str, dict]):
        """Step with device commands (``control``, ``state_expectation``,
        ``power_expectation`` per device) instead of a policy action, for controllers
        that do not use the action space. The commands pass through the same command
        interface and reward as decoded actions."""
        executed = self.shield.apply(proposed)
        self.hem_env.step(executed)
        self.state = self.hem_env.AMI.running_buffer
        components = self.reward_function.components(self.state)
        for name, value in components.items():
            self.reward_history.setdefault(name, []).append(value)
        total = sum(components.values())
        # A finite settled episode: the last step carries the terminal settlement and
        # no value follows the terminal observation.
        terminated = self.hem_env.time_step >= self.hem_env.episode_tracker.episode_end_time_step
        return self._observe(), total, bool(terminated), False, self._shield_info()

    def _shield_info(self) -> dict:
        return {'shield': {
            'intervention': copy.deepcopy(self.shield.last_intervention),
            'proposed_device_action': copy.deepcopy(self.shield.last_proposed_action),
            'executed_device_action': copy.deepcopy(self.shield.last_executed_action)}}

    def branch_masks(self) -> np.ndarray:
        """Feasible branches of the current state, in the order of :data:`hem.layout.LAYOUT`."""
        if self.control_mode != 'masked_hybrid':
            raise RuntimeError('branch masks exist only for the masked hybrid interface')
        if not self.policy_feasibility_mask:
            return np.ones(LAYOUT.mask_dim, dtype=np.float32)
        masks = self.action_constraints.hybrid_branch_masks(
            include_semantic_aliases=self.policy_alias_mask, retention=self.policy_retention)
        mask = np.concatenate([masks[name] for name in DEVICE_NAMES])
        assert all(mask[s].sum() >= 1 for s in LAYOUT.mask_slices.values())
        return mask

    def _observe(self) -> np.ndarray:
        obs = self.hem_env.AMI.observe()
        if self.control_mode == 'masked_hybrid':
            # The masks stay the last MASK_DIM entries; hybrid actors read them there.
            metadata = self.action_constraints.continuous_deadband_metadata(self.policy_deadband_fraction)
            obs = np.concatenate([obs, metadata, self.branch_masks()])
        return obs

    def _decode(self, action: np.ndarray) -> dict[str, dict]:
        action = np.asarray(action)
        if action.shape != self.action_space.shape:
            raise ValueError(f'action must have shape {self.action_space.shape}, got {action.shape}')
        if self.control_mode == 'masked_hybrid':
            return self.decoder.decode_masked_hybrid(action)
        commands, start = {}, 0
        for name in DEVICE_NAMES:
            size = score_action_dim(name, self.control_mode)
            commands[name] = self.decoder.decode_scores(name, action[start:start + size], self.control_mode)
            start += size
        return commands
