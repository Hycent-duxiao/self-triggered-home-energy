"""Physical household simulation: devices, building, occupants and the meter.

``HEMEnv`` executes device commands that have already passed the action interface;
it does not filter actions itself (see :mod:`hem.shield`).

Time convention. Entry ``t`` of every history in ``AMI.running_buffer`` is the
measurement at time ``t``. Step ``t`` advances the state over the interval
``[t-1, t)`` with the exogenous inputs held at their left-end values: heat-pump COP,
building heat balance, PV output, base load and price use the values the policy
observed when it chose the command. Occupant state and the recorded measurements are
those of time ``t``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from hem_world.ami import AMI, SHARED_INPUTS
from hem_world.building import Building
from hem_world.data import Data
from hem_world.devices import DEVICE_TYPES, Device
from hem_world.episodes import EpisodeTracker
from hem_world.human_behavior import HumanBehavior

# Command recorded at reset: every device switched off.
INITIAL_COMMAND = {'control': 1, 'state_expectation': 0, 'power_expectation': 0}
# Sections that are not devices; KPI_ATTRIBUTES belongs to the metrics (hem.kpi).
OTHER_SECTIONS = ('DATA_ATTRIBUTES', 'BUILDING_ATTRIBUTES', 'KPI_ATTRIBUTES')


def command_signal(key: str, unit: Device, packet: dict) -> dict | None:
    """Return the command a device receives, or ``None`` when the packet is a HOLD."""
    if packet['control'] == 0:
        return None
    mode, power = packet['state_expectation'], packet['power_expectation']
    if packet['control'] != 1 or mode not in unit.MODES or not math.isfinite(power) or (mode and power < 0):
        raise ValueError(f'{key}: invalid command {packet}; modes {unit.MODES}, power in kW, control 0 or 1')
    return {'state_expectation': mode, 'power_expectation': power}


class HEMEnv:
    """House with any subset of the devices in :data:`hem_world.devices.DEVICE_TYPES`.

    A device is installed exactly when the configuration has its ``<key>_ATTRIBUTES``
    section. ``units`` holds the installed devices by key, ``devices`` the keys of the
    controllable ones; each device is also an attribute (``world.AC``), ``None`` when it
    is not installed.

    Parameters
    ----------
    config : dict
        Household configuration (:func:`hem_world.load_household`).
    data_start_end : (int, int)
        Simulated window in minutes from 1 January (see :class:`hem_world.data.Data`).
    mode : str
        Data split: ``'train'``, ``'val'`` or ``'test'``.
    episode_time_steps : int
        Transitions per episode.
    random_episode_split, rolling_episode_split : bool
        Training draws random windows that may start at any step; evaluation tiles
        its block into consecutive windows and visits them in order.
    random_seed : int
        Seed of the window draws and of the initial states.
    initial_state : dict, optional
        Ranges from which the initial state of an episode is drawn uniformly:
        ``temp_offset_range`` (indoor minus target temperature, K), and optionally
        ``water_temperature_range`` (deg C). A state without a range starts at its configured
        nominal value, the house at the target temperature.
        With ``deterministic: True`` the draw depends only on the seed and the window, so
        every evaluation of a window starts from the same state.
    data_split : dict
        ``edge_validation_days`` and ``test_days``.
    """

    def __init__(self, *, config: dict, data_start_end: tuple[int, int], mode: str,
                 episode_time_steps: int, random_episode_split: bool,
                 rolling_episode_split: bool, random_seed: int,
                 data_split: dict, initial_state: dict | None = None):
        self.config = config
        self.MINUTES_PER_TIME_STEP = config['MINUTES_PER_TIME_STEP']
        self.data_start_end = data_start_end
        self.mode = mode
        self.random_episode_split = random_episode_split
        self.rolling_episode_split = rolling_episode_split
        self.random_seed = int(random_seed)
        self.init_rng = np.random.default_rng(self.random_seed)

        self.data = Data(data_start_end, self.MINUTES_PER_TIME_STEP, mode,
                         split_config=data_split, **config['DATA_ATTRIBUTES'])
        self.episode_time_steps: int | list[tuple[int, int]] = episode_time_steps
        if self.data.segments is not None:
            # Held-out blocks are tiled into whole episodes; no episode crosses a block gap.
            windows = []
            for start, end in self.data.segments:
                if (end - start) % episode_time_steps:
                    raise ValueError(f'a block of {end - start} steps is not a whole number of episodes')
                windows.extend((s, s + episode_time_steps) for s in range(start, end, episode_time_steps))
            self.episode_time_steps = windows

        minutes = self.MINUTES_PER_TIME_STEP
        unknown = {key for key in config if key.endswith('_ATTRIBUTES')} - {
            *OTHER_SECTIONS, *(f'{key}_ATTRIBUTES' for key in DEVICE_TYPES)}
        if unknown:
            raise ValueError(f'unknown sections {sorted(unknown)}')
        self.units: dict[str, Device] = {
            key: device_type.from_config(config[f'{key}_ATTRIBUTES'], minutes)
            for key, device_type in DEVICE_TYPES.items() if f'{key}_ATTRIBUTES' in config}
        for key in DEVICE_TYPES:
            setattr(self, key, self.units.get(key))
        self.devices = tuple(key for key, unit in self.units.items() if unit.MODES)
        self.initial_state = self._checked_initial_state(initial_state)
        self.building = Building(minutes_per_time_step=minutes, **config['BUILDING_ATTRIBUTES'])
        # What the house receives from the sun and the ground depends on the house.
        self.data.window_irradiance = pd.Series(self.building.window_irradiance(self.data))
        self.data.ground_temperature = pd.Series(self.building.ground_temperature(self.data.day_of_year))
        self.human_behavior = HumanBehavior(self.data)
        self.AMI = AMI(
            minutes_per_time_step=minutes, data=self.data, units=self.units,
            human_behavior=self.human_behavior, building=self.building,
            max_pending_jobs=config['WM_ATTRIBUTES']['max_pending_jobs'] if 'WM' in self.units else 1,
            settlement_prices={key: float(config[f'{key}_SETTLEMENT_PRICE_PER_KWH'])
                               for key, unit in self.units.items() if unit.STORES_ENERGY})
        self.init_action = {key: dict(INITIAL_COMMAND) for key in self.devices}
        # The last valid start index is length - 1: T transitions need T + 1 states.
        self.episode_tracker = EpisodeTracker(0, self.data.length - 1)
        self.time_step: int | None = None

    def _checked_initial_state(self, initial_state: dict | None) -> dict | None:
        if initial_state is None:
            return None
        ranges = {f'{device_type.INITIAL_STATE}_range': self.units.get(key)
                  for key, device_type in DEVICE_TYPES.items() if device_type.INITIAL_STATE}
        unknown = set(initial_state) - {'temp_offset_range', 'deterministic', *ranges}
        if unknown or 'temp_offset_range' not in initial_state:
            raise ValueError(f'initial_state needs temp_offset_range; unknown keys {sorted(unknown)}')
        for name, unit in {'temp_offset_range': None, **ranges}.items():
            if name in initial_state:
                low, high = initial_state[name]
                lowest, highest = unit.initial_bounds() if unit else (-math.inf, math.inf)
                if not lowest <= low <= high <= highest:
                    raise ValueError(f'invalid {name}: [{low}, {high}]')
        return dict(initial_state)

    def reseed(self, seed: int) -> None:
        """Reset all random streams owned by the environment."""
        self.random_seed = int(seed)
        self.init_rng = np.random.default_rng(self.random_seed)
        self.episode_tracker.reseed(self.random_seed)

    def step(self, action: dict) -> None:
        """Advance one interval with the executed commands of all devices."""
        if self.time_step is None:
            raise RuntimeError('reset the environment before stepping it')
        if self.time_step >= self.episode_tracker.episode_end_time_step:
            raise RuntimeError('the episode has ended; reset the environment')
        if set(action) != set(self.devices):
            raise ValueError(f'commands for {sorted(action)}, installed devices are {sorted(self.devices)}')
        signals = {key: command_signal(key, self.units[key], action[key]) for key in self.devices}
        # All inputs are read before anything moves: they belong to the left end.
        inputs = {key: self.AMI.device_inputs(key) for key in self.units}
        outdoor, solar = self.AMI.latest('outdoor_temperature'), self.AMI.latest('solar_radiation')
        internal_gain = self.building.internal_gain_kw(self.AMI.latest('base_load'),
                                                       self.AMI.latest('occupancy'))
        for key, unit in self.units.items():
            unit.step(signals.get(key), inputs[key])
        if self.WM and self.WM.started_this_step:
            # Service starts at the left end of the interval in which the cycle starts.
            self.AMI.register_wm_service_start(self.time_step)
        self.building.update(outdoor, solar, internal_gain,
                             sum((unit.room_heat for unit in self.units.values()), 0.0),
                             self.AMI.latest('window_irradiance'), self.AMI.latest('ground_temperature'))

        self.time_step += 1
        self.human_behavior.update(self.time_step)
        self.AMI.collect_running_data(action, self.time_step)

    def reset(self) -> None:
        """Start the next episode window and record its initial state."""
        tracker = self.episode_tracker
        tracker.next_episode(self.episode_time_steps, self.rolling_episode_split,
                             self.random_episode_split, random_seed=self.random_seed)
        self.time_step = tracker.episode_start_time_step
        self.human_behavior.reset(self.time_step)

        indoor, drawn = float(self.human_behavior.target_temperature), {}
        if self.initial_state is not None:
            rng = self.init_rng
            if self.initial_state.get('deterministic', False):
                rng = np.random.default_rng([self.random_seed, self.time_step])
            indoor += float(rng.uniform(*self.initial_state['temp_offset_range']))
            # Drawn for absent devices too, so that the device set does not change the other draws.
            for key, device_type in DEVICE_TYPES.items():
                bounds = self.initial_state.get(f'{device_type.INITIAL_STATE}_range')
                if bounds is not None:
                    drawn[key] = float(rng.uniform(*bounds))

        start = self.time_step
        inputs = {'indoor_temperature': indoor,
                  **{name: getattr(self.data, name)[start] for name in SHARED_INPUTS
                     if name != 'indoor_temperature'}}
        for key, unit in self.units.items():
            own = {name: getattr(self.data, source)[start] for name, source in unit.SERIES.items()}
            unit.start({**inputs, **own}, drawn.get(key))
        # The building mass starts at the air temperature.
        self.building.reset(indoor_temperature=indoor)

        self.AMI.episode_end_time_step = tracker.episode_end_time_step
        self.AMI.reset()
        self.AMI.collect_running_data(self.init_action, self.time_step)

    def get_metadata(self) -> dict:
        return {
            'minutes_per_time_step': self.MINUTES_PER_TIME_STEP,
            'data_start_end': self.data_start_end,
            'mode': self.mode,
            'random_seed': self.random_seed,
            **{f'{key}_attributes': unit.get_metadata() for key, unit in self.units.items()},
            'building_attributes': self.building.get_metadata(),
            'observation': self.AMI.observation_variables,
        }
