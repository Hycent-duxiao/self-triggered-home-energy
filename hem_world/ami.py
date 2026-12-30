"""Metering and state record of the household (advanced metering infrastructure).

The AMI keeps one history per recorded variable in ``running_buffer``. Entry 0 is the
state at reset; entry k is the state at the end of step k. Interval quantities stored
at entry k (energy, cost, draws, settlement) belong to the interval [k-1, k) and use
the exogenous inputs at its left end, which are the values the policy observed when it
chose the command. The observation is the last entry of each variable in
``observation_variables``.

Device variables are named ``<device key>_<variable>``; what a device records and which
of it is observed is declared by its class (:mod:`hem_world.devices.base`).
"""

from __future__ import annotations

import numpy as np

from hem_world.building import Building
from hem_world.data import Data
from hem_world.devices import DEVICE_TYPES, Device
from hem_world.human_behavior import HumanBehavior
from hem_world.laundry import LaundryTracker

FORECAST_VARIABLES = ('base_load', 'solar_radiation', 'outdoor_temperature',
                      'electrical_price', 'occupancy', 'target_temperature')
# Left-end conditions that every device may use, by recorded name.
SHARED_INPUTS = ('indoor_temperature', 'outdoor_temperature', 'solar_radiation',
                 'electrical_price', 'base_load', 'occupancy')
# Recorded name -> Data attribute.
CALENDAR = {'month_of_year': 'month', 'day_of_month': 'day', 'hour_of_day': 'hour',
            'minute_of_hour': 'minute', 'day_of_week': 'day_type'}
EXOGENOUS = {**CALENDAR, **{name: name for name in (
    'annual_phase_sin', 'annual_phase_cos', 'solar_radiation', 'outdoor_temperature',
    'electrical_price', 'base_load', 'window_irradiance', 'ground_temperature')}}
COMMAND_FIELDS = ('control', 'state_expectation', 'power_expectation')


def default_observation(units: dict[str, Device], max_pending_jobs: int) -> list[str]:
    """Names of the observation variables; the trained policies rely on their order."""
    names = []
    for key in DEVICE_TYPES:
        if key in units:
            names += [f'{key}_{name}' for name in units[key].OBSERVED]
        if key == 'EWH':
            names.append('episode_remaining_steps')
    names += [
        'home_electrical_power', 'home_electrical_consumption', 'home_electrical_cost',
        'target_temperature', 'indoor_temperature', 'building_mass_temperature',
        # Indoor minus target temperature, now and against the next target.
        'temperature_error', 'temperature_error_pre',
        'hour_of_day', 'minute_of_hour', 'day_phase_sin', 'day_phase_cos', 'day_of_week',
        'annual_phase_sin', 'annual_phase_cos',
        'solar_radiation', 'outdoor_temperature', 'electrical_price', 'base_load', 'occupancy']
    if 'WM' in units:
        # Laundry queue: the count gives the valid length of the slack vector.
        names += ['laundry_pending_count',
                  *(f'laundry_deadline_slack_{i}' for i in range(max_pending_jobs))]
    # One-step perfect forecasts of the exogenous inputs.
    return names + [f'{name}_pre' for name in FORECAST_VARIABLES]


class AMI:
    """Record device and household states, meter the grid exchange, build observations.

    ``units`` holds the installed devices by key. ``settlement_prices`` gives the price
    (cents/kWh) of an energy deficit at the episode end for every device that stores
    energy.
    """

    def __init__(self, *, minutes_per_time_step: int, data: Data, units: dict[str, Device],
                 human_behavior: HumanBehavior, building: Building, max_pending_jobs: int,
                 settlement_prices: dict[str, float]):
        self.hours_per_step = minutes_per_time_step / 60.0
        self.data = data
        self.units = units
        self.human_behavior = human_behavior
        self.building = building
        self.settlement_prices = settlement_prices
        self.episode_end_time_step: int | None = None
        self.laundry_tracker = LaundryTracker(minutes_per_time_step, int(max_pending_jobs))
        self.observation_variables = default_observation(units, self.laundry_tracker.max_pending_jobs)
        self._controllable = [key for key, unit in units.items() if unit.MODES]
        # Arrays, because reading single elements of a pandas series is slow.
        self._exogenous = {name: getattr(data, source).to_numpy() for name, source in EXOGENOUS.items()}
        self._exogenous.update({f'{key}_{name}': getattr(data, source).to_numpy()
                                for key, unit in units.items() for name, source in unit.SERIES.items()})
        self._forecast = {name: getattr(data, name).to_numpy() for name in FORECAST_VARIABLES}
        self._segment_ends = {end for _, end in data.segments or ()} | {data.length - 1}
        self.running_buffer: dict[str, list] = {}

    @property
    def ewh_settlement_price(self) -> float:
        return self.settlement_prices['EWH']

    def reset(self) -> None:
        self.running_buffer = {}
        self.laundry_tracker.reset()

    def _record(self, values: dict, prefix: str = '') -> None:
        buffer = self.running_buffer
        for name, value in values.items():
            key = f'{prefix}{name}_history'
            if key in buffer:
                buffer[key].append(value)
            else:
                buffer[key] = [value]

    def latest(self, name: str):
        """Last recorded value of a variable."""
        return self.running_buffer[f'{name}_history'][-1]

    def device_inputs(self, key: str) -> dict:
        """Left-end conditions of the coming interval for device ``key``."""
        inputs = {name: self.latest(name) for name in SHARED_INPUTS}
        inputs.update({name: self.latest(f'{key}_{name}') for name in self.units[key].SERIES})
        return inputs

    def register_wm_service_start(self, time_step: int) -> bool:
        """Register a cycle that started at the left end of the current interval."""
        return self.laundry_tracker.register_service_start(time_step)

    def _grid_exchange(self, time_step: int) -> dict:
        """Net household power over the interval, its imported energy and cost.

        Exported energy earns nothing (no export compensation is modelled). The record
        written at reset has no interval before it; it uses the inputs at ``time_step``.
        """
        if 'base_load_history' in self.running_buffer:
            base_load, price = self.latest('base_load'), self.latest('electrical_price')
        else:
            base_load = self._exogenous['base_load'][time_step]
            price = self._exogenous['electrical_price'][time_step]
        powers = {key: unit.household_power for key, unit in self.units.items()}
        power = sum(powers.values(), 0.0) + base_load
        consumption = max(power * self.hours_per_step, 0.0)
        return {'home_electrical_power': power,
                'home_electrical_consumption': consumption,
                'home_electrical_cost': consumption * price,
                # Net power without water heating, for the PV-surplus KPI.
                'home_no_ewh_electrical_power': power - powers.get('EWH', 0.0),
                'interval_electrical_price': price}

    def _settle(self, remaining_steps: int) -> None:
        """Terminal settlement: an energy deficit of a storage is bought back at the end.

        A deficit against the heat stored in the tank at reset is charged at the settlement
        price, as the grid energy needed to restore it; a surplus earns nothing.
        """
        for key, price in self.settlement_prices.items():
            energy = 0.0
            if remaining_steps == 0:
                history = self.running_buffer[f'{key}_energy_history']
                energy = self.units[key].grid_energy_to_restore(max(0.0, history[0] - history[-1]))
            self._record({'settlement_energy': energy, 'settlement_cost': energy * price}, f'{key}_')

    def collect_running_data(self, action: dict, time_step: int) -> None:
        """Append the state at the end of ``time_step`` and the interval that led to it."""
        behavior, indoor = self.human_behavior, self.building.indoor_temperature
        for key in self._controllable:
            self._record({field: action[key][field] for field in COMMAND_FIELDS}, f'{key}_')
        for key, unit in self.units.items():
            self._record(unit.record(), f'{key}_')
        remaining = max(0, self.episode_end_time_step - time_step)
        self._record({'episode_remaining_steps': remaining})
        self._settle(remaining)
        # The grid exchange reads the left-end inputs, so it precedes the inputs below.
        self._record(self._grid_exchange(time_step))
        self._record({
            'target_temperature': behavior.target_temperature,
            'laundry_demand': behavior.laundry_demand,
            'laundry_allowed_waiting_time': behavior.laundry_allowed_waiting_time,
            'occupancy': behavior.occupancy,
            'indoor_temperature': indoor,
            'building_mass_temperature': self.building.mass_temperature})
        self._record({name: series[time_step] for name, series in self._exogenous.items()})
        if 'WM' in self.units:
            self._collect_laundry_state(time_step)
        following = self._forecast_index(time_step)
        self._record({f'{name}_pre': series[following] for name, series in self._forecast.items()})
        phase = 2.0 * np.pi * (self.latest('hour_of_day') + self.latest('minute_of_hour') / 60.0) / 24.0
        self._record({'temperature_error': indoor - behavior.target_temperature,
                      'temperature_error_pre': indoor - self.latest('target_temperature_pre'),
                      'day_phase_sin': np.sin(phase), 'day_phase_cos': np.cos(phase)})

    def _collect_laundry_state(self, time_step: int) -> None:
        """Register a task arriving at this endpoint, then record the queue state."""
        demand = self.running_buffer['laundry_demand_history']
        # An arrival is a rising edge of the demand signal. An episode that starts
        # inside a demand pulse begins with that task pending; the allowance stored at
        # that row is already the remaining wait, so the deadline is unchanged.
        arrived = int(demand[-1]) == 1 and (len(demand) == 1 or int(demand[-2]) == 0)
        self.laundry_tracker.register_arrival(
            arrived, self.latest('laundry_allowed_waiting_time'), time_step)
        queue = self.laundry_tracker.snapshot(time_step)
        self._record({'delayed_duration': queue['delayed_duration'],
                      'laundry_pending_count': queue['pending_count'],
                      **{f'laundry_deadline_slack_{i}': slack
                         for i, slack in enumerate(queue['deadline_slacks'])}})

    def _forecast_index(self, time_step: int) -> int:
        """Next endpoint; held at the end of a data segment so no forecast crosses a gap."""
        return time_step if time_step in self._segment_ends else time_step + 1

    def observe(self) -> np.ndarray:
        return np.array([self.latest(name) for name in self.observation_variables], dtype=np.float32)
