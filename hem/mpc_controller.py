"""Model predictive controller of the AC and the water heater.

Every step it plans the next ``horizon_hours`` with the exact device and building models,
applies the first step of the plan and plans again. The plan minimizes the household
objective of :mod:`hem.reward`: import cost, comfort, missing hot water, commands, and
the terminal settlement once the end of the episode is inside the horizon. The washing
machine starts as soon as a job is pending.

The plan is a linear programme. The comfort penalty and the cost per command are concave
in the temperature error and in the size of a power change, so both are linearized around
the previous plan (one programme per step, several for the first plan of an episode).
A plan that has given up comfort sees a low price of further discomfort and would stay
that way, so it is compared with a second plan made at the full comfort price; the better
one under the true objective is used.
The COP and the cooling capacity are evaluated at the indoor temperatures of the previous plan.

Inputs of the future come from a forecast object:

* :class:`ProfileForecast`: mean day of a historical block;
* :class:`PerfectForecast`: the actual inputs, an idealized reference.

Both know the tariff and the calendar. Water shortage depends on how much is drawn at
once, not on the mean flow, so a forecast also splits the expected litres by the volume
drawn since the start of the same draw.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sparse
from scipy.optimize import linprog

from hem_world.core import HEMEnv
from hem_world.data import Data
from hem.rule_controller import ReferenceController, command

INPUTS = ('outdoor_temperature', 'solar_radiation', 'base_load', 'occupancy', 'target_temperature')
VARIABLES = ('cool', 'heat', 'indoor', 'mass', 'excess', 'ewh', 'tank', 'import',
             'cool_change', 'heat_change', 'ewh_change')
DRAW_CLASSES_L = (0.0, 5.0, 15.0, 30.0, np.inf)     # volume since the start of a draw
CHANGE_OFFSET_KW = 0.1     # smoothing of the linearized command cost
MIN_POWER_KW = 0.02        # planned powers below this are sent as "off"
OVERLAP_KW = 1e-6          # simultaneous heating and cooling above this is planned again
FIRST_PLAN_ITERATIONS = 6
RETRY_EXCESS_K = 0.2       # planned discomfort beyond the band that triggers the second plan
TIE_BREAK = 1e-5           # keeps equivalent plans from wasting energy


def drawn_since_start(draw: np.ndarray) -> np.ndarray:
    """Volume of the current uninterrupted draw up to the end of each interval."""
    total = np.cumsum(draw)
    return total - np.maximum.accumulate(np.where(draw > 0, 0.0, total))


class PerfectForecast:
    """The actual future inputs."""

    def __init__(self, env: HEMEnv):
        self.series = {name: np.asarray(getattr(env.data, name), dtype=float)
                       for name in (*INPUTS, 'hot_water_draw')}

    def __call__(self, step: int, length: int) -> dict[str, np.ndarray]:
        result = {name: values[step:step + length + 1] for name, values in self.series.items()}
        # The planned tank temperature already contains the earlier intervals of a draw.
        result['draw_classes'] = [(result['hot_water_draw'], result['hot_water_draw'])]
        return result


class ProfileForecast:
    """Mean day of ``history`` by time of day and weekday/weekend.

    The current values and the next ones are known, as they are to the learned
    controllers. The outdoor temperature keeps its current deviation from the profile,
    fading over ``FADE_HOURS``; the comfort target stays at its latest value. Occupancy is
    the mean over the historical days of the same type on which the home was occupied (or
    empty) at this time of day, as it is now. Hot water is the historical volume per
    occupied interval (smoothed over ``SMOOTHING_HOURS``) times this occupancy; only the
    draw of the current interval is known.
    """

    FADE_HOURS = 24.0
    SMOOTHING_HOURS = 1.0

    def __init__(self, env: HEMEnv, history: Data):
        self.env = env
        self.actual = PerfectForecast(env)
        self.minutes = env.MINUTES_PER_TIME_STEP
        slots, past = self._slots(env.data), self._slots(history)
        count = 2 * 1440 // self.minutes
        occurrences = np.bincount(past, minlength=count)
        self.profile = {}
        for name in INPUTS:
            total = np.bincount(past, weights=np.asarray(getattr(history, name), float), minlength=count)
            self.profile[name] = (total / occurrences)[slots]
        self.slots, self.past_slots = slots, past
        self.past_occupancy = np.asarray(history.occupancy, dtype=float)
        self.draw_classes = self._draw_classes(np.asarray(history.hot_water_draw, dtype=float), count)

    def _slots(self, data: Data) -> np.ndarray:
        of_day = (np.asarray(data.hour) * 60 + np.asarray(data.minute)) // self.minutes
        return of_day + (np.asarray(data.day_type) >= 6) * (1440 // self.minutes)

    def _draw_classes(self, draw: np.ndarray, count: int) -> list[tuple[float, np.ndarray]]:
        """Per class of :data:`DRAW_CLASSES_L`: mean volume since the start of the draw, and
        litres per occupied interval at every step of the simulated data."""
        width = round(self.SMOOTHING_HOURS * 60 / self.minutes) + 1

        def smooth(values: np.ndarray) -> np.ndarray:
            days = values.reshape(2, -1)       # working day, weekend
            padded = np.concatenate((days[:, -(width // 2):], days, days[:, :width // 2]), axis=1)
            return np.stack([np.convolve(day, np.ones(width), 'valid') for day in padded]).ravel()

        occupied = np.maximum(smooth(np.bincount(self.past_slots, weights=self.past_occupancy, minlength=count)), 1.0)
        position, classes = drawn_since_start(draw), []
        for low, high in zip(DRAW_CLASSES_L, DRAW_CLASSES_L[1:]):
            litres = np.where((position > low) & (position <= high), draw, 0.0)
            if litres.any():
                rate = smooth(np.bincount(self.past_slots, weights=litres, minlength=count)) / occupied
                classes.append((float(np.average(position, weights=litres)), rate[self.slots]))
        return classes

    def __call__(self, step: int, length: int) -> dict[str, np.ndarray]:
        known = self.actual(step, min(1, length))
        result = {name: self.profile[name][step:step + length + 1].copy() for name in INPUTS}
        fade = np.exp(-np.arange(length + 1) * self.minutes / 60 / self.FADE_HOURS)
        outdoor = result['outdoor_temperature']
        outdoor += (known['outdoor_temperature'][0] - outdoor[0]) * fade
        result['target_temperature'][:] = known['target_temperature'][-1]
        result['occupancy'] = self._occupancy(step, length, known['occupancy'][0], result['occupancy'])
        for name in INPUTS:
            result[name][:len(known[name])] = known[name]
        window = slice(step, step + length + 1)
        result['draw_classes'] = [(np.full(length + 1, position), rate[window] * result['occupancy'])
                                  for position, rate in self.draw_classes]
        result['hot_water_draw'] = sum(litres for _, litres in result['draw_classes'])
        result['hot_water_draw'][0] = known['hot_water_draw'][0]
        return result

    def _occupancy(self, step: int, length: int, current: float, default: np.ndarray) -> np.ndarray:
        similar = np.flatnonzero((self.past_slots == self.slots[step]) & (self.past_occupancy == current))
        similar = similar[similar + length < len(self.past_occupancy)]
        if not len(similar):
            return default
        return self.past_occupancy[similar[:, None] + np.arange(length + 1)].mean(axis=0)


class MPCController(ReferenceController):
    """Receding-horizon controller (see module docstring); ``reward`` holds the reward weights."""

    def __init__(self, env: HEMEnv, reward: dict[str, float], forecast, *, horizon_hours: float,
                 hold_power_kw: float):
        super().__init__(env, hold_power_kw)
        self.reward = reward
        self.forecast = forecast
        self.hours = env.MINUTES_PER_TIME_STEP / 60.0
        self.horizon = round(horizon_hours / self.hours)
        self.failed_plans = 0
        self.plan: dict[str, np.ndarray] = {}

    # -- control -------------------------------------------------------------------

    def act(self) -> dict:
        env = self.env
        laundry = self.start_pending_laundry()
        length = min(self.horizon, env.episode_tracker.episode_end_time_step - env.time_step)
        inputs = self.forecast(env.time_step, length)
        first = env.time_step == env.episode_tracker.episode_start_time_step
        reference = self._initial_reference(inputs) if first else self._shifted(length)
        starts = bool(laundry['control'])
        for _ in range(FIRST_PLAN_ITERATIONS if first else 1):
            references = [reference]
            target = inputs['target_temperature'][1:]
            error = np.abs(reference['indoor'] - target) * (inputs['occupancy'][1:] > 0)
            if error.max() > self.reward['COMFORT_TARGET_BAND_C'] + RETRY_EXCESS_K:
                references.append({**reference, 'indoor': target})
            plans = [plan for plan in (self._solve(length, inputs, r, starts) for r in references) if plan]
            if not plans:     # keep following the previous plan
                self.failed_plans += 1
                break
            reference = min(plans, key=lambda plan: plan['cost'])
        self.plan = {key: values for key, values in reference.items() if key != 'cost'}
        commands = {'WM': laundry}
        for device, key in (('AC', 'ac'), ('EWH', 'ewh')):
            power = float(reference[key][0])
            if device == 'AC' and not self.measured('occupancy'):
                power = 0.0
            mode = 0 if abs(power) < MIN_POWER_KW else int(np.sign(power))
            if device == 'AC' and self._limited(mode, abs(power)):
                power = env.AC.nominal_power     # full power: one command while the capacity limit varies
            commands[device] = self.send(device, mode, abs(power) if mode else 0.0)
        return commands

    def _held(self, device: str) -> float:
        """Signed power that the held command gives now."""
        mode, power = self.registers.held_command(device)
        return mode * (min(power, self._ac_limit(mode)) if device == 'AC' else power)

    def _ac_limit(self, mode: int) -> float:
        return self.env.AC.power_limit(mode, self.measured('indoor_temperature'), self.measured('outdoor_temperature'))

    def _limited(self, mode: int, power: float) -> bool:
        """Whether ``power`` is all that the cooling capacity allows, below the rated power."""
        limit = self._ac_limit(mode)
        return bool(mode) and limit < self.env.AC.nominal_power and power > limit - MIN_POWER_KW

    @staticmethod
    def _initial_reference(inputs: dict) -> dict[str, np.ndarray]:
        """On target, without a command price."""
        target = inputs['target_temperature'][1:]
        return {'indoor': target, **{key: None for key in ('ac', 'ewh')}}

    def _shifted(self, length: int) -> dict[str, np.ndarray]:
        """The previous plan, one step later."""
        return {key: np.append(values[1:], values[-1])[:length] for key, values in self.plan.items()}

    # -- planning ------------------------------------------------------------------

    def _solve(self, n: int, inputs: dict, reference: dict, starts_laundry: bool) -> dict | None:
        env, weight = self.env, self.reward
        building, tank, pump = env.building, env.EWH, env.AC
        step = env.time_step
        shortfalls = [f'shortfall_{i}' for i in range(len(inputs['draw_classes']))]
        at = {name: i * n for i, name in enumerate((*VARIABLES, *shortfalls))}
        settles = step + n == env.episode_tracker.episode_end_time_step
        size = len(at) * n + 1          # plus the terminal heat deficit of the tank
        deficit = size - 1
        k, ones = np.arange(n), np.ones(n)

        outdoor, occupancy = inputs['outdoor_temperature'][:n], inputs['occupancy']
        price = np.asarray(env.data.electrical_price[step:step + n], dtype=float)
        washing = self.hours * 60 * k < (env.WM.cycle_duration_minutes if starts_laundry
                                         else env.WM.remaining_cycle_minutes)
        # The sun position and the ground temperature follow from the calendar.
        solar = inputs['solar_radiation'][:n]
        sky = {name: np.asarray(getattr(env.data, name))[step:step + n]
               for name in ('sun_elevation', 'sun_azimuth', 'extraterrestrial')}
        on_windows = building.window_irradiance(SimpleNamespace(solar_radiation=solar, **sky))
        ground = np.asarray(env.data.ground_temperature)[step:step + n]
        fixed_load = (inputs['base_load'][:n] + np.where(washing, env.WM.nominal_power, env.WM.standby_power)
                      + pump.standby_power - env.PV.output_power(
                          env.PV.array_irradiance({'solar_radiation': solar, **sky})))
        indoor_before = np.append(self.measured('indoor_temperature'), reference['indoor'][:-1])
        cooling, heating = (np.array([pump.coefficient_of_performance(mode, i, o)
                                      for i, o in zip(indoor_before, outdoor)]) * pump.delivered_share(mode)
                            for mode in (-1, 1))      # heat delivered to the rooms per unit of electricity

        rows = {'eq': [], 'ub': []}
        bounds = {'eq': [], 'ub': []}

        def add(kind: str, terms: list[tuple], right, lag: list[tuple] = ()):
            """One constraint per step: sum of coefficient * variable (``lag``: previous step)."""
            r = [k for _ in terms] + [k[1:] for _ in lag]
            c = [at[name] + k for name, _ in terms] + [at[name] + k[:-1] for name, _ in lag]
            v = [value * ones for _, value in terms] + [(value * ones)[1:] for _, value in lag]
            rows[kind].append(sparse.csr_matrix(
                (np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (n, size)))
            bounds[kind].append(right)

        # Building: exact zero-order-hold transition of the air and mass temperatures.
        gains = np.array([building.heat_inputs_w(s, building.internal_gain_kw(b, o), 0.0, w, g) for s, b, o, w, g in
                          zip(solar, inputs['base_load'][:n], occupancy[:n], on_windows, ground)])
        state = np.array([self.measured('indoor_temperature'), self.measured('building_mass_temperature')])
        for row, name in enumerate(('indoor', 'mass')):
            a, b = building.state_matrix[row], building.input_matrix[row]
            right = b[0] * outdoor + gains @ b[1:]
            right[0] += a @ state
            add('eq', [(name, 1.0), ('cool', 1000 * b[1] * cooling), ('heat', -1000 * b[1] * heating)],
                right, lag=[('indoor', -a[0]), ('mass', -a[1])])
        for sign in (1.0, -1.0):
            add('ub', [('indoor', sign), ('excess', -1.0)],
                weight['COMFORT_TARGET_BAND_C'] + sign * inputs['target_temperature'][1:])

        # Tank: the draw at the left end, then heating and standing loss.
        after_draw = np.exp(-inputs['hot_water_draw'][:n] / tank.volume_l)
        decay = np.exp(-tank.loss_kw_per_k * self.hours / tank.heat_capacity)
        slope = tank.thermal_transition(tank.temperature, 0.0)[1]
        right = tank.ambient_temperature * (1 - decay) + decay * tank.inlet_temperature * (1 - after_draw)
        right[0] += decay * after_draw[0] * tank.temperature
        add('eq', [('tank', 1.0), ('ewh', -slope)], right, lag=[('tank', -decay * after_draw)])
        # Water drawn after ``before`` litres of the same draw is warm enough if the tank
        # started it at the needed temperature or above.
        shortfall_cost = {}
        for name, (before, litres) in zip(shortfalls, inputs['draw_classes']):
            before, litres = np.append(before[1:n], 0.0), np.append(litres[1:n], 0.0)
            cooling_factor = np.exp(-before / tank.volume_l)
            needed = tank.inlet_temperature + (tank.service_temperature - tank.inlet_temperature) / cooling_factor
            add('ub', [('tank', -1.0), (name, -1.0)], np.where(litres > 0, -needed, 0.0))
            shortfall_cost[name] = (weight['HOT_WATER_WEIGHT'] * tank.WATER_KWH_PER_L_K
                                    * litres * cooling_factor)

        # Household import.
        add('ub', [(name, 1.0) for name in ('cool', 'heat', 'ewh')] + [('import', -1.0)], -fixed_load)

        # Size of every power change; the first one is measured from the held command. Changes of
        # heating and cooling count separately: running both would otherwise hide a change.
        for name, now in (('cool', max(-self._held('AC'), 0.0)), ('heat', max(self._held('AC'), 0.0)),
                          ('ewh', self._held('EWH'))):
            held = np.zeros(n)
            held[0] = now
            for sign in (1.0, -1.0):
                add('ub', [(name, sign), (f'{name}_change', -1.0)], sign * held, lag=[(name, -sign)])

        cost = np.full(size, 0.0)
        for name in ('cool', 'heat', 'ewh'):
            cost[at[name]:at[name] + n] = TIE_BREAK
        excess = np.maximum(0.0, np.abs(reference['indoor'] - inputs['target_temperature'][1:])
                            - weight['COMFORT_TARGET_BAND_C'])
        cost[at['excess']:at['excess'] + n] = weight['COMFORT_WEIGHT'] * occupancy[1:] * np.exp(-excess)
        cost[at['import']:at['import'] + n] = weight['GRID_WEIGHT'] * price * self.hours
        for name, values in shortfall_cost.items():
            cost[at[name]:at[name] + n] = values
        for change, device, key in (('cool_change', 'AC', 'ac'), ('heat_change', 'AC', 'ac'),
                                    ('ewh_change', 'EWH', 'ewh')):
            if reference[key] is not None:
                moves = np.abs(np.diff(np.append(self._held(device), reference[key])))
                cost[at[change]:at[change] + n] = weight['DISPATCH_WEIGHT'] / (moves + CHANGE_OFFSET_KW)

        low, high = np.zeros(size), np.full(size, np.inf)

        def limit(name: str, lower, upper):
            low[at[name]:at[name] + n], high[at[name]:at[name] + n] = lower, upper

        may_run = occupancy[:n] > 0      # as the shield requires
        for name, mode in (('cool', -1), ('heat', 1)):
            limit(name, 0.0, may_run * np.array([pump.power_limit(mode, i, o) for i, o in zip(indoor_before, outdoor)]))
        limit('indoor', -np.inf, np.inf)
        limit('mass', -np.inf, np.inf)
        limit('ewh', 0.0, tank.nominal_power)
        # Rounding may leave the tank slightly above its limit.
        limit('tank', -np.inf, max(tank.max_temperature, tank.temperature))

        # End of the horizon: the settlement at the end of the episode, otherwise stored
        # heat is worth the cheapest grid energy it replaces.
        last_tank, per_kelvin = at['tank'] + n - 1, tank.heat_capacity / tank.efficiency
        if settles:
            rows['ub'].append(sparse.csr_matrix(([-per_kelvin, -1.0], ([0, 0], [last_tank, deficit])), (1, size)))
            bounds['ub'].append([-per_kelvin * self.measured('EWH_initial_temperature')])
            cost[deficit] = weight['GRID_WEIGHT'] * env.AMI.ewh_settlement_price
        else:
            cost[last_tank] -= 0.9 * weight['GRID_WEIGHT'] * price.min() * per_kelvin

        # A plan may heat and cool at once where solar surplus makes it free; the unit cannot.
        # Such steps are planned again with only the mode of the net heat.
        while True:
            result = self._linprog(cost, rows, bounds, low, high)
            if result is None:
                return None
            cool, heat = (result.x[at[name]:at[name] + n] for name in ('cool', 'heat'))
            both = np.minimum(cool, heat) > OVERLAP_KW
            if not both.any():
                break
            warm = heat * heating > cool * cooling
            high[at['cool'] + k[both & warm]] = 0.0
            high[at['heat'] + k[both & ~warm]] = 0.0
        value = {name: result.x[start:start + n] for name, start in at.items()}
        # True objective: the linear terms, the exponential comfort penalty, counted commands.
        changes = [value['cool_change'] + value['heat_change'], value['ewh_change']]
        linear = cost.copy()
        for name in ('excess', 'cool_change', 'heat_change', 'ewh_change'):
            linear[at[name]:at[name] + n] = 0.0
        total = (linear @ result.x
                 + weight['COMFORT_WEIGHT'] * occupancy[1:] @ (1.0 - np.exp(-np.maximum(value['excess'], 0.0)))
                 + weight['DISPATCH_WEIGHT'] * sum(np.sum(c > MIN_POWER_KW) for c in changes))
        return {'cost': float(total), 'indoor': value['indoor'], 'ac': value['heat'] - value['cool'],
                'ewh': value['ewh']}

    @staticmethod
    def _linprog(cost, rows: dict, bounds: dict, low, high):
        # The solver rarely stalls numerically after its presolve; then solve without it.
        for presolve in (True, False):
            result = linprog(cost, sparse.vstack(rows['ub'], format='csr'), np.concatenate(bounds['ub']),
                             sparse.vstack(rows['eq'], format='csr'), np.concatenate(bounds['eq']),
                             np.column_stack((low, high)), method='highs',
                             options={'presolve': presolve})
            if result.status == 0:
                return result
        return None
