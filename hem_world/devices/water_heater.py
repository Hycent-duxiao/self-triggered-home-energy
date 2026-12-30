"""Storage water heater (EWH)."""

from __future__ import annotations

import math

from hem_world.devices.base import Device, check_finite


class WaterHeater(Device):
    """Fully mixed resistance water heater (EWH) with modulating power.

    Each interval applies, in order: the draw of the interval at its left end (perfect
    mixing with cold replacement), then exact constant-input heating and standing loss
    to the ambient. Draws are tank-side volumes, not mixed tap volumes; stratification
    is not modelled. Heating power is capped so the water never exceeds
    ``max_temperature``; the cap leaves the command register unchanged.

    A draw is under-served while the outlet water is colder than ``service_temperature``;
    ``unserved_energy`` is the heat that would bring that water to the service
    temperature, and ``required_energy`` the heat of the whole draw at that temperature.
    """

    WATER_KWH_PER_L_K = 4.186 / 3600.0
    MODES = (0, 1)
    MODULATING = True
    # The power register differs from the executed power when the temperature limit is
    # active; both are needed for a Markov state. The draw is that of the coming interval.
    # The initial temperature makes the terminal settlement a function of the state.
    OBSERVED = ('control', 'state', 'power', 'command_power', 'temperature', 'energy', 'draw_l',
                'initial_temperature')
    METADATA = ('name', 'volume_l', 'nominal_power', 'efficiency', 'loss_kw_per_k',
                'inlet_temperature', 'ambient_temperature', 'service_temperature',
                'max_temperature', 'initial_temperature')
    SERIES = {'draw_l': 'hot_water_draw'}
    INITIAL_STATE = 'water_temperature'
    STORES_ENERGY = True

    def __init__(self, *, minutes_per_time_step: float, name: str, volume_l: float,
                 nominal_power: float, efficiency: float, loss_kw_per_k: float,
                 inlet_temperature: float, ambient_temperature: float,
                 service_temperature: float, max_temperature: float,
                 initial_temperature: float):
        values = dict(volume_l=volume_l, nominal_power=nominal_power, efficiency=efficiency,
                      loss_kw_per_k=loss_kw_per_k, inlet_temperature=inlet_temperature,
                      ambient_temperature=ambient_temperature,
                      service_temperature=service_temperature, max_temperature=max_temperature,
                      initial_temperature=initial_temperature)
        check_finite('EWH', values)
        for key, value in values.items():
            setattr(self, key, float(value))
        self.name = name
        self.hours_per_time_step = float(minutes_per_time_step) / 60
        if not (self.hours_per_time_step > 0 and self.volume_l > 0 and self.nominal_power > 0
                and 0 < self.efficiency <= 1 and self.loss_kw_per_k >= 0
                and self.inlet_temperature < self.service_temperature <= self.max_temperature
                and self.inlet_temperature <= self.initial_temperature <= self.max_temperature
                and self.inlet_temperature <= self.ambient_temperature <= self.max_temperature):
            raise ValueError('invalid EWH physical parameters')
        self.heat_capacity = self.volume_l * self.WATER_KWH_PER_L_K
        self.reset()

    @property
    def thermal_energy(self) -> float:
        """Stored heat above the inlet temperature (kWh)."""
        return self.heat_capacity * (self.temperature - self.inlet_temperature)

    def thermal_transition(self, temperature: float, draw_l: float) -> tuple[float, float, float, float]:
        """Affine interval map of the tank: ``T_end = intercept + slope * power``.

        Returns ``(intercept, slope, draw_heat, unserved_energy)`` for a tank starting
        at ``temperature`` and a draw of ``draw_l`` litres.
        """
        if not math.isfinite(draw_l) or draw_l < 0:
            raise ValueError('the draw volume must be finite and non-negative')
        delta = temperature - self.inlet_temperature
        ratio = draw_l / self.volume_l
        after_draw = self.inlet_temperature + delta * math.exp(-ratio)
        draw_heat = self.heat_capacity * delta * (-math.expm1(-ratio))
        # Integral of max(T_service - T_outlet(v), 0) dv over the draw; the outlet
        # temperature decays exponentially with the drawn volume v.
        target_delta = self.service_temperature - self.inlet_temperature
        crossing = self.volume_l * math.log(delta / target_delta) if delta > target_delta else 0.0
        start = min(draw_l, max(0.0, crossing))
        unserved = self.WATER_KWH_PER_L_K * (
            target_delta * (draw_l - start)
            - delta * self.volume_l * (math.exp(-start / self.volume_l) - math.exp(-ratio)))
        h, c, loss = self.hours_per_time_step, self.heat_capacity, self.loss_kw_per_k
        decay = math.exp(-loss * h / c)
        intercept = self.ambient_temperature + (after_draw - self.ambient_temperature) * decay
        slope = self.efficiency * (-math.expm1(-loss * h / c)) / loss if loss else self.efficiency * h / c
        return intercept, slope, draw_heat, max(0.0, unserved)

    def predict(self, state: int, power: float, draw_l: float) -> tuple[float, float, float, float]:
        """Return ``(end temperature, executed power, draw heat, unserved energy)``."""
        intercept, slope, draw_heat, unserved = self.thermal_transition(self.temperature, draw_l)
        cap = max(0.0, (self.max_temperature - intercept) / slope)
        actual = min(power, self.nominal_power, cap) if state == 1 else 0.0
        return intercept + slope * actual, actual, draw_heat, unserved

    def update(self, control_signal: dict | None, draw_l: float = 0.0) -> None:
        if control_signal is not None:
            state = control_signal['state_expectation']
            power = float(control_signal['power_expectation'])
            if state not in (0, 1) or not math.isfinite(power) or not 0 <= power <= self.nominal_power + 1e-6:
                raise ValueError('an EWH command needs mode 0 or 1 and a power within the rating')
            self.command_state = int(state)
            self.command_power = min(power, self.nominal_power) if state else 0.0
        previous = self.thermal_energy
        self.temperature, self.power, self.draw_energy, self.unserved_energy = self.predict(
            self.command_state, self.command_power, float(draw_l))
        self.state = self.command_state
        self.draw_l = float(draw_l)
        self.required_energy = self.draw_l * self.WATER_KWH_PER_L_K * (
            self.service_temperature - self.inlet_temperature)
        self.heat_loss = (previous + self.efficiency * self.power * self.hours_per_time_step
                          - self.draw_energy - self.thermal_energy)
        self.high_limit_active = int(self.command_state == 1 and self.power < self.command_power - 1e-9)

    def reset(self, temperature: float | None = None) -> None:
        self.temperature = self.initial_temperature if temperature is None else float(temperature)
        if not self.inlet_temperature <= self.temperature <= self.max_temperature:
            raise ValueError('initial EWH temperature outside the physical bounds')
        self.command_state = self.state = 0
        self.command_power = self.power = 0.0
        self.draw_l = self.draw_energy = self.unserved_energy = self.required_energy = 0.0
        self.heat_loss = 0.0
        self.high_limit_active = 0

    def start(self, inputs: dict, initial: float | None) -> None:
        self.reset(initial)
        self.start_temperature = self.temperature

    def step(self, signal: dict | None, inputs: dict) -> None:
        # The draw of the interval happens at its left end, then the tank heats and loses heat.
        self.update(signal, inputs['draw_l'])

    @property
    def household_power(self) -> float:
        return self.state * self.power

    def initial_bounds(self) -> tuple[float, float]:
        return self.inlet_temperature, self.max_temperature

    def grid_energy_to_restore(self, deficit: float) -> float:
        return deficit / self.efficiency

    def record(self) -> dict:
        return {'state': self.state, 'power': self.power, 'command_power': self.command_power,
                'temperature': self.temperature, 'energy': self.thermal_energy,
                'initial_temperature': self.start_temperature,
                'interval_draw_l': self.draw_l, 'draw_energy': self.draw_energy,
                'unserved_energy': self.unserved_energy, 'required_energy': self.required_energy,
                'heat_loss': self.heat_loss, 'high_limit': self.high_limit_active}
