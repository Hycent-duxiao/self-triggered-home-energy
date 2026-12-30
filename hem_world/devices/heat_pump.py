"""Air-to-air heat pump (AC)."""

from __future__ import annotations

from hem_world.devices.base import Device


class HeatPump(Device):
    """Air-to-air heat pump (AC) with modulating electric input power.

    ``state`` is 1 for heating, -1 for cooling and 0 for off (standby power). The
    coefficient of performance is a fixed fraction of the Carnot value between the
    refrigerant temperatures, which differ from the air temperatures by constant coil
    approach temperatures:

        cooling: T_evap = T_in - dT_in,  T_cond = T_out + dT_out,  COP = eta T_evap / (T_cond - T_evap)
        heating: T_cond = T_in + dT_in,  T_evap = T_out - dT_out,  COP = eta T_cond / (T_cond - T_evap)

    The COP is capped at ``max_cop``. ``distribution_efficiency`` is the share of the heat or
    cold that reaches the rooms as sensible heat; the rest is lost in the ducts or is latent.
    Heating has no latent share and other losses in the unit: ``heating_distribution_efficiency``
    and ``heating_carnot_efficiency`` hold for it when given, otherwise the values of cooling.
    :meth:`delivered_share` returns the value of a mode.

    ``cooling_capacity`` (kW of heat), when given, is the most the unit removes in any weather. On a
    mild day it then draws less than ``nominal_power``; the command register keeps the requested power.

    With eta = 0.45, dT_in = 17 K and dT_out = 10 K
    the model gives COP 3.6 in cooling at the AHRI A point (35 C outdoor, 26.7 C
    indoor; EER 12.2, the 2015 US Southwest minimum) and 3.5 in heating at the
    AHRI H1 point (8.3 C outdoor, 21.1 C indoor).
    """

    MODES = (-1, 0, 1)
    MODULATING = True
    OBSERVED = ('control', 'state', 'power')
    METADATA = ('name', 'nominal_power', 'standby_power', 'carnot_efficiency',
                'indoor_coil_approach', 'outdoor_coil_approach', 'max_cop', 'distribution_efficiency')

    @classmethod
    def from_config(cls, parameters: dict, minutes_per_time_step: int) -> HeatPump:
        return cls(**parameters)

    def __init__(self, *, name: str, nominal_power: float, standby_power: float,
                 carnot_efficiency: float, indoor_coil_approach: float,
                 outdoor_coil_approach: float, max_cop: float, distribution_efficiency: float = 1.0,
                 cooling_capacity: float | None = None, heating_carnot_efficiency: float | None = None,
                 heating_distribution_efficiency: float | None = None):
        heating = {'heating_carnot_efficiency': heating_carnot_efficiency,
                   'heating_distribution_efficiency': heating_distribution_efficiency}
        if not 0 < carnot_efficiency <= 1:
            raise ValueError('carnot_efficiency must lie in (0, 1]')
        if min(indoor_coil_approach, outdoor_coil_approach) < 0 or max_cop <= 0:
            raise ValueError('coil approaches must be non-negative and max_cop positive')
        if not 0 < distribution_efficiency <= 1:
            raise ValueError('distribution_efficiency must lie in (0, 1]')
        if cooling_capacity is not None and not cooling_capacity > 0:
            raise ValueError('cooling_capacity must be positive')
        for key, value in heating.items():
            if value is not None and not 0 < value <= 1:
                raise ValueError(f'{key} must lie in (0, 1]')
        self.name = name
        self.nominal_power = float(nominal_power)
        self.standby_power = float(standby_power)
        self.carnot_efficiency = float(carnot_efficiency)
        self.indoor_coil_approach = float(indoor_coil_approach)
        self.outdoor_coil_approach = float(outdoor_coil_approach)
        self.max_cop = float(max_cop)
        self.distribution_efficiency = float(distribution_efficiency)
        self.heating_carnot_efficiency = float(
            carnot_efficiency if heating_carnot_efficiency is None else heating_carnot_efficiency)
        self.heating_distribution_efficiency = float(
            distribution_efficiency if heating_distribution_efficiency is None else heating_distribution_efficiency)
        self.METADATA = (*type(self).METADATA, *(key for key, value in heating.items() if value is not None))
        self.cooling_capacity = None if cooling_capacity is None else float(cooling_capacity)
        if self.cooling_capacity is not None:
            # The executed power can differ from the register, so an observer needs both for a Markov state.
            self.OBSERVED = (*type(self).OBSERVED, 'command_power')
            self.METADATA = (*self.METADATA, 'cooling_capacity')
        self.state, self.command_power, self.power, self.cop = 0, 0.0, self.standby_power, 0.0

    def coefficient_of_performance(self, state: int, indoor_temperature: float,
                                   outdoor_temperature: float) -> float:
        """COP of ``state`` at the given air temperatures (0 when off)."""
        if state == 0:
            return 0.0
        if state == 1:
            condensing = indoor_temperature + self.indoor_coil_approach
            evaporating = outdoor_temperature - self.outdoor_coil_approach
            useful_side, efficiency = condensing, self.heating_carnot_efficiency
        elif state == -1:
            condensing = outdoor_temperature + self.outdoor_coil_approach
            evaporating = indoor_temperature - self.indoor_coil_approach
            useful_side, efficiency = evaporating, self.carnot_efficiency
        else:
            raise ValueError('state must be one of -1, 0, 1')
        lift = condensing - evaporating
        if lift <= 0:
            return self.max_cop
        return min(self.max_cop, efficiency * (useful_side + 273.15) / lift)

    def delivered_share(self, state: int) -> float:
        """Share of the heat (1) or cold (-1) of the unit that reaches the rooms as sensible heat."""
        return self.heating_distribution_efficiency if state == 1 else self.distribution_efficiency

    def power_limit(self, state: int, indoor_temperature: float, outdoor_temperature: float) -> float:
        """Largest electric power (kW) of a running mode at the given air temperatures."""
        if state == -1 and self.cooling_capacity is not None:
            cop = self.coefficient_of_performance(state, indoor_temperature, outdoor_temperature)
            return min(self.nominal_power, self.cooling_capacity / cop)
        return self.nominal_power

    def output_heat_power(self) -> float:
        """Heat delivered to the indoor air (kW); negative while cooling."""
        return 0.0 if self.state == 0 else self.state * self.power * self.cop * self.delivered_share(self.state)

    def update(self, control_signal: dict | None, indoor_temperature: float,
               outdoor_temperature: float) -> None:
        """Apply a command (or hold) and evaluate the COP at the left-end air temperatures."""
        if control_signal is not None:
            self.state = control_signal['state_expectation']
            self.command_power = min(control_signal['power_expectation'], self.nominal_power) if self.state != 0 else 0.0
        self.power = (min(self.command_power, self.power_limit(self.state, indoor_temperature, outdoor_temperature))
                      if self.state != 0 else self.standby_power)
        self.cop = self.coefficient_of_performance(self.state, indoor_temperature, outdoor_temperature)

    def reset(self, indoor_temperature: float, outdoor_temperature: float) -> None:
        self.state, self.command_power, self.power = 0, 0.0, self.standby_power
        self.cop = self.coefficient_of_performance(self.state, indoor_temperature, outdoor_temperature)

    def start(self, inputs: dict, initial: float | None) -> None:
        self.reset(inputs['indoor_temperature'], inputs['outdoor_temperature'])

    def step(self, signal: dict | None, inputs: dict) -> None:
        self.update(signal, inputs['indoor_temperature'], inputs['outdoor_temperature'])

    @property
    def household_power(self) -> float:
        return self.power

    @property
    def room_heat(self) -> float:
        return self.output_heat_power()

    def record(self) -> dict:
        return {'state': self.state, 'power': self.power, 'cop': self.cop, 'command_power': self.command_power}
