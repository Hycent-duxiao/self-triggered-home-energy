"""The on/off thermostat, and what it shares with the model predictive controller."""

from __future__ import annotations

from hem.shield import HEMActionConstraints
from hem_world.core import HEMEnv


def hold() -> dict:
    return {'control': 0, 'state_expectation': 0, 'power_expectation': 0.0}


def command(mode: int, power: float = 0.0) -> dict:
    return {'control': 1, 'state_expectation': int(mode), 'power_expectation': float(power)}


class ReferenceController:
    """What the controllers without learning share: held commands and the laundry rule."""

    def __init__(self, env: HEMEnv, hold_power_kw: float):
        self.env = env
        self.hold_power_kw = float(hold_power_kw)
        self.registers = HEMActionConstraints(env)

    def act(self) -> dict:
        """Commands of all devices for the current step."""
        raise NotImplementedError

    def measured(self, name: str) -> float:
        return float(self.env.AMI.running_buffer[f'{name}_history'][-1])

    def send(self, device: str, mode: int, power: float = 0.0) -> dict:
        """``command(mode, power)``, or HOLD if the held command is close enough."""
        held_mode, held_power = self.registers.held_command(device)
        if mode == held_mode and (mode == 0 or abs(power - held_power) < self.hold_power_kw):
            return hold()
        return command(mode, power)

    def start_pending_laundry(self) -> dict:
        idle = self.env.WM.remaining_cycle_minutes <= 0
        return command(1) if idle and self.env.AMI.laundry_tracker.pending_demands else hold()


class ThermostatController(ReferenceController):
    """On/off thermostats; they use only measured temperatures, the comfort target and occupancy.

    * AC, while the home is occupied: heating at rated power starts when the indoor temperature
      falls ``ac_on_k`` below the target and stops when it rises ``ac_off_k`` above it; cooling
      mirrors this. Switching to the opposite mode of the last one used needs ``ac_changeover_k``
      more (the changeover deadband of auto thermostats). Off while the home is unoccupied.
    * EWH: heats at rated power when the tank falls below ``ewh_setpoint_c - ewh_deadband_k``
      and stops at ``ewh_setpoint_c``.
    * WM: starts as soon as a task is pending.
    """

    def __init__(self, env: HEMEnv, *, hold_power_kw: float, ac_on_k: float, ac_off_k: float,
                 ac_changeover_k: float, ewh_setpoint_c: float, ewh_deadband_k: float):
        super().__init__(env, hold_power_kw)
        self.ac_on_k, self.ac_off_k = float(ac_on_k), float(ac_off_k)
        self.ac_changeover_k = float(ac_changeover_k)
        self.last_mode = 0
        self.ewh_setpoint_c, self.ewh_deadband_k = float(ewh_setpoint_c), float(ewh_deadband_k)

    def act(self) -> dict:
        if self.env.time_step == self.env.episode_tracker.episode_start_time_step:
            self.last_mode = 0      # weeks are evaluated independently
        return {'AC': self._ac(), 'EWH': self._ewh(), 'WM': self.start_pending_laundry()}

    def _ac(self) -> dict:
        if not self.measured('occupancy'):
            return self.send('AC', 0)
        error = self.measured('indoor_temperature') - self.measured('target_temperature')
        mode = self.env.AC.state
        if mode == 1 and error > self.ac_off_k or mode == -1 and error < -self.ac_off_k:
            mode = 0
        for candidate in (1, -1):
            start = self.ac_on_k + (self.ac_changeover_k if self.last_mode == -candidate else 0.0)
            if mode == 0 and candidate * error < -start:
                mode = candidate
        if mode == 0:
            return self.send('AC', 0)
        self.last_mode = mode
        return self.send('AC', mode, self.env.AC.nominal_power)

    def _ewh(self) -> dict:
        tank = self.env.EWH
        heating = tank.command_state == 1
        if tank.temperature < self.ewh_setpoint_c - self.ewh_deadband_k and not heating:
            return command(1, tank.nominal_power)
        if heating and tank.temperature >= self.ewh_setpoint_c:
            return command(0)
        return hold()
