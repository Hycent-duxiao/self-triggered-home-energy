"""Fixed-cycle appliance: the washing machine (WM)."""

from __future__ import annotations

from hem_world.devices.base import Device


class IndivisibleDevice(Device):
    """Fixed-cycle appliance such as a washing machine (WM).

    A start command while idle begins a cycle of ``cycle_duration_minutes`` at rated
    power. The cycle cannot be interrupted or modulated; it switches off by itself at
    the end of its last interval, so the next decision point already sees it idle.
    ``state``/``power`` describe the right end of the interval, ``interval_state`` /
    ``interval_power`` the interval just executed (used for metering).
    """

    MODES = (0, 1)
    OBSERVED = ('control', 'state', 'power', 'remaining_cycle_minutes')
    METADATA = ('name', 'nominal_power', 'standby_power', 'cycle_duration_minutes')

    @classmethod
    def from_config(cls, parameters: dict, minutes_per_time_step: int) -> IndivisibleDevice:
        # The queue length belongs to the task queue (hem_world.laundry), not to the machine.
        own = {name: value for name, value in parameters.items() if name != 'max_pending_jobs'}
        return cls(minutes_per_time_step=minutes_per_time_step, **own)

    def __init__(self, *, name: str, nominal_power: float, standby_power: float,
                 cycle_duration_minutes: float, minutes_per_time_step: float):
        self.name = name
        self.nominal_power = float(nominal_power)
        self.standby_power = float(standby_power)
        self.cycle_duration_minutes = float(cycle_duration_minutes)
        self.minutes_per_time_step = float(minutes_per_time_step)
        steps = self.cycle_duration_minutes / self.minutes_per_time_step
        if self.cycle_duration_minutes <= 0 or abs(steps - round(steps)) > 1e-9:
            raise ValueError('cycle_duration_minutes must be a positive multiple of the time step')
        self.reset()

    def update(self, control_signal: dict | None) -> bool:
        """Execute one interval; return whether a new cycle started at its left end."""
        idle = self.remaining_cycle_minutes <= 0
        self.started_this_step = bool(idle and control_signal is not None
                                      and control_signal['state_expectation'] != 0)
        if self.started_this_step:
            self.remaining_cycle_minutes = self.cycle_duration_minutes
        if self.remaining_cycle_minutes > 0:
            self.interval_state, self.interval_power = 1, self.nominal_power
            self.remaining_cycle_minutes = max(0.0, self.remaining_cycle_minutes - self.minutes_per_time_step)
        else:
            self.interval_state, self.interval_power = 0, self.standby_power
        self.state = int(self.remaining_cycle_minutes > 0)
        self.power = self.nominal_power if self.state else self.standby_power
        return self.started_this_step

    def reset(self) -> None:
        self.remaining_cycle_minutes = 0.0
        self.started_this_step = False
        self.state = self.interval_state = 0
        self.power = self.interval_power = self.standby_power

    def start(self, inputs: dict, initial: float | None) -> None:
        self.reset()

    def step(self, signal: dict | None, inputs: dict) -> None:
        self.update(signal)

    @property
    def household_power(self) -> float:
        # A cycle that ends during the interval ran for all of it.
        return self.interval_power

    def record(self) -> dict:
        return {'state': self.interval_state, 'power': self.interval_power,
                'remaining_cycle_minutes': self.remaining_cycle_minutes,
                'cycle_start': int(self.started_this_step)}
