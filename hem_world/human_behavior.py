"""Occupant state read from the behaviour trace at the current time step."""

from __future__ import annotations

from hem_world.data import Data


class HumanBehavior:
    """Occupancy, comfort target and laundry requests at the current time step."""

    def __init__(self, data: Data):
        self.data = data
        self.occupancy: int | None = None
        self.target_temperature: float | None = None
        self.laundry_demand: int | None = None
        self.laundry_allowed_waiting_time: float | None = None

    def update(self, time_step: int) -> None:
        data = self.data
        self.occupancy = data.occupancy[time_step]
        self.target_temperature = data.target_temperature[time_step]
        self.laundry_demand = data.laundry_demand[time_step]
        self.laundry_allowed_waiting_time = data.laundry_allowed_waiting_time[time_step]

    def reset(self, time_step: int) -> None:
        self.update(time_step)
