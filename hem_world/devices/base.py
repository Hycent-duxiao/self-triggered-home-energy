"""What the world needs to know about a device.

A device type is a subclass of :class:`Device`. The world only uses the members below, so
a new type (say an electric vehicle) is added by writing one class and registering it in
:data:`hem_world.devices.DEVICE_TYPES`; the simulation loop, the meter and the default
observation need no change.

Controllable devices keep a zero-order-held command register (mode and power). A command
packet overwrites the register; a HOLD packet (``None``) leaves it unchanged. Physical
limits act on the executed power only and never rewrite the register, so a held command
resumes when the limit no longer binds.

Units: kW, kWh, hours or minutes, litres, deg C.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar


def check_finite(name: str, values: dict) -> None:
    if not all(math.isfinite(float(value)) for value in values.values()):
        raise ValueError(f'{name} parameters must be finite')


class Device:
    """Base class of all device types."""

    MODES: ClassVar[tuple[int, ...]] = ()          # modes a command may request; empty: not controllable
    MODULATING: ClassVar[bool] = False             # the command also sets the power
    OBSERVED: ClassVar[tuple[str, ...]] = ()       # own variables in the default observation
    METADATA: ClassVar[tuple[str, ...]] = ()       # attributes that describe the installed unit
    SERIES: ClassVar[dict[str, str]] = {}          # own exogenous inputs: variable -> Data attribute
    INITIAL_STATE: ClassVar[str | None] = None     # ``<name>_range`` of the protocol draws it
    STORES_ENERGY: ClassVar[bool] = False          # records ``energy``; settled at the episode end

    @classmethod
    def from_config(cls, parameters: dict, minutes_per_time_step: int) -> Device:
        """Build the device from its ``<key>_ATTRIBUTES`` section."""
        return cls(minutes_per_time_step=minutes_per_time_step, **parameters)

    def start(self, inputs: dict, initial: float | None) -> None:
        """Begin an episode in the drawn initial state (``None``: the nominal one).

        ``inputs`` are the conditions at the start, as in :meth:`step`.
        """
        raise NotImplementedError

    def step(self, signal: dict | None, inputs: dict) -> None:
        """Execute one interval with a command or ``None`` (HOLD).

        ``inputs`` holds the conditions at the left end of the interval: weather, price,
        base load, occupancy, indoor temperature and the device's own ``SERIES``.
        """
        raise NotImplementedError

    @property
    def household_power(self) -> float:
        """Mean power drawn from the household over the interval (kW); negative: supplied."""
        raise NotImplementedError

    @property
    def room_heat(self) -> float:
        """Heat delivered to the indoor air over the interval (kW)."""
        return 0.0

    def record(self) -> dict[str, Any]:
        """State after the interval, by variable name without the device key."""
        raise NotImplementedError

    @property
    def rated_power(self) -> float:
        """Largest power a command can request (kW)."""
        return self.nominal_power

    def initial_bounds(self) -> tuple[float, float]:
        """Physical bounds of ``INITIAL_STATE``."""
        raise NotImplementedError

    def grid_energy_to_restore(self, deficit: float) -> float:
        """Grid energy (kWh) that refills ``deficit`` kWh of stored energy."""
        raise NotImplementedError

    def get_metadata(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.METADATA}
