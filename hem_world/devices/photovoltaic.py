"""Rooftop photovoltaic array (PV)."""

from __future__ import annotations

import numpy as np

from hem_world.devices.base import Device
from hem_world.solar import tilted_irradiance


class Photovoltaic(Device):
    """Rooftop PV array.

    ``tilt`` and ``azimuth`` (degrees, azimuth clockwise from north) give the orientation of
    the modules; without them the array receives the global horizontal irradiance. An
    oriented array needs the ``site`` of the household in ``DATA_ATTRIBUTES``.

    DC power is proportional to irradiance up to the rating at standard test
    conditions, ``nominal_power = rated_irradiance * module_efficiency * panel_area``.
    The performance ratio lumps inverter, temperature, soiling and wiring losses
    (typically 0.8-0.9 for residential systems). Output is zero below
    ``min_solar_radiation``, where the inverter does not start.
    """

    OBSERVED = ('power',)
    METADATA = ('name', 'nominal_power', 'module_efficiency', 'rated_irradiance_w_per_m2',
                'min_solar_radiation', 'panel_area', 'performance_ratio', 'tilt', 'azimuth')
    SERIES = {'sun_elevation': 'sun_elevation', 'sun_azimuth': 'sun_azimuth', 'extraterrestrial': 'extraterrestrial'}

    @classmethod
    def from_config(cls, parameters: dict, minutes_per_time_step: int) -> Photovoltaic:
        return cls(**parameters)

    def __init__(self, *, name: str, module_efficiency: float, rated_irradiance_w_per_m2: float,
                 min_solar_radiation: float, panel_area: float, performance_ratio: float,
                 tilt: float | None = None, azimuth: float | None = None):
        if not 0 < module_efficiency <= 1:
            raise ValueError(f'module_efficiency must lie in (0, 1], got {module_efficiency}')
        if not 0 < performance_ratio <= 1:
            raise ValueError(f'performance_ratio must lie in (0, 1], got {performance_ratio}')
        if rated_irradiance_w_per_m2 <= 0 or panel_area <= 0:
            raise ValueError('rated irradiance and panel area must be positive')
        if min_solar_radiation < 0:
            raise ValueError('min_solar_radiation must be non-negative')
        if (tilt is None) != (azimuth is None) or (tilt is not None and not (0 <= tilt <= 90 and 0 <= azimuth <= 360)):
            raise ValueError('an oriented array needs a tilt in [0, 90] and an azimuth in [0, 360]')
        self.name = name
        self.tilt, self.azimuth = tilt, azimuth
        self.module_efficiency = float(module_efficiency)
        self.rated_irradiance_w_per_m2 = float(rated_irradiance_w_per_m2)
        self.min_solar_radiation = float(min_solar_radiation)
        self.panel_area = float(panel_area)
        self.performance_ratio = float(performance_ratio)
        self.nominal_power = self.rated_irradiance_w_per_m2 * self.module_efficiency * self.panel_area / 1000
        self.power = 0.0

    def array_irradiance(self, inputs: dict) -> np.ndarray:
        """Irradiance (W/m2) on the modules; ``inputs`` holds scalars or arrays."""
        if self.tilt is None:
            return inputs['solar_radiation']
        return tilted_irradiance(inputs['solar_radiation'], inputs['sun_elevation'], inputs['sun_azimuth'],
                                 inputs['extraterrestrial'], self.tilt, self.azimuth)

    def output_power(self, solar_radiation) -> np.ndarray:
        """AC power (kW) at the given irradiance on the modules (scalar or array)."""
        solar_radiation = np.asarray(solar_radiation, dtype=float)
        dc_power = np.minimum(solar_radiation * self.module_efficiency * self.panel_area / 1000,
                              self.nominal_power)
        return np.where(solar_radiation < self.min_solar_radiation, 0.0, dc_power * self.performance_ratio)

    def update(self, solar_radiation: float) -> None:
        self.power = float(self.output_power(solar_radiation))

    def reset(self, solar_radiation: float) -> None:
        self.update(solar_radiation)

    def start(self, inputs: dict, initial: float | None) -> None:
        self.reset(self.array_irradiance(inputs))
        if not np.isfinite(self.power):
            raise ValueError('an oriented array needs the site of the household in DATA_ATTRIBUTES')

    def step(self, signal: dict | None, inputs: dict) -> None:
        self.update(self.array_irradiance(inputs))

    @property
    def household_power(self) -> float:
        return -self.power

    def record(self) -> dict:
        return {'power': self.power}
