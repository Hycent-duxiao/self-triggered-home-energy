"""Two-node (2R2C) thermal model of a single-zone house.

The air node holds the indoor air and the furniture; the mass node holds the
internal and envelope construction mass. The structure follows the simple hourly
method of ISO 13790 with the surface node merged into the air node:

    C_a dT_a/dt = K_ao (T_o - T_a) + K_am (T_m - T_a) + Q_a
    C_m dT_m/dt = K_mo (T_o - T_m) + K_mg (T_g - T_m) + K_am (T_a - T_m) + Q_m

* ``K_ao`` couples air to outdoors through infiltration and the windows.
* ``K_mo`` couples the mass to outdoors through the opaque envelope.
* ``K_mg`` couples the mass to the ground below the house; without it (the default) the floor is adiabatic.
* ``K_am = h_ms A_m`` with ``h_ms = 9.1 W/(m2 K)`` and ``A_m`` the effective mass area.
* ``Q_a`` holds the HVAC heat, the internal gains and part of the window solar gain;
  ``Q_m`` holds the remaining window solar gain and the opaque-envelope solar gain.

The windows receive the global horizontal irradiance, or, when ``front_azimuth`` is given, the
irradiance on four facades with equal window areas. The ground temperature is a yearly sine.

Outdoor temperature and all heat inputs are held constant over a control interval,
and the state is advanced with the exact zero-order-hold discretization
(matrix exponential), so the result does not depend on an integration step.

Units: temperatures in deg C, heat flows in W inside this module and kW at its
interface, capacities in Wh/K, conductances in W/K.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.linalg import expm

from hem_world.solar import beam_and_diffuse, window_irradiance

AIR_HEAT_CAPACITY_WH_PER_M3K = 1.2 * 1006.0 / 3600.0  # density x specific heat of air
SURFACE_TO_MASS_W_PER_M2K = 9.1  # ISO 13790 h_ms
EXTERNAL_SURFACE_RESISTANCE_M2K_PER_W = 0.04  # ISO 6946 R_se


class Building:
    """Single-zone 2R2C house driven by weather, internal gains and HVAC heat."""

    def __init__(
            self,
            minutes_per_time_step: float,
            floor_area_m2: float,
            volume_m3: float,
            envelope_area_m2: float,
            window_area_m2: float,
            opaque_u_w_per_m2k: float,
            window_u_w_per_m2k: float,
            air_changes_per_hour: float,
            window_shgc: float,
            window_solar_factor: float,
            opaque_solar_absorptance: float,
            opaque_solar_factor: float,
            mass_kj_per_m2k: float,
            mass_area_factor: float,
            furniture_factor: float,
            solar_to_air_fraction: float,
            occupant_gain_kw: float,
            appliance_gain_share: float = 1.0,
            front_azimuth: float | None = None,
            ground_u_w_per_m2k: float = 0.0,
            ground_temperature_mean: float = 0.0,
            ground_temperature_amplitude: float = 0.0,
            ground_coldest_day: float = 0.0,
    ):
        positive = dict(
            minutes_per_time_step=minutes_per_time_step, floor_area_m2=floor_area_m2,
            volume_m3=volume_m3, mass_kj_per_m2k=mass_kj_per_m2k,
            mass_area_factor=mass_area_factor, furniture_factor=furniture_factor)
        for name, value in positive.items():
            if not value > 0:
                raise ValueError(f'{name} must be positive, got {value}')
        if not 0 <= window_area_m2 < envelope_area_m2:
            raise ValueError('window area must lie in [0, envelope area)')
        for name, value in dict(window_shgc=window_shgc, window_solar_factor=window_solar_factor,
                                opaque_solar_absorptance=opaque_solar_absorptance,
                                solar_to_air_fraction=solar_to_air_fraction).items():
            if not 0 <= value <= 1:
                raise ValueError(f'{name} must lie in [0, 1], got {value}')
        if min(opaque_solar_factor, opaque_u_w_per_m2k, window_u_w_per_m2k, air_changes_per_hour, occupant_gain_kw,
               appliance_gain_share, ground_u_w_per_m2k) < 0:
            raise ValueError('conductances, air changes and internal gains must be non-negative')

        self.hours_per_time_step = minutes_per_time_step / 60.0
        self.parameters = dict(
            floor_area_m2=floor_area_m2, volume_m3=volume_m3, envelope_area_m2=envelope_area_m2,
            window_area_m2=window_area_m2, opaque_u_w_per_m2k=opaque_u_w_per_m2k,
            window_u_w_per_m2k=window_u_w_per_m2k, air_changes_per_hour=air_changes_per_hour,
            window_shgc=window_shgc, window_solar_factor=window_solar_factor,
            opaque_solar_absorptance=opaque_solar_absorptance,
            opaque_solar_factor=opaque_solar_factor, mass_kj_per_m2k=mass_kj_per_m2k,
            mass_area_factor=mass_area_factor, furniture_factor=furniture_factor,
            solar_to_air_fraction=solar_to_air_fraction, occupant_gain_kw=occupant_gain_kw,
            appliance_gain_share=appliance_gain_share, front_azimuth=front_azimuth,
            ground_u_w_per_m2k=ground_u_w_per_m2k, ground_temperature_mean=ground_temperature_mean,
            ground_temperature_amplitude=ground_temperature_amplitude, ground_coldest_day=ground_coldest_day)

        air_capacity = AIR_HEAT_CAPACITY_WH_PER_M3K * volume_m3
        opaque_area = envelope_area_m2 - window_area_m2
        self.air_capacity_wh_per_k = furniture_factor * air_capacity
        self.mass_capacity_wh_per_k = mass_kj_per_m2k * floor_area_m2 / 3.6
        self.air_outdoor_w_per_k = air_capacity * air_changes_per_hour + window_u_w_per_m2k * window_area_m2
        self.mass_outdoor_w_per_k = opaque_u_w_per_m2k * opaque_area
        self.mass_ground_w_per_k = ground_u_w_per_m2k * floor_area_m2
        self.air_mass_w_per_k = SURFACE_TO_MASS_W_PER_M2K * mass_area_factor * floor_area_m2
        # Solar gain per W/m2 of irradiance, in W.
        self.window_solar_w = window_area_m2 * window_shgc * window_solar_factor
        self.opaque_solar_w = (opaque_solar_absorptance * EXTERNAL_SURFACE_RESISTANCE_M2K_PER_W
                               * self.mass_outdoor_w_per_k * opaque_solar_factor)
        self.solar_to_air_fraction = solar_to_air_fraction
        self.occupant_gain_kw = occupant_gain_kw
        self.appliance_gain_share = appliance_gain_share

        c_a, c_m = self.air_capacity_wh_per_k, self.mass_capacity_wh_per_k
        k_ao, k_mo, k_am = self.air_outdoor_w_per_k, self.mass_outdoor_w_per_k, self.air_mass_w_per_k
        k_mg = self.mass_ground_w_per_k
        # State x = [T_air, T_mass]; input u = [T_out, Q_air (W), Q_mass (W)]; time in hours.
        a = np.array([[-(k_ao + k_am) / c_a, k_am / c_a],
                      [k_am / c_m, -(k_am + k_mo + k_mg) / c_m]])
        b = np.array([[k_ao / c_a, 1.0 / c_a, 0.0],
                      [k_mo / c_m, 0.0, 1.0 / c_m]])
        augmented = np.zeros((5, 5))
        augmented[:2, :2], augmented[:2, 2:] = a, b
        transition = expm(augmented * self.hours_per_time_step)
        self.state_matrix = transition[:2, :2]
        self.input_matrix = transition[:2, 2:]

        self.indoor_temperature: float | None = None
        self.mass_temperature: float | None = None

    def window_irradiance(self, data: Any) -> np.ndarray:
        """Irradiance (W/m2) on the windows for the series of ``data`` (:class:`hem_world.data.Data`)."""
        horizontal = np.asarray(data.solar_radiation)
        if self.parameters['front_azimuth'] is None:
            return horizontal
        elevation, azimuth = np.asarray(data.sun_elevation), np.asarray(data.sun_azimuth)
        if np.isnan(elevation).any():
            raise ValueError('an oriented house needs the site of the household in DATA_ATTRIBUTES')
        beam, diffuse = beam_and_diffuse(horizontal, elevation, np.asarray(data.extraterrestrial))
        return window_irradiance(beam, diffuse, horizontal, elevation, azimuth, self.parameters['front_azimuth'])

    def ground_temperature(self, day_of_year) -> np.ndarray:
        """Temperature (deg C) of the ground below the house."""
        p = self.parameters
        return p['ground_temperature_mean'] - p['ground_temperature_amplitude'] * np.cos(
            2.0 * np.pi * (np.asarray(day_of_year, dtype=float) - p['ground_coldest_day']) / 365.0)

    def heat_inputs_w(self, solar_radiation: float, internal_gain_kw: float, hvac_heat_kw: float,
                      window_irradiance: float | None = None, ground_temperature: float = 0.0) -> tuple[float, float]:
        """Return the heat flows (W) into the air node and the mass node.

        ``window_irradiance`` is ``solar_radiation`` unless the house has an orientation.
        """
        irradiance = max(float(solar_radiation), 0.0)
        window_solar = self.window_solar_w * (irradiance if window_irradiance is None
                                              else max(float(window_irradiance), 0.0))
        air = (self.solar_to_air_fraction * window_solar
               + 1000.0 * (internal_gain_kw + hvac_heat_kw))
        mass = ((1.0 - self.solar_to_air_fraction) * window_solar + self.opaque_solar_w * irradiance
                + self.mass_ground_w_per_k * ground_temperature)
        return air, mass

    def next_state(self, outdoor_temperature: float, solar_radiation: float, internal_gain_kw: float,
                   hvac_heat_kw: float, window_irradiance: float | None = None,
                   ground_temperature: float = 0.0) -> np.ndarray:
        """Return [T_air, T_mass] at the end of the interval without changing the state."""
        if self.indoor_temperature is None:
            raise RuntimeError('reset the building before stepping it')
        air, mass = self.heat_inputs_w(solar_radiation, internal_gain_kw, hvac_heat_kw, window_irradiance,
                                       ground_temperature)
        state = np.array([self.indoor_temperature, self.mass_temperature])
        return self.state_matrix @ state + self.input_matrix @ np.array(
            [outdoor_temperature, air, mass])

    def indoor_temperature_affine(self, outdoor_temperature: float, solar_radiation: float, internal_gain_kw: float,
                                  window_irradiance: float | None = None,
                                  ground_temperature: float = 0.0) -> tuple[float, float]:
        """Return ``(a, b)`` with end-of-interval air temperature ``a + b * hvac_heat_kw``."""
        free = self.next_state(outdoor_temperature, solar_radiation, internal_gain_kw, 0.0,
                               window_irradiance, ground_temperature)
        return float(free[0]), float(1000.0 * self.input_matrix[0, 1])

    def update(self, outdoor_temperature: float, solar_radiation: float, internal_gain_kw: float,
               hvac_heat_kw: float, window_irradiance: float | None = None, ground_temperature: float = 0.0) -> None:
        air, mass = self.next_state(outdoor_temperature, solar_radiation, internal_gain_kw, hvac_heat_kw,
                                    window_irradiance, ground_temperature)
        self.indoor_temperature, self.mass_temperature = float(air), float(mass)

    def internal_gain_kw(self, appliance_load_kw: float, occupancy: float) -> float:
        """Sensible internal gain: ``appliance_gain_share`` kW of heat per kW of appliances, plus occupants."""
        return self.appliance_gain_share * float(appliance_load_kw) + self.occupant_gain_kw * float(occupancy)

    def reset(self, indoor_temperature: float, mass_temperature: float | None = None) -> None:
        self.indoor_temperature = float(indoor_temperature)
        self.mass_temperature = float(indoor_temperature if mass_temperature is None else mass_temperature)

    def time_constants_hours(self) -> tuple[float, float]:
        """Return the two time constants of the free response, fast first."""
        rates = np.linalg.eigvals(self.state_matrix).real
        fast, slow = sorted(-self.hours_per_time_step / np.log(rates))
        return float(fast), float(slow)

    def total_conductance_w_per_k(self) -> float:
        """Steady-state indoor-outdoor conductance (both paths in parallel, ground excluded)."""
        k_ao, k_mo, k_am = self.air_outdoor_w_per_k, self.mass_outdoor_w_per_k, self.air_mass_w_per_k
        return k_ao + k_am * k_mo / (k_am + k_mo)

    def get_metadata(self) -> Mapping[str, Any]:
        fast, slow = self.time_constants_hours()
        return {
            **self.parameters,
            'hours_per_time_step': self.hours_per_time_step,
            'air_capacity_wh_per_k': self.air_capacity_wh_per_k,
            'mass_capacity_wh_per_k': self.mass_capacity_wh_per_k,
            'air_outdoor_w_per_k': self.air_outdoor_w_per_k,
            'mass_outdoor_w_per_k': self.mass_outdoor_w_per_k,
            'mass_ground_w_per_k': self.mass_ground_w_per_k,
            'air_mass_w_per_k': self.air_mass_w_per_k,
            'total_conductance_w_per_k': self.total_conductance_w_per_k(),
            'time_constants_hours': (fast, slow),
        }
