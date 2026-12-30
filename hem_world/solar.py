"""Sun position, and irradiance on a tilted surface from global horizontal irradiance.

The weather station measures global horizontal irradiance only. It is split into beam and
diffuse light with the correlation of Erbs, Klein and Duffie (1982); the diffuse light is
taken as equally bright over the sky (Liu and Jordan 1963).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SOLAR_CONSTANT_W_PER_M2 = 1361.0
GROUND_ALBEDO = 0.2
LOWEST_SUN = np.sin(np.radians(3.0))     # below 3 degrees all light counts as diffuse


def sun_position(clock: pd.DatetimeIndex, latitude: float, longitude: float,
                 timezone: str) -> tuple[np.ndarray, np.ndarray]:
    """Elevation and azimuth of the sun in degrees (azimuth clockwise from north), after Spencer (1971).

    ``clock`` holds local clock readings, without time zone; an hour that occurs twice is the first.
    """
    utc = clock.tz_localize(timezone, ambiguous=np.ones(len(clock), dtype=bool),
                            nonexistent=pd.Timedelta(hours=1)).tz_convert('UTC')
    hours = utc.hour.to_numpy() + utc.minute.to_numpy() / 60.0
    year = 2.0 * np.pi * (utc.dayofyear.to_numpy() - 1 + (hours - 12.0) / 24.0) / 365.0
    declination = (0.006918 - 0.399912 * np.cos(year) + 0.070257 * np.sin(year)
                   - 0.006758 * np.cos(2 * year) + 0.000907 * np.sin(2 * year)
                   - 0.002697 * np.cos(3 * year) + 0.00148 * np.sin(3 * year))
    equation_of_time_h = 229.18 / 60.0 * (
        0.000075 + 0.001868 * np.cos(year) - 0.032077 * np.sin(year)
        - 0.014615 * np.cos(2 * year) - 0.040849 * np.sin(2 * year))
    hour_angle = np.radians(15.0 * (hours + longitude / 15.0 + equation_of_time_h - 12.0))
    phi = np.radians(latitude)
    sine = (np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(hour_angle))
    azimuth = np.arctan2(np.sin(hour_angle), np.cos(hour_angle) * np.sin(phi) - np.tan(declination) * np.cos(phi))
    return np.degrees(np.arcsin(np.clip(sine, -1.0, 1.0))), (np.degrees(azimuth) + 180.0) % 360.0


def beam_and_diffuse(horizontal, sun_elevation, extraterrestrial) -> tuple[np.ndarray, np.ndarray]:
    """Split global horizontal irradiance into beam light (on a surface facing the sun) and diffuse light."""
    horizontal = np.maximum(np.asarray(horizontal, dtype=float), 0.0)
    sine = np.sin(np.radians(sun_elevation))
    up = sine > LOWEST_SUN
    clearness = np.where(up, horizontal / (extraterrestrial * np.maximum(sine, LOWEST_SUN)), 0.0)
    share = np.where(
        clearness <= 0.22, 1.0 - 0.09 * clearness,
        np.where(clearness <= 0.80, 0.9511 - 0.1604 * clearness + 4.388 * clearness ** 2
                 - 16.638 * clearness ** 3 + 12.336 * clearness ** 4, 0.165))
    diffuse = horizontal * np.where(up, share, 1.0)
    return np.minimum((horizontal - diffuse) / np.maximum(sine, LOWEST_SUN), extraterrestrial), diffuse


def cos_incidence(sun_elevation, sun_azimuth, tilt: float, azimuth: float) -> np.ndarray:
    """Cosine of the angle between the sun and the normal of a surface, 0 when the sun is behind it."""
    elevation, slope = np.radians(sun_elevation), np.radians(tilt)
    return np.maximum(np.sin(elevation) * np.cos(slope) + np.cos(elevation) * np.sin(slope)
                      * np.cos(np.radians(np.asarray(sun_azimuth) - azimuth)), 0.0)


def tilted_irradiance(horizontal, sun_elevation, sun_azimuth, extraterrestrial, tilt: float, azimuth: float):
    """Irradiance (W/m2) on a surface tilted by ``tilt`` towards ``azimuth`` (degrees; scalars or arrays)."""
    beam, diffuse = beam_and_diffuse(horizontal, sun_elevation, extraterrestrial)
    slope = np.cos(np.radians(tilt))
    return (beam * cos_incidence(sun_elevation, sun_azimuth, tilt, azimuth) + diffuse * (1.0 + slope) / 2.0
            + np.maximum(horizontal, 0.0) * GROUND_ALBEDO * (1.0 - slope) / 2.0)


def window_irradiance(beam, diffuse, horizontal, sun_elevation, sun_azimuth, front_azimuth: float) -> np.ndarray:
    """Mean irradiance (W/m2) behind which windows of equal area on the four sides of a house stand.

    Beam light counts with the incidence angle modifier 1 - 0.1 (1 / cos(angle) - 1) of glass.
    """
    direct = 0.0
    for side in (0.0, 90.0, 180.0, 270.0):
        cosine = cos_incidence(sun_elevation, sun_azimuth, 90.0, front_azimuth + side)
        direct = direct + cosine * np.clip(1.0 - 0.1 * (1.0 / np.maximum(cosine, 0.05) - 1.0), 0.0, 1.0) / 4.0
    above = np.sin(np.radians(sun_elevation)) > LOWEST_SUN
    return np.where(above, beam * direct, 0.0) + np.asarray(diffuse) / 2.0 + GROUND_ALBEDO * np.asarray(horizontal) / 2.0


def extraterrestrial_irradiance(day_of_year) -> np.ndarray:
    """Irradiance (W/m2) on a surface facing the sun outside the atmosphere."""
    return SOLAR_CONSTANT_W_PER_M2 * (1.0 + 0.033 * np.cos(2.0 * np.pi * np.asarray(day_of_year) / 365.0))
