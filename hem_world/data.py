"""Exogenous time series of a home: weather, base load, occupants, hot water and price.

Weather and price hold a complete one-minute calendar of one year with explicit timestamp
columns. Base load, behavior and hot water are compact tables of the five homes, which are
expanded to the same calendar. Each file is checked against its SHA-256 in ``configs/inputs.yaml``
before it is read. The simulation samples every ``minutes_per_time_step``-th row of a window;
hot-water volumes are summed over the interval that starts at the sampled row.

The base load comes from another year (``base_load_year``). It is moved by whole days, the
fewest that match the days of the week, so its clock times and weekdays agree with the calendar
of ``year``; the days it lacks at the end are taken from its start. It excludes the washing
machine, which is simulated as a device.

Data split (all blocks are contiguous in time, in this order)::

    | validation (early) | training | validation (late) | test |

Each block keeps its own right endpoint, so a block of N intervals stores N + 1
states. The two validation blocks are stored back to back; ``segments`` lists the
valid intervals so that no episode crosses the gap between them.
"""

from __future__ import annotations

import functools
import hashlib
import os

import numpy as np
import pandas as pd

from hem_world.solar import extraterrestrial_irradiance, sun_position

MINUTES_PER_DAY = 1440
TIME_COLUMNS = ('Year', 'Month', 'Day', 'Hour', 'Minute', 'Day Type')
WEATHER = ['Outdoor Drybulb Temperature [C]', 'Downwelling Global Solar [W/m2]']
PRICE = ['Electricity Pricing [$/kWh]']
MODES = ('train', 'val', 'test')


@functools.lru_cache(maxsize=None)
def _sha256(path: str, size: int, modified_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check_sha256(path: str, expected: str) -> None:
    """Refuse an input file whose content differs from the one of the paper."""
    status = os.stat(path)
    actual = _sha256(os.path.realpath(path), status.st_size, status.st_mtime_ns)
    if actual != expected:
        raise ValueError(f'{path} has SHA-256 {actual}, expected {expected}')


def validated_minute_index(frame: pd.DataFrame, path: str) -> pd.DatetimeIndex:
    """Return the timeline of a one-minute file after checking that it is complete and ordered."""
    missing = [column for column in TIME_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f'{path} is missing timestamp columns: {missing}')
    try:
        index = pd.DatetimeIndex(pd.to_datetime({
            'year': frame['Year'].astype(int), 'month': frame['Month'].astype(int),
            'day': frame['Day'].astype(int), 'hour': frame['Hour'].astype(int),
            'minute': frame['Minute'].astype(int)}))
    except (TypeError, ValueError) as error:
        raise ValueError(f'{path} contains invalid timestamps') from error
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError(f'{path} timestamps must be unique and increasing')
    if len(index) > 1 and not np.all(np.diff(index.asi8) == 60 * 1_000_000_000):
        raise ValueError(f'{path} must contain a gap-free one-minute timeline')
    if not np.array_equal(frame['Day Type'].to_numpy(dtype=int), index.dayofweek.to_numpy() + 1):
        raise ValueError(f'{path} has Day Type values inconsistent with its dates')
    return index


def _calendar(year: int) -> pd.DatetimeIndex:
    return pd.date_range(f'{year}-01-01', f'{year + 1}-01-01', freq='min', inclusive='left')


def aligned_rows(source_year: int, year: int) -> np.ndarray:
    """Row of the ``source_year`` calendar with the same clock time and weekday for each minute of ``year``."""
    source, target = _calendar(source_year), _calendar(year)
    days = (target[0].weekday() - source[0].weekday()) % 7
    return (np.arange(len(target)) + days * MINUTES_PER_DAY) % len(source)


@functools.lru_cache(maxsize=2)
def _minute_file(path: str, sha256: str, year: int, columns: tuple[str, ...]) -> pd.DataFrame:
    """Columns of a one-minute file that covers the calendar of ``year``; kept, because all homes share it."""
    frame = pd.read_csv(path)
    if not validated_minute_index(frame, path).equals(_calendar(year)):
        raise ValueError(f'{path} does not cover the {year} calendar')
    return frame[list(columns)]


def _base_load(path: str, home: int, year: int) -> pd.DataFrame:
    """Mean power of every quarter hour (W) as a one-minute column in kW."""
    table = pd.read_csv(path)
    if not np.array_equal(pd.to_datetime(table['Time [-]']), _calendar(year)[::15]):
        raise ValueError(f'{path} does not cover the {year} calendar')
    return pd.DataFrame({'Equipment Electric Power [kW]': np.repeat(table[f'Home {home} [W]'].to_numpy() / 1000, 15)})


def _human_behavior(path: str, home: int, year: int) -> pd.DataFrame:
    """One row per day: quarter hours at home, target temperature, laundry task with its allowed waiting time.

    The laundry demand lasts from the arrival of the task to the end of the allowed waiting
    time, or of the day, and the waiting time counts down. Presence is one hexadecimal digit per
    hour, whose bits are the quarter hours, the first one highest.
    """
    days = pd.read_csv(path, index_col='Home [-]', dtype={'At Home [-]': str}).loc[home]
    if not np.array_equal(pd.to_datetime(days['Date [-]']), pd.date_range(f'{year}-01-01', f'{year}-12-31')):
        raise ValueError(f'{path} does not cover the {year} calendar')

    def column(name: str) -> np.ndarray:
        return days[name].to_numpy()[:, None]

    hours = np.array([int(digit, 16) for digit in ''.join(days['At Home [-]'])])
    minute = np.arange(MINUTES_PER_DAY)
    start = column('Laundry Start [min]')
    remaining = start + column('Laundry Allowed Waiting Time [min]') - minute
    demand = (start >= 0) & (minute >= start) & (remaining >= 0)
    return pd.DataFrame({
        'Occupancy [-]': np.repeat((hours[:, None] & np.array([8, 4, 2, 1]) > 0).ravel(), 15).astype(int),
        'Target Temperature [C]': np.repeat(days['Target Temperature [C]'].to_numpy(dtype=float), MINUTES_PER_DAY),
        'Laundry Demand [-]': demand.ravel().astype(int),
        'Laundry Allowed Waiting Time [min]': np.where(demand, remaining, 0).ravel()})


def _hot_water(path: str, home: int, year: int) -> pd.DataFrame:
    """Volume of every minute in which water is drawn (minute 0 is the first of the year)."""
    draws = pd.read_csv(path, index_col='Home [-]', dtype={'Volume [L]': np.float32}).loc[home]
    litres = np.zeros(len(_calendar(year)))
    litres[draws['Minute of the Year [-]'].to_numpy()] = draws['Volume [L]'].to_numpy()
    return pd.DataFrame({'Hot Water Draw [L]': litres})


@functools.lru_cache(maxsize=2)
def _minute_table(paths: tuple[tuple[str, str, str], ...], year: int, base_load_year: int, home: int) -> pd.DataFrame:
    """Join the checked input files ``(name, path, sha256)`` on the calendar of ``year``; do not modify the result."""
    files = {name: (path, sha256) for name, path, sha256 in paths}
    calendar = _calendar(year)
    base_load = _base_load(files['base_load'][0], home, base_load_year)
    return pd.concat([
        pd.DataFrame({'Year': calendar.year, 'Month': calendar.month, 'Day': calendar.day, 'Hour': calendar.hour,
                      'Minute': calendar.minute, 'Day Type': calendar.weekday + 1}),
        _minute_file(*files['weather'], year, tuple(WEATHER)),
        base_load.iloc[aligned_rows(base_load_year, year)].reset_index(drop=True),
        _human_behavior(files['human_behavior'][0], home, year),
        _hot_water(files['hot_water'][0], home, year),
        _minute_file(*files['price'], year, tuple(PRICE))], axis=1)


class Data:
    """Sampled exogenous inputs of one data split.

    Parameters
    ----------
    data_start_end : (int, int)
        Half-open simulated window [start, end) in minutes from 1 January of ``year``.
    minutes_per_time_step : int
        Control interval; the window length must be a multiple of it.
    mode : str
        ``'train'``, ``'val'`` or ``'test'``.
    sha256 : dict
        Expected SHA-256 of each input file.
    home : int
        Number of the home in the tables of base load, behavior and hot water.
    site : dict
        ``latitude``, ``longitude`` and ``timezone``.
    split_config : dict
        ``edge_validation_days`` and ``test_days``.
    """

    def __init__(self, data_start_end: tuple[int, int], minutes_per_time_step: int, mode: str, *,
                 weather_path: str, base_load_path: str, human_behavior_path: str, hot_water_path: str,
                 price_path: str, year: int, base_load_year: int, sha256: dict, home: int, site: dict,
                 split_config: dict):
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
        paths = {'weather': weather_path, 'base_load': base_load_path, 'human_behavior': human_behavior_path,
                 'hot_water': hot_water_path, 'price': price_path}
        if set(sha256) != set(paths):
            raise ValueError(f'sha256 must list exactly {sorted(paths)}')
        for name, path in paths.items():
            check_sha256(path, sha256[name])
        table = _minute_table(tuple((name, path, sha256[name]) for name, path in paths.items()), year,
                              base_load_year, home)

        start, end = map(int, data_start_end)
        if not start < end or (end - start) % minutes_per_time_step:
            raise ValueError('the window must be non-empty and a whole number of steps')
        if end >= len(table):
            raise ValueError(f'the window needs the endpoint row {end}, but the inputs end at '
                             f'row {len(table) - 1}')
        window = table.iloc[start:end + 1:minutes_per_time_step].reset_index(drop=True)
        litres = table['Hot Water Draw [L]'].to_numpy()[start:end + minutes_per_time_step]
        window['Hot Water Draw [L]'] = np.add.reduceat(litres, np.arange(0, end - start + 1, minutes_per_time_step))
        intervals = (end - start) // minutes_per_time_step
        data, self.segments = self._split(window, intervals, minutes_per_time_step, mode, split_config)
        data = data.reset_index(drop=True)

        self.year = data['Year']
        self.month = data['Month'].astype(int)
        self.day = data['Day'].astype(int)
        self.hour = data['Hour'].astype(int)
        self.minute = data['Minute'].astype(int)
        self.day_type = data['Day Type'].astype(int)
        timestamps = pd.DatetimeIndex(pd.to_datetime({
            'year': self.year.astype(int), 'month': self.month, 'day': self.day,
            'hour': self.hour, 'minute': self.minute}))
        days_in_year = np.where(timestamps.is_leap_year, 366.0, 365.0)
        annual_phase = (timestamps.dayofyear.to_numpy(dtype=float) - 1.0
                        + timestamps.hour.to_numpy(dtype=float) / 24.0
                        + timestamps.minute.to_numpy(dtype=float) / 1440.0) / days_in_year
        self.annual_phase_sin = pd.Series(np.sin(2.0 * np.pi * annual_phase), dtype=np.float64)
        self.annual_phase_cos = pd.Series(np.cos(2.0 * np.pi * annual_phase), dtype=np.float64)
        elevation, azimuth = sun_position(timestamps, **site)
        self.sun_elevation, self.sun_azimuth = pd.Series(elevation), pd.Series(azimuth)
        self.day_of_year = pd.Series(timestamps.dayofyear)
        self.extraterrestrial = pd.Series(extraterrestrial_irradiance(timestamps.dayofyear))
        self.solar_radiation = data['Downwelling Global Solar [W/m2]'].astype(np.float64)
        self.outdoor_temperature = data['Outdoor Drybulb Temperature [C]'].astype(np.float64)
        self.base_load = data['Equipment Electric Power [kW]'].astype(np.float64)
        self.electrical_price = data['Electricity Pricing [$/kWh]'].astype(np.float64) * 100  # cents
        self.occupancy = data['Occupancy [-]'].astype(int)
        self.target_temperature = data['Target Temperature [C]'].astype(np.float64)
        self.laundry_demand = data['Laundry Demand [-]'].astype(int)
        self.laundry_allowed_waiting_time = data['Laundry Allowed Waiting Time [min]'].astype(np.float64)
        self.hot_water_draw = data['Hot Water Draw [L]'].astype(np.float64)  # litres per interval
        self.length = len(data)

    @staticmethod
    def _split(window: pd.DataFrame, intervals: int, minutes_per_time_step: int, mode: str,
               split: dict) -> tuple[pd.DataFrame, list[tuple[int, int]] | None]:
        steps_per_day = MINUTES_PER_DAY // minutes_per_time_step
        n_edge = int(split['edge_validation_days']) * steps_per_day
        n_test = int(split['test_days']) * steps_per_day
        n_train = intervals - 2 * n_edge - n_test
        if n_edge <= 0 or n_test <= 0 or n_train <= 0:
            raise ValueError(f'split {split} does not fit a window of {intervals} steps')
        if mode == 'train':
            return window.iloc[n_edge:n_edge + n_train + 1], None
        if mode == 'val':
            early = window.iloc[:n_edge + 1]
            late = window.iloc[n_edge + n_train:2 * n_edge + n_train + 1]
            return pd.concat((early, late)), [(0, n_edge), (n_edge + 1, 2 * n_edge + 1)]
        test_start = 2 * n_edge + n_train
        return window.iloc[test_start:test_start + n_test + 1], [(0, n_test)]
