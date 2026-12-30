"""Independent reconstruction of evaluation traces.

The audit rebuilds every interval of a trace (``pipeline.evaluation``) from the
household configuration and the exogenous inputs recorded in the trace, and compares
the result with the recorded states, energies, costs, rewards and reported KPIs. It
imports nothing from :mod:`hem` and uses different numerical methods where it can:
the building is solved by eigen-decomposition instead of the augmented matrix
exponential, tank losses and unserved hot water by Gauss-Legendre quadrature instead of
closed forms, the sun position from the Astronomical Almanac instead of Spencer's series,
and angles of incidence from vectors.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

DEVICES = ('AC', 'WM', 'EWH')
WATER_KWH_PER_L_K = 4.186 / 3600.0
AIR_HEAT_CAPACITY_WH_PER_M3K = 1.2 * 1006.0 / 3600.0
H_MS, R_SE = 9.1, 0.04
ALBEDO, LOWEST_SUN = 0.2, math.sin(math.radians(3.0))
NODES, WEIGHTS = np.polynomial.legendre.leggauss(24)


class AuditError(AssertionError):
    pass


class Checker:
    """Compare reconstructed and recorded arrays and keep the largest error per check."""

    def __init__(self):
        self.max_errors: dict[str, float] = {}

    def __call__(self, name: str, recorded, expected, atol: float = 1e-6) -> None:
        recorded, expected = np.asarray(recorded, dtype=float), np.asarray(expected, dtype=float)
        error = float(np.max(np.abs(recorded - expected), initial=0.0))
        self.max_errors[name] = max(self.max_errors.get(name, 0.0), error)
        if not np.allclose(recorded, expected, rtol=1e-7, atol=atol):
            raise AuditError(f'{name}: max error {error:.3g}')


def _integrate(function, length):
    """Gauss-Legendre integral of ``function(x)`` over ``[0, length]`` (vectorized rows)."""
    points = (NODES + 1.0) / 2.0
    return (function(points[None, :] * length[:, None]) @ WEIGHTS) * length / 2.0


def _clock(frame: pd.DataFrame, year: int) -> pd.DatetimeIndex:
    parts = {'month': 'month_of_year', 'day': 'day_of_month', 'hour': 'hour_of_day', 'minute': 'minute_of_hour'}
    return pd.DatetimeIndex(pd.to_datetime({'year': np.full(len(frame), year), **{
        unit: frame[name].astype(int) for unit, name in parts.items()}}))


def _sun(clock: pd.DatetimeIndex, site: dict) -> tuple[np.ndarray, np.ndarray]:
    """Elevation and azimuth in degrees (low-precision formulas of the Astronomical Almanac)."""
    utc = clock.tz_localize(site['timezone'], ambiguous=np.ones(len(clock), bool),
                            nonexistent=pd.Timedelta(hours=1)).tz_convert('UTC')
    n = utc.to_julian_date().to_numpy() - 2451545.0
    anomaly = np.radians(357.528 + 0.9856003 * n)
    longitude = np.radians(280.460 + 0.9856474 * n + 1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly))
    tilt = np.radians(23.439 - 4e-7 * n)
    ascension = np.arctan2(np.cos(tilt) * np.sin(longitude), np.cos(longitude))
    declination = np.arcsin(np.sin(tilt) * np.sin(longitude))
    sidereal = np.radians(280.46062 + 360.98564737 * n + site['longitude'])
    hour, phi = sidereal - ascension, math.radians(site['latitude'])
    east = -np.cos(declination) * np.sin(hour)
    north = np.sin(declination) * math.cos(phi) - np.cos(declination) * np.cos(hour) * math.sin(phi)
    up = np.sin(declination) * math.sin(phi) + np.cos(declination) * np.cos(hour) * math.cos(phi)
    return np.degrees(np.arcsin(up)), np.degrees(np.arctan2(east, north)) % 360.0


def _surfaces(horizontal, elevation, azimuth, extraterrestrial):
    """Function ``(tilt, facing) -> (cosine of incidence, beam, diffuse)`` of the recorded sky (Erbs et al. 1982)."""
    e, a = np.radians(elevation), np.radians(azimuth)
    sun = np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])
    up = sun[2] > LOWEST_SUN
    height = np.where(up, sun[2], 1.0)
    clearness = np.where(up, horizontal / (extraterrestrial * height), 0.0)
    share = np.select([~up, clearness <= 0.22, clearness <= 0.80],
                      [1.0, 1 - 0.09 * clearness, np.polyval([12.336, -16.638, 4.388, -0.1604, 0.9511], clearness)], 0.165)
    diffuse = share * horizontal
    beam = np.where(up, np.minimum((horizontal - diffuse) / height, extraterrestrial), 0.0)

    def surface(tilt: float, facing: float):
        t, f = math.radians(tilt), math.radians(facing)
        normal = np.array([math.sin(t) * math.sin(f), math.sin(t) * math.cos(f), math.cos(t)])
        return np.maximum(normal @ sun, 0.0), beam, diffuse
    return surface


def _building_step(config: dict, hours: float, indoor, mass, outdoor, air_heat_w, mass_heat_w):
    """Exact 2R2C step by eigen-decomposition around the steady state of each interval."""
    b = config['BUILDING_ATTRIBUTES']
    air_volume_capacity = AIR_HEAT_CAPACITY_WH_PER_M3K * b['volume_m3']
    c_a = b['furniture_factor'] * air_volume_capacity
    c_m = b['mass_kj_per_m2k'] * b['floor_area_m2'] / 3.6
    k_ao = air_volume_capacity * b['air_changes_per_hour'] + b['window_u_w_per_m2k'] * b['window_area_m2']
    k_mo = b['opaque_u_w_per_m2k'] * (b['envelope_area_m2'] - b['window_area_m2'])
    k_am = H_MS * b['mass_area_factor'] * b['floor_area_m2']
    k_mg = b.get('ground_u_w_per_m2k', 0.0) * b['floor_area_m2']      # its heat is part of mass_heat_w
    a = np.array([[-(k_ao + k_am) / c_a, k_am / c_a], [k_am / c_m, -(k_am + k_mo + k_mg) / c_m]])
    rates, vectors = np.linalg.eig(a)
    inverse = np.linalg.inv(vectors)
    forcing = np.stack([(k_ao * outdoor + air_heat_w) / c_a, (k_mo * outdoor + mass_heat_w) / c_m])
    steady = -np.linalg.solve(a, forcing)
    deviation = np.stack([indoor, mass]) - steady
    end = steady + vectors @ (np.exp(rates * hours)[:, None] * (inverse @ deviation))
    return end[0].real, end[1].real


def audit_episode(frame: pd.DataFrame, config: dict, reward: dict, comfort_band: float,
                  check: Checker) -> dict:
    """Audit one episode (rows in time order, reset record first); return its totals."""
    def column(name):
        return frame[name].to_numpy(dtype=float)

    def left(name):
        return column(name)[:-1]

    def right(name):
        return column(name)[1:]

    n = len(frame) - 1
    minutes = config['MINUTES_PER_TIME_STEP']
    hours = minutes / 60.0

    # Water heater -------------------------------------------------------------------
    tank = config['EWH_ATTRIBUTES']
    volume, t_in, t_amb = tank['volume_l'], tank['inlet_temperature'], tank['ambient_temperature']
    t_serv, t_max, ua, eta = (tank['service_temperature'], tank['max_temperature'],
                              tank['loss_kw_per_k'], tank['efficiency'])
    capacity = volume * WATER_KWH_PER_L_K
    draw = left('EWH_draw_l')
    check('ewh_draw', right('EWH_interval_draw_l'), draw)
    t0 = left('EWH_temperature')
    after_draw = t_in + (t0 - t_in) * np.exp(-draw / volume)
    decay = math.exp(-ua * hours / capacity)
    free_end = t_amb + (after_draw - t_amb) * decay
    slope = eta * (1 - decay) / ua
    requested = right('EWH_command_power') * (right('EWH_state') == 1)
    ewh_power = np.minimum(requested, np.clip((t_max - free_end) / slope, 0, None))
    check('ewh_power', right('EWH_power'), ewh_power)
    equilibrium = t_amb + eta * ewh_power / ua
    t_end = equilibrium + (after_draw - equilibrium) * decay
    check('ewh_temperature', right('EWH_temperature'), t_end)
    check('ewh_draw_energy', right('EWH_draw_energy'), capacity * (t0 - after_draw))
    loss = _integrate(lambda t: ua * (equilibrium[:, None] + (after_draw - equilibrium)[:, None]
                                      * np.exp(-ua * t / capacity) - t_amb), np.full(n, hours))
    check('ewh_heat_loss', right('EWH_heat_loss'), loss)
    # The outlet is warm enough until the drawn volume reaches the crossing point.
    crossing = np.clip(volume * np.log(np.maximum((t0 - t_in) / (t_serv - t_in), 1e-300)), 0, draw)
    unserved = WATER_KWH_PER_L_K * _integrate(
        lambda v: np.clip(t_serv - (t_in + (t0 - t_in)[:, None] * np.exp(-(crossing[:, None] + v) / volume)),
                          0, None), draw - crossing)
    check('ewh_unserved', right('EWH_unserved_energy'), unserved, atol=1e-8)
    required = draw * WATER_KWH_PER_L_K * (t_serv - t_in)
    check('ewh_required', right('EWH_required_energy'), required)
    hold = right('EWH_control') == 0
    check('ewh_hold_power', right('EWH_command_power')[hold], left('EWH_command_power')[hold])
    check('ewh_hold_mode', right('EWH_state')[hold], left('EWH_state')[hold])

    # Heat pump and building ---------------------------------------------------------
    ac = config['AC_ATTRIBUTES']
    ac_mode = right('AC_state')
    t_air, t_out = left('indoor_temperature'), left('outdoor_temperature')
    condensing = np.where(ac_mode == 1, t_air + ac['indoor_coil_approach'], t_out + ac['outdoor_coil_approach'])
    evaporating = np.where(ac_mode == 1, t_out - ac['outdoor_coil_approach'], t_air - ac['indoor_coil_approach'])
    useful = np.where(ac_mode == 1, condensing, evaporating) + 273.15
    lift = condensing - evaporating
    with np.errstate(divide='ignore', invalid='ignore'):
        carnot = np.where(ac_mode == 1, ac.get('heating_carnot_efficiency', ac['carnot_efficiency']), ac['carnot_efficiency'])
        cop = np.where(lift > 0, np.minimum(ac['max_cop'], carnot * useful / lift), ac['max_cop'])
    cop = np.where(ac_mode == 0, 0.0, cop)
    check('ac_cop', right('AC_cop'), cop)
    commanded = right('AC_control') == 1
    # A cooling capacity limits the executed power but not the held command.
    capacity_kw = ac.get('cooling_capacity')
    register = np.where(ac_mode == 0, 0.0, np.where(
        commanded, np.minimum(right('AC_power_expectation'), ac['nominal_power']), left('AC_command_power')))
    check('ac_command_power', right('AC_command_power'), register)
    limit = np.full(n, np.inf)
    if capacity_kw is not None:
        limit[ac_mode == -1] = capacity_kw / cop[ac_mode == -1]
    ac_power = np.where(ac_mode == 0, ac['standby_power'], np.minimum(register, limit))
    check('ac_power', right('AC_power'), ac_power)
    check('ac_hold_mode', ac_mode[~commanded], left('AC_state')[~commanded])
    ducts = ac.get('distribution_efficiency', 1.0)
    delivered = np.where(ac_mode == 1, ac.get('heating_distribution_efficiency', ducts), ducts)
    ac_heat_w = 1000 * ac_mode * ac_power * cop * delivered

    building, pv = config['BUILDING_ATTRIBUTES'], config['PV_ATTRIBUTES']
    solar = np.clip(left('solar_radiation'), 0, None)
    on_windows, on_array, front, tilt = solar, solar, building.get('front_azimuth'), pv.get('tilt')
    clock = _clock(frame, config['DATA_ATTRIBUTES']['year'])
    if front is not None or tilt is not None:
        elevation, azimuth = _sun(clock, config['DATA_ATTRIBUTES']['site'])
        check('sun_elevation', column('PV_sun_elevation'), elevation, atol=0.5)
        turn = (column('PV_sun_azimuth') - azimuth + 180.0) % 360.0 - 180.0
        check('sun_azimuth', turn * np.cos(np.radians(elevation)), np.zeros(n + 1), atol=0.5)
        surface = _surfaces(solar, left('PV_sun_elevation'), left('PV_sun_azimuth'), left('PV_extraterrestrial'))
        if front is not None:
            sides = [surface(90.0, front + turn) for turn in (0.0, 90.0, 180.0, 270.0)]
            on_windows = sides[0][2] / 2 + ALBEDO * solar / 2 + sum(
                beam * cosine * np.clip(1.1 - 0.1 / np.maximum(cosine, 0.05), 0, 1) for cosine, beam, _ in sides) / 4
        if tilt is not None:
            cosine, beam, diffuse = surface(tilt, pv['azimuth'])
            sky = math.cos(math.radians(tilt / 2)) ** 2                  # share of the sky the array sees
            on_array = beam * cosine + diffuse * sky + ALBEDO * solar * (1 - sky)
        check('window_irradiance', left('window_irradiance'), on_windows)
    window_solar = building['window_area_m2'] * building['window_shgc'] * building['window_solar_factor'] * on_windows
    ground = np.zeros(n)
    if building.get('ground_u_w_per_m2k'):
        season = 2 * math.pi * (clock.dayofyear.to_numpy()[:-1] - building['ground_coldest_day']) / 365
        ground = building['ground_temperature_mean'] - building['ground_temperature_amplitude'] * np.cos(season)
    opaque_conductance = building['opaque_u_w_per_m2k'] * (building['envelope_area_m2'] - building['window_area_m2'])
    opaque_solar = (building['opaque_solar_absorptance'] * R_SE * opaque_conductance
                    * building['opaque_solar_factor'] * solar)
    internal_w = 1000 * (building.get('appliance_gain_share', 1.0) * left('base_load') + building['occupant_gain_kw'] * left('occupancy'))
    to_air = building['solar_to_air_fraction']
    indoor, mass = _building_step(config, hours, t_air, left('building_mass_temperature'), t_out,
                                  to_air * window_solar + internal_w + ac_heat_w,
                                  (1 - to_air) * window_solar + opaque_solar
                                  + building.get('ground_u_w_per_m2k', 0.0) * building['floor_area_m2'] * ground)
    check('indoor_temperature', right('indoor_temperature'), indoor, atol=1e-6)
    check('mass_temperature', right('building_mass_temperature'), mass, atol=1e-6)

    # Washing machine queue ------------------------------------------------------------
    wm = config['WM_ATTRIBUTES']
    demand, allowance = column('laundry_demand'), column('laundry_allowed_waiting_time')
    queue = [(0, round(allowance[0]))] if demand[0] else []
    requested_tasks, served, on_time, delay_minutes = len(queue), 0, 0, 0.0
    remaining_minutes, wm_power, remaining_log, pending_log, delay_log = 0.0, [], [], [], []
    for step, started in enumerate(right('WM_cycle_start'), start=1):
        if started:
            if remaining_minutes:
                raise AuditError('a WM cycle started while another was running')
            remaining_minutes = wm['cycle_duration_minutes']
            if queue:
                arrival, allowed = queue.pop(0)
                lateness = max(0.0, (step - 1 - arrival) * minutes - allowed)
                served, on_time, delay_minutes = served + 1, on_time + int(lateness == 0), delay_minutes + lateness
        wm_power.append(wm['nominal_power'] if remaining_minutes else wm['standby_power'])
        remaining_minutes = max(0.0, remaining_minutes - minutes)
        remaining_log.append(remaining_minutes)
        if demand[step] and not demand[step - 1]:
            queue.append((step, round(allowance[step])))
            requested_tasks += 1
        pending_log.append(len(queue))
        delay_log.append(max(0.0, (step - queue[0][0]) * minutes - queue[0][1]) / minutes if queue else 0.0)
    expired = sum((n - arrival) * minutes > allowed for arrival, allowed in queue)
    check('wm_power', right('WM_power'), wm_power)
    check('wm_remaining_minutes', right('WM_remaining_cycle_minutes'), remaining_log)
    check('wm_pending', right('laundry_pending_count'), pending_log)
    check('wm_delay', right('delayed_duration'), delay_log)

    # PV ------------------------------------------------------------------------------
    rated_pv = pv['rated_irradiance_w_per_m2'] * pv['module_efficiency'] * pv['panel_area'] / 1000
    pv_power = np.where(on_array < pv['min_solar_radiation'], 0.0,
                        np.minimum(on_array * pv['module_efficiency'] * pv['panel_area'] / 1000, rated_pv)
                        * pv['performance_ratio'])
    check('pv_power', right('PV_power'), pv_power)

    # Meter, settlement and reward -----------------------------------------------------
    net = (right('AC_power') + right('EWH_state') * ewh_power + np.asarray(wm_power)
           - pv_power + left('base_load'))
    imported = np.clip(net, 0, None) * hours
    cost = imported * left('electrical_price')
    check('net_power', right('home_electrical_power'), net)
    check('import_energy', right('home_electrical_consumption'), imported)
    check('import_cost', right('home_electrical_cost'), cost)
    ewh_settlement = np.zeros(n)
    ewh_settlement[-1] = max(0.0, capacity * (t0[0] - t_end[-1])) / eta * config['EWH_SETTLEMENT_PRICE_PER_KWH']
    check('ewh_settlement', right('EWH_settlement_cost'), ewh_settlement)

    error = np.abs(indoor - right('target_temperature'))
    occupied = right('occupancy')
    commands = sum(right(f'{device}_control') for device in DEVICES)
    components = {
        'grid': -reward['GRID_WEIGHT'] * cost,
        'settlement': -reward['GRID_WEIGHT'] * ewh_settlement,
        'comfort': reward['COMFORT_WEIGHT'] * occupied
        * (np.exp(np.minimum(0.0, reward['COMFORT_TARGET_BAND_C'] - error)) - 1),
        'laundry': reward['SERVICE_WEIGHT'] * (np.exp(-np.asarray(delay_log)) - 1),
        'hot_water': -reward['HOT_WATER_WEIGHT'] * unserved,
        'availability': -reward['WATER_AVAILABILITY_WEIGHT'] * np.clip(t_serv - t_end, 0, None) * hours,
        'command': -reward['DISPATCH_WEIGHT'] * commands,
    }
    for name, values in components.items():
        check(f'reward_{name}', right(f'reward_{name}'), values, atol=1e-5)

    return {
        'return': float(sum(values.sum() for values in components.values())),
        'cost': float(cost.sum() + ewh_settlement.sum()),
        'hours': n * hours,
        'occupied': float((occupied > 0).sum()),
        'uncomfortable': float(((occupied > 0) & (np.abs(right('indoor_temperature') - right('target_temperature'))
                                                  > comfort_band)).sum()),
        'unserved': float(unserved.sum()), 'required': float(required.sum()),
        'on_time': float(on_time), 'resolved': float(served + expired),
        'served': float(served), 'requested': float(requested_tasks),
        'commands': float(commands.sum()), 'device_steps': float(n * len(DEVICES)),
    }


def audit_trace(trace: pd.DataFrame, config: dict, reward: dict, comfort_band: float,
                reported_kpis: dict) -> dict:
    """Audit every episode of ``trace`` and the KPIs reported for it."""
    check = Checker()
    episodes = [audit_episode(group.reset_index(drop=True), config, reward, comfort_band, check)
                for _, group in trace.groupby('episode', sort=True)]
    total = {key: sum(episode[key] for episode in episodes) for key in episodes[0]}
    expected = {
        'return': total['return'] / len(episodes),
        'cost_cents_per_hour': total['cost'] / total['hours'],
        'discomfort_rate': total['uncomfortable'] / total['occupied'],
        'hot_water_unserved_fraction': total['unserved'] / total['required'],
        'laundry_on_time_rate': total['on_time'] / total['resolved'] if total['resolved'] else np.nan,
        'laundry_service_rate': total['served'] / total['requested'] if total['requested'] else np.nan,
        'command_rate': total['commands'] / total['device_steps'],
    }
    for name, value in expected.items():
        if np.isfinite(value):
            check(f'kpi_{name}', reported_kpis[name], value, atol=1e-6)
    return {'status': 'passed', 'episodes': len(episodes), 'transitions': int(sum(
        len(group) - 1 for _, group in trace.groupby('episode'))), 'kpis': expected,
            'max_errors': check.max_errors}
