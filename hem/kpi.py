"""Key performance indicators of evaluation episodes.

:func:`episode_totals` reads the additive totals of one finished episode;
:func:`summarize` pools the totals of several episodes into the reported KPIs. Every
ratio is formed from pooled numerators and denominators, never as the mean of
per-episode ratios, because the denominators (occupied steps, laundry tasks, hot-water
demand, dispatches) differ between episodes.

KPIs (pooled over the episodes):

* ``return``: mean episode return; ``reward_<component>`` its mean components
* ``cost_cents_per_hour``: import cost plus terminal settlement per hour
  (``import_cost_cents_per_hour`` without the settlement)
* ``discomfort_rate``: occupied steps with |T_in - T_target| > ``comfort_band_c``
* ``hot_water_unserved_fraction``: unserved over required hot-water energy
* ``laundry_on_time_rate``: tasks started by their deadline over tasks whose outcome is
  known (started, or still pending past the deadline); ``laundry_service_rate``
  started over requested; ``laundry_mean_delay_minutes`` lateness of started tasks
* ``command_rate``: command packets over device-steps; ``<device>_command_rate``
* ``setting_change_rate``: commands that change the held setting over device-steps, the
  same rule for every interface (a resent identical command does not count; a WM start
  does); ``<device>_setting_change_rate``
* ``small_update_rate_<x>pct``: same-mode commands of the powered devices (AC, EWH)
  that change the held power by less than x % of the rating, over their commands
* ``shield_safety_rate``: commands the runtime shield forced or overwrote, and
  ``shield_filter_rate``: proposals it turned into HOLD (alias or deadband), both over
  device-steps
* energy per day: grid import and export, AC and EWH input, PV output;
  ``pv_self_consumption_rate`` share of the PV output used in the home (1 - export / PV);
  ``pv_surplus_absorption_rate`` share of the PV surplus (before water heating) taken
  up by the EWH
"""

from __future__ import annotations

import numpy as np

DEVICES = ('AC', 'WM', 'EWH')
POWERED_DEVICES = ('AC', 'EWH')
SMALL_UPDATE_THRESHOLDS = (0.01, 0.03, 0.10)


def small_update_counts(controls, modes, powers, rated_power: float,
                        thresholds=SMALL_UPDATE_THRESHOLDS) -> tuple[int, list[int]]:
    """Count commands and same-mode commands whose power change is below each threshold.

    ``controls``, ``modes`` and ``powers`` are the recorded command packets; entry 0 is
    the command applied at reset, which initializes the held register. Changes are
    measured against the held register, not the executed power.
    """
    held_mode, held_power = int(modes[0]), float(powers[0])
    dispatches, small = 0, [0] * len(thresholds)
    for control, mode, power in zip(controls[1:], modes[1:], powers[1:]):
        if not control:
            continue
        dispatches += 1
        if int(mode) == held_mode:
            change = abs(float(power) - held_power) / rated_power
            small = [count + int(change < threshold) for count, threshold in zip(small, thresholds)]
        held_mode, held_power = int(mode), float(power)
    return dispatches, small


def setting_changes(controls, modes, powers) -> int:
    """Count commands whose mode or power differs from the held register (entry 0: reset)."""
    held_mode, held_power = int(modes[0]), float(powers[0])
    changes = 0
    for control, mode, power in zip(controls[1:], modes[1:], powers[1:]):
        if not control:
            continue
        changes += int(int(mode) != held_mode or float(power) != held_power)
        held_mode, held_power = int(mode), float(power)
    return changes


def episode_totals(env) -> dict[str, float]:
    """Additive totals of the episode that ``env`` (a ``HouseholdEnv``) has just finished."""
    hem = env.hem_env
    buffer = env.state

    def steps(name: str) -> np.ndarray:  # the transitions, without the reset record
        return np.asarray(buffer[f'{name}_history'][1:], dtype=float)

    def initial(name: str) -> float:
        return float(buffer[f'{name}_history'][0])

    hours = hem.MINUTES_PER_TIME_STEP / 60.0
    n_steps = len(steps('home_electrical_power'))
    band = float(hem.config['KPI_ATTRIBUTES']['comfort_band_c'])
    occupied = steps('occupancy') > 0
    error = steps('indoor_temperature') - steps('target_temperature')
    net_power = steps('home_electrical_power')
    totals = {
        'episodes': 1.0,
        'steps': float(n_steps),
        'hours': n_steps * hours,
        'return': float(sum(sum(values) for values in env.reward_history.values())),
        **{f'reward_{name}': float(sum(values)) for name, values in env.reward_history.items()},
        'import_cost': float(steps('home_electrical_cost').sum()),
        'settlement_cost': float(steps('EWH_settlement_cost').sum()),
        'grid_import_kwh': float(np.clip(net_power, 0, None).sum() * hours),
        'grid_export_kwh': float(np.clip(-net_power, 0, None).sum() * hours),
        'occupied_steps': float(occupied.sum()),
        'discomfort_steps': float((occupied & (np.abs(error) > band)).sum()),
        'hot_water_unserved_kwh': float(steps('EWH_unserved_energy').sum()),
        'hot_water_required_kwh': float(steps('EWH_required_energy').sum()),
        'AC_energy_kwh': float(steps('AC_power').sum() * hours),
        'EWH_energy_kwh': float(steps('EWH_power').sum() * hours),
        'PV_energy_kwh': float(steps('PV_power').sum() * hours),
        'EWH_temperature_change': float(buffer['EWH_temperature_history'][-1] - initial('EWH_temperature')),
    }
    # PV surplus before water heating, and the part the EWH takes up in the same interval.
    surplus = np.clip(-steps('home_no_ewh_electrical_power'), 0, None)
    heating = np.where(steps('EWH_state') > 0, steps('EWH_power'), 0.0)
    totals['pv_surplus_kwh'] = float(surplus.sum() * hours)
    totals['pv_surplus_absorbed_kwh'] = float(np.minimum(surplus, heating).sum() * hours)

    laundry = hem.AMI.laundry_tracker
    totals.update(laundry_requested=float(laundry.total_count),
                  laundry_served=float(laundry.served_count),
                  laundry_resolved=float(laundry.resolved_count),
                  laundry_on_time=float(laundry.on_time_count),
                  laundry_delay_minutes=laundry.delay_sum)

    rated = {'AC': hem.AC.nominal_power, 'EWH': hem.EWH.nominal_power}
    totals['powered_commands'] = 0.0
    for index, _ in enumerate(SMALL_UPDATE_THRESHOLDS):
        totals[f'small_updates_{index}'] = 0.0
    for device in DEVICES:
        totals[f'{device}_commands'] = float(steps(f'{device}_control').sum())
        if device == 'WM':
            totals['WM_setting_changes'] = float(steps('WM_cycle_start').sum())
        else:
            totals[f'{device}_setting_changes'] = float(setting_changes(*[
                buffer[f'{device}_{key}_history'] for key in ('control', 'state_expectation', 'power_expectation')]))
        stats = env.shield.stats[device]
        totals[f'{device}_shield_safety'] = float(stats['forced_dispatch'] + stats['overwrite'])
        totals[f'{device}_shield_filter'] = float(stats['alias_hold'] + stats['deadband_hold'])
        if device in POWERED_DEVICES:
            history = [buffer[f'{device}_{key}_history']
                       for key in ('control', 'state_expectation', 'power_expectation')]
            dispatches, small = small_update_counts(*history, rated_power=rated[device])
            totals['powered_commands'] += dispatches
            for index, count in enumerate(small):
                totals[f'small_updates_{index}'] += count
    return totals


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else float('nan')


def ac_starts_per_day(trace, minutes_per_time_step: int) -> float:
    """How often the AC starts, from a trace: base steps in which it begins to cool or heat, from off or from the opposite mode."""
    before = trace.groupby('episode')['AC_state'].shift()          # none in the first row, the state at the start of the week
    starts = before.notna() & (trace['AC_state'] != 0) & (trace['AC_state'] != before)
    return float(24 * 60 / minutes_per_time_step * starts.sum() / before.notna().sum())


def summarize(episodes: list[dict]) -> dict[str, float]:
    """Pool the totals of several episodes into the reported KPIs."""
    if not episodes:
        raise ValueError('no episodes to summarize')
    total = {key: float(sum(episode[key] for episode in episodes)) for key in episodes[0]}
    n, hours, days = total['episodes'], total['hours'], total['hours'] / 24.0
    device_steps = total['steps'] * len(DEVICES)
    kpis = {
        'return': total['return'] / n,
        **{key: value / n for key, value in total.items() if key.startswith('reward_')},
        'cost_cents_per_hour': (total['import_cost'] + total['settlement_cost']) / hours,
        'import_cost_cents_per_hour': total['import_cost'] / hours,
        'discomfort_rate': _ratio(total['discomfort_steps'], total['occupied_steps']),
        'hot_water_unserved_fraction': _ratio(total['hot_water_unserved_kwh'], total['hot_water_required_kwh']),
        'laundry_on_time_rate': _ratio(total['laundry_on_time'], total['laundry_resolved']),
        'laundry_service_rate': _ratio(total['laundry_served'], total['laundry_requested']),
        'laundry_mean_delay_minutes': _ratio(total['laundry_delay_minutes'], total['laundry_served']),
        'command_rate': sum(total[f'{device}_commands'] for device in DEVICES) / device_steps,
        **{f'{device}_command_rate': total[f'{device}_commands'] / total['steps'] for device in DEVICES},
        'setting_change_rate': sum(total[f'{device}_setting_changes'] for device in DEVICES) / device_steps,
        **{f'{device}_setting_change_rate': total[f'{device}_setting_changes'] / total['steps'] for device in DEVICES},
        **{f'small_update_rate_{round(threshold * 100)}pct':
           _ratio(total[f'small_updates_{index}'], total['powered_commands'])
           for index, threshold in enumerate(SMALL_UPDATE_THRESHOLDS)},
        'shield_safety_rate': sum(total[f'{d}_shield_safety'] for d in DEVICES) / device_steps,
        'shield_filter_rate': sum(total[f'{d}_shield_filter'] for d in DEVICES) / device_steps,
        'grid_import_kwh_per_day': total['grid_import_kwh'] / days,
        'grid_export_kwh_per_day': total['grid_export_kwh'] / days,
        'AC_energy_kwh_per_day': total['AC_energy_kwh'] / days,
        'EWH_energy_kwh_per_day': total['EWH_energy_kwh'] / days,
        'PV_energy_kwh_per_day': total['PV_energy_kwh'] / days,
        'pv_self_consumption_rate': 1.0 - _ratio(total['grid_export_kwh'], total['PV_energy_kwh']),
        'pv_surplus_absorption_rate': _ratio(total['pv_surplus_absorbed_kwh'], total['pv_surplus_kwh']),
        'EWH_temperature_change': total['EWH_temperature_change'] / n,
    }
    return kpis
