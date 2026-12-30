"""How the controllers operate the devices over the day: the quantities of Sections 6.2 to 6.4 from the test traces."""

import numpy as np
import pandas as pd

STEPS = 288                            # base steps of a day
GROUPS = [('Over 0.5 K too cool', -99, -.5), ('Within 0.5 K of target', -.5, .5), ('0.5 to 1 K too warm', .5, 1),
          ('1 to 2 K too warm', 1, 2), ('Over 2 K too warm', 2, 99)]         # temperature error in an occupied home, K
QUANTITIES = {                         # key: (decimals, meaning)
    'ewh_sun': (0, 'EWH electricity used while the PV generation exceeds the base demand, %'),
    'tank_before_peak': (1, 'tank temperature at the start of the peak-price hours, deg C'),
    'silent': (0, 'decisions that send no command, %'),
    'filtered': (0, 'retained AC and EWH commands for which the policy proposed a new one that the filter dropped, %'),
    'interval_away': (0, 'mean chosen interval while the home is unoccupied, min'),
    'interval_home': (0, 'mean chosen interval while the home is occupied, min'),
    'within_30_home': (0, 'decisions in the occupied home with an interval of at most 30 min, %'),
    **{f'power_hot_{m}': (0, f'cooling power for a given interval of {m} min, room over 2 K too warm, % of the rated power')
       for m in (5, 30, 60)},
    'commands_morning': (0, 'commands sent from 5:00 to 9:00, %'),
    'days_fewer': (0, 'test days (of 28) on which ST-MHSAC sends fewer commands')}


def percent(part, whole):
    return 100 * part / whole if whole else np.nan


def within(error, low, high):
    return (error > low) & (error <= high)


def decisions(trace):
    """One row per decision of a trace: the state in which it is taken and the chosen interval (min)."""
    rows = np.flatnonzero(trace['decision'].to_numpy() == 1)      # base step after the decision; the state is the row before
    state = trace.iloc[rows - 1].reset_index(drop=True)
    return pd.DataFrame({'occupancy': state['occupancy'], 'error': state['indoor_temperature'] - state['target_temperature'],
                         'interval': 5 * trace['interval'].to_numpy()[rows]})


def commands(trace):
    """Commands of every row that change the setting of a device, and WM starts: the daily number of commands of the tables."""
    count = (trace['WM_cycle_start'] == 1).astype(int)
    for device in ('AC', 'EWH'):
        sent = trace[trace[f'{device}_control'] == 1]             # with the command at the start of each week, which is not counted
        setting = sent.groupby('episode')[[f'{device}_state_expectation', f'{device}_power_expectation']]
        count[sent.index[(setting.diff().fillna(0) != 0).any(axis=1)]] += 1
    return count


def surplus(rows):
    """PV generation that the base demand leaves (kW). A row holds the PV power of the step before it and the base demand
    of the step after it, so the demand comes from the row before."""
    return np.clip(rows['PV_power'] - rows['base_load'].shift(fill_value=0), 0, None)


def retained_by_filter(trace):
    """The command that a device has when a decision is taken is in the row before the decision row."""
    rows, by_filter, retained = np.flatnonzero(trace['decision'].to_numpy() == 1), 0, 0
    for device in ('AC', 'EWH'):
        kept = (trace[f'{device}_command_power'].to_numpy()[rows - 1] > 0) & (trace[f'{device}_control'].to_numpy()[rows] == 0)
        retained += kept.sum()
        by_filter += (kept & (trace[f'{device}_proposed_control'].to_numpy()[rows] == 1)).sum()
    return percent(by_filter, retained)


def operation(trace) -> dict[str, float]:
    """QUANTITIES of one evaluation. Row r of a week holds the state after its base step r-1 and what happened in this
    step; row 0 is the state at the start."""
    tank, water, sun, silent = [], 0., 0., []
    for _, week in trace.groupby('episode'):
        week = week.reset_index(drop=True)
        price = week['interval_electrical_price'].to_numpy()
        peak = np.r_[False, price[1:] > price[1:].min() + 1]                   # two price levels, about 10 cent apart
        tank += list(week['EWH_temperature'].to_numpy()[np.flatnonzero(~peak[:-1] & peak[1:])])
        steps, sunny = week.iloc[1:], (surplus(week) > 0).iloc[1:]
        water, sun = water + steps['EWH_power'].sum(), sun + steps['EWH_power'][sunny].sum()
        decided = steps[steps['decision'] == 1]
        silent += list(decided[['AC_control', 'EWH_control', 'WM_control']].sum(axis=1) == 0)
    chosen = decisions(trace)
    home, away = (chosen['interval'][chosen['occupancy'] > 0], chosen['interval'][chosen['occupancy'] == 0])
    return {'ewh_sun': percent(sun, water), 'tank_before_peak': np.mean(tank), 'silent': 100 * np.mean(silent),
            'filtered': retained_by_filter(trace), 'interval_away': away.mean(), 'interval_home': home.mean(),
            'within_30_home': 100 * (home <= 30).mean()}


def hourly_commands(trace):
    """Commands in every hour of every test day, [day, hour]."""
    sent = commands(trace)[trace.groupby('episode').cumcount() > 0].to_numpy()       # without the state at the start of a week
    return sent.reshape(-1, 24, STEPS // 24).sum(axis=2)


def quantities(results) -> dict[str, str]:
    """{controller/quantity: value} for the text; means over the seeds."""
    from paper import results as tables
    folders = {key: results.folders(item) for key, item in (
        ('ours', tables.OURS), ('strongest', results.strongest), ('fixed_5', tables.FIXED[0]), ('filter', tables.HOW[2]))}
    folders['thermostat'] = [results.runs / f'{tables.HOME}-thermostat']
    text, by_hour = {}, {}
    for controller, places in folders.items():
        traces = [pd.read_csv(place / 'test_trace.csv.gz') for place in places]
        seeds = [operation(trace) for trace in traces]
        means = {key: np.nanmean([seed[key] for seed in seeds]) for key in seeds[0] if not np.isnan([seed[key] for seed in seeds]).all()}
        by_hour[controller] = np.mean([hourly_commands(trace) for trace in traces], axis=0)
        means['commands_morning'] = percent(by_hour[controller][:, 5:9].sum(), by_hour[controller].sum())
        if controller == 'ours':
            given = [pd.read_csv(place / 'test_each_interval.csv.gz') for place in places]
            hot = [table[table['temperature_error'] > 2] for table in given]
            for m in (5, 30, 60):
                column, = (c for c in given[0].columns[2:] if int(''.join(filter(str.isdigit, c))) == m)
                means[f'power_hot_{m}'] = 100 * np.nanmean([rows[column].mean() for rows in hot])
        text |= {f'{controller}/{key}': tables.number(value, QUANTITIES[key][0]) for key, value in means.items()}
    for controller in ('strongest', 'thermostat'):
        fewer = by_hour['ours'].sum(axis=1) < by_hour[controller].sum(axis=1)
        text[f'{controller}/days_fewer'] = str(int(fewer.sum()))
    return text
