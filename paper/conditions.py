"""Table 8 and the numbers around it: where ST-MHSAC is better, the calls that the interface of the AC receives, and how far the
training curves have flattened.

A base step belongs to the condition that holds in it. Warm days are the 14 of the 28 test days with the highest maximum
outdoor temperature; PV surplus: PV generation above the base demand. The values are contributions to an average day, so the
two rows of a pair add up to the last row. A call is one reading of the AC, taken at every decision, or one command sent to it.
"""

import json

import numpy as np
import pandas as pd

DAYS, STEPS, LIMIT = 28, 288, 200      # test days, base steps of a day, calls that a manufacturer's portal allows per user and day
REWARDS = ['reward_grid', 'reward_comfort', 'reward_laundry', 'reward_hot_water', 'reward_command', 'reward_settlement']
CONDITIONS = {'warm': 'Warm days', 'mild': 'Mild days', 'home': 'Someone at home', 'away': 'Nobody at home', 'peak': 'Peak price',
              'off_peak': 'Off-peak price', 'surplus': 'PV surplus', 'no_surplus': 'No PV surplus', 'all': 'All'}
QUANTITIES = {                         # key: (decimals, meaning)
    'share': (0, 'share of the time, %'), 'calls': (0, 'calls of the AC interface per day'),
    'calls_within': (0, f'test days with at most {LIMIT} calls of the AC interface, %'),
    'late_gain_percent': (1, 'gain of the mean validation return from the second-to-last to the last 500,000 base steps, %'),
    **{f'Nc_{k}': (0, f'commands per day, {name}') for k, name in (('ours', 'ST-MHSAC'), ('strongest', 'strongest baseline'), ('thermostat', 'thermostat'))},
    **{k: (1, f'return per day, ST-MHSAC minus the {name}') for k, name in (('strongest', 'strongest baseline'), ('thermostat', 'on/off thermostat'))}}


def steps(folder):
    """One row per base step of the test weeks with its reward, its commands, and the conditions that held in it."""
    trace, parts = pd.read_csv(folder / 'test_trace.csv.gz'), []
    for episode, week in trace.groupby('episode'):
        week = week.reset_index(drop=True)
        price = week['interval_electrical_price'].to_numpy()
        parts.append(pd.DataFrame({
            'return': week[REWARDS].sum(axis=1), 'commands': week[['AC_control', 'EWH_control', 'WM_control']].sum(axis=1),
            'calls': week['decision'] + week['AC_control'], 'outdoor': week['outdoor_temperature'],
            # occupancy and base demand of a row hold for the step that starts there, power and price for the one that ends there
            'home': week['occupancy'].shift() > 0, 'surplus': week['PV_power'] > week['base_load'].shift(),
            'peak': np.r_[False, price[1:] > price[1:].min() + 1], 'day': 7 * episode + (np.arange(len(week)) - 1) // STEPS}).iloc[1:])
    return pd.concat(parts, ignore_index=True)


def conditions(results) -> tuple[list[str], dict[str, str]]:
    """Rows of Table 8 and the numbers of the text by name."""
    from paper.results import HOME, OURS, compare, number
    groups = {name: [steps(folder) for folder in results.folders(item)] for name, item in (('ours', OURS), ('strongest', results.strongest))}
    groups['thermostat'] = [steps(results.runs / f'{HOME}-thermostat')]
    first = groups['ours'][0]
    warm = first['day'].isin(first.groupby('day')['outdoor'].max().sort_values().index[DAYS // 2:])
    held = {'warm': warm, 'mild': ~warm, 'home': first['home'], 'away': ~first['home'], 'peak': first['peak'], 'off_peak': ~first['peak'],
            'surplus': first['surplus'], 'no_surplus': ~first['surplus'], 'all': pd.Series(True, first.index)}
    rows, text = [], {}
    for key, label in CONDITIONS.items():
        found = {name: {q: np.array([run.loc[held[key], q].sum() / DAYS for run in group]) for q in ('return', 'commands')}
                 for name, group in groups.items()}
        cells = [number(100 * held[key].mean())]
        text[f'conditions/{key}/share'] = cells[0]
        for other in ('strongest', 'thermostat'):
            test = compare(found['ours']['return'], found[other]['return'])
            text[f'conditions/{key}/{other}'] = number(test['difference'], 1)
            cells.append(rf"{number(test['difference'], 1)}\,$\pm$\,{(test['high'] - test['low']) / 2:.1f}")
        for name, group in found.items():
            text[f'conditions/{key}/Nc_{name}'] = number(group['commands'].mean())
            cells.append(text[f'conditions/{key}/Nc_{name}'])
        rows += [r'\midrule'] if key == 'all' else [r'\addlinespace[2pt]'] if key in ('home', 'peak', 'surplus') else []
        rows.append(' & '.join([label, *cells]) + r' \\')
    for name in ('ours', 'strongest'):
        calls = np.array([run.groupby('day')['calls'].sum() for run in groups[name]])
        text |= {f'{name}/calls': number(calls.mean()), f'{name}/calls_within': number(100 * (calls <= LIMIT).mean())}
    # validations every 25,000 base steps; the last entry of a record is the selected policy
    returns = np.mean([json.loads((folder / 'validation.json').read_text())['returns'][:-1] for folder in results.folders(OURS)], axis=0)
    *_, before, last = returns.reshape(6, -1).mean(axis=1)
    text['ours/late_gain_percent'] = number(100 * (last - before) / -before, 1)
    return rows, text
