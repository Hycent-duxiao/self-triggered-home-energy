"""Tables 6 to 8 and every number of the text, from the stored runs.

    python -m paper.results [--runs runs] [--out paper/results]

Input, one folder per run (``python unpack.py`` puts them in runs/):
* learned controllers         <home>-<method>[-d<delta>]-s<seed>/{run,validation,test_metrics}.json
* controllers without learning <home>-<controller>/{val_metrics,test_metrics}.json
* test traces of the controllers whose operation the text describes (paper/operation.py, paper/conditions.py)

Output:
* overall.tex, variants.tex, conditions.tex   rows of Tables 6 to 8 as they stand in the paper
* RESULTS.md                  these tables and the results of the other four homes
* tests.csv                   every comparison: difference, 95 % interval, raw and corrected p-value
* NUMBERS.md                  every number quoted in the text, by section

Statistics: mean and 95 % confidence interval over the seeds; Welch's t-test between two learned controllers, a
one-sample t-test against a deterministic one, a paired t-test for the intervals in random order; Holm's correction
within each research question, separately for the return, the return without the command cost and the number of commands.
RQ5, the weight of the command cost, compares ST-MHSAC and the strongest baseline trained with the same weight.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from pipeline.config import ROOT, RUNS, resolve
from pipeline.study import select

HOME, OTHER_HOMES = 'home1', ('home2', 'home3', 'home4', 'home5')
SEEDS, HOME_SEEDS = tuple(range(10)), tuple(range(5))      # of the main home, of the other homes
D = 0.03
PER_DAY = 288   # base steps

# (key, label, method, delta); a delta of None is the default of the method
OURS = ('ours', 'ST-MHSAC', 'st_mhsac', D)
BASELINES = [
    ('every_step', 'Every-step SAC', 'every_step_sac', None),
    ('trigger', 'Trigger SAC', 'trigger_sac', None),
    ('trigger_db', 'Trigger SAC, DB', 'trigger_sac', D),
    ('taac', 'TAAC-HEM', 'taac', None),
    ('taac_db', 'TAAC-HEM, DB', 'taac', D),
    ('hybrid', 'Hybrid SAC-36', 'hybrid_sac', None),
    ('hybrid_db', 'Hybrid SAC-36, DB', 'hybrid_sac', D),
    ('da_ac', 'DA-AC-36', 'da_ac', None),
    ('da_ac_db', 'DA-AC-36, DB', 'da_ac', D)]
CONTROLS = [('fixed_interval', '15 min', '_15min'),          # the strongest baseline with one setting changed
            ('more_updates', r'$4\times$ updates', '_each_step')]
REFERENCES = [('thermostat', 'On/off thermostat'), ('mpc', 'MPC'), ('foresight', 'MPC, perfect forecasts')]
FIXED = [(f'fixed_{m}', f'Fixed {m} min', f'fixed_{m}', None) for m in (5, 15, 30, 60)]
WHEN = FIXED + [
    ('independent', 'Interval-independent commands', 'independent_commands', None),
    ('no_cost', r'No decision cost ($c_{\rm d}=0$)', 'no_decision_cost', None),
    ('unweighted', r'Unweighted entropy ($w\equiv1$)', 'unweighted_entropy', None),
    ('equal_entropy', r'Equal entropy weight ($w\equiv\bar{w}$)', 'equal_entropy', None)]
SHUFFLED = ('shuffled', 'Chosen intervals in random order')  # another evaluation of `ours`, not trained
HOW = [
    ('no_retention', 'No retention', 'no_retention', None),
    ('no_retention_15', 'Fixed 15 min, no retention', 'fixed_15_no_retention', None),
    ('filter', 'Propose-then-filter', 'propose_then_filter', None),
    ('delta_0', r'No deadband ($\delta=0$)', 'st_mhsac', 0.0),
    ('delta_10', r'Wider deadband ($\delta=0.10$)', 'st_mhsac', 0.10)]
WEIGHTS = (0.025, 0.05, 0.1, 0.2, 0.4)                       # of the command cost; 0.1 in every other run
WITHIN = {'retention_15': ('fixed_15', 'no_retention_15')}   # comparison between two variants, the first minus the second
TESTED = ('return', 'no_command', 'Nc')
QUESTIONS = ('RQ1', 'RQ2', 'RQ3', 'RQ5', 'RQ6')              # RQ4 is descriptive

# Columns of the tables and measures of the text: key: (decimals, meaning)
MEASURES = {
    'return': (0, 'test return'), 'score': (0, 'score (0: on/off thermostat, 100: MPC)'),
    'cost': (1, 'electricity cost, cent/h'), 'fPV': (1, 'PV generation used in the home, %'),
    'fA': (1, 'occupied time with discomfort, %'), 'fH': (1, 'missing heat for hot water, %'),
    'fW': (1, 'laundry started on time, %'), 'Nc': (0, 'commands per day'), 'Nd': (0, 'decisions per day'),
    'starts': (1, 'AC starts per day'), 'r_elec': (0, 'electricity part of the return'),
    'r_comfort': (0, 'comfort part of the return'), 'r_water': (0, 'hot-water part of the return'),
    'r_wm': (0, 'laundry part of the return'), 'r_cmd': (0, 'command part of the return'),
    'no_command': (0, 'return without the command cost'), 'fsmall': (1, 'small adjustments, % of the AC and EWH commands')}
WEIGHTED = ('return', 'no_command', 'Nc', 'Nd', 'cost', 'fPV', 'fA', 'fH', 'fW', 'starts')
OVERALL = ('return', 'score', 'cost', 'fPV', 'fA', 'fH', 'fW', 'Nc', 'Nd', 'starts')
VARIANTS = ('return', 'r_elec', 'r_comfort', 'r_water', 'r_wm', 'r_cmd', 'Nc', 'Nd', 'fsmall')

# Numbers quoted in the text: controller/measure, or question/measure/comparison/quantity for a test
QUOTED = {
    'Abstract': 'thermostat/cost_saved strongest/Nc_saved strongest/Nd_saved',
    '1 Introduction': 'equal_entropy/Nd_saved ours/Nd retention_15/Nc_saved filter/fsmall ours/fsmall',
    '6.1 Overall comparison': (
        'ours/return strongest/return RQ1/return/strongest/size RQ1/return/strongest/low '
        'RQ1/return/strongest/high RQ1/return/strongest/p ours/Nc strongest/Nc baselines/Nc_min baselines/Nc_max '
        'ours/Nd RQ1/no_command/strongest/size RQ1/no_command/strongest/p ours/calls ours/calls_within '
        'strongest/calls thermostat/cost_saved thermostat/Nc_saved RQ1/return/thermostat/size '
        'RQ1/return/thermostat/p ours/fPV thermostat/fPV ours/starts thermostat/starts thermostat/fA ours/fA '
        'thermostat/fH ours/fH ours/fW ours/score RQ1/return/control/fixed_interval/size '
        'RQ1/return/control/fixed_interval/p RQ1/return/control/more_updates/size '
        'RQ1/return/control/more_updates/p control/fixed_interval/Nc control/more_updates/Nc'),
    '6.2 Choosing the interval': (
        'RQ2/return/fixed_5/size RQ2/return/fixed_5/p fixed_5/silent best_fixed/minutes ours/interval '
        'ours/interval_away ours/interval_home RQ2/return/shuffled/size RQ2/return/shuffled/p ours/power_hot_5 '
        'ours/power_hot_60 ours/power_hot_30 ours/within_30_home equal_entropy/Nd ours/Nd equal_entropy/Nd_saved '
        'RQ2/return/unweighted/size RQ2/return/unweighted/p'),
    '6.3 Learning retention directly': (
        'no_retention_15/Nc fixed_15/Nc retention_15/Nc_saved RQ3/Nc/retention_15/p no_retention/Nc ours/Nc '
        'no_retention/Nc_saved RQ3/Nc/no_retention/p no_retention_15/fsmall no_retention/fsmall filter/fsmall '
        'ours/fsmall filter/filtered'),
    '6.4 Operation and conditions': (
        'ours/ewh_sun thermostat/ewh_sun ours/tank_before_peak thermostat/tank_before_peak ours/silent '
        'strongest/days_fewer thermostat/days_fewer conditions/home/Nc_strongest conditions/surplus/thermostat '
        'conditions/all/thermostat conditions/peak/thermostat conditions/peak/share'),
    '6.5 Weight of the command cost': (
        'weights/Nc_saved_min weights/Nc_saved_max RQ5/return/0.4/p RQ5/return/0.1/p weight_0.4/strongest/Nc '
        'weight_0.4/strongest/no_command weight_0.025/strongest/no_command weight_0.025/ours/Nc '
        'weight_0.05/ours/Nc weight_0.2/ours/Nc weight_0.4/ours/Nc weight_0.025/ours/no_command '
        'weight_0.4/ours/no_command'),
    '6.6 Other homes': (
        'homes/strongest/Nc_saved_min homes/strongest/Nc_saved_max homes/thermostat/cost_saved_min '
        'homes/thermostat/cost_saved_max best_fixed/minutes'),
    'Appendix': 'ours/late_gain_percent'}


# ---------------------------------------------------------------- reading
def read(path: Path):
    return json.loads(Path(path).read_text())


def measures(metrics: dict) -> dict[str, float]:
    """Quantities of the paper (Section 5.4) from one evaluation. A share of nothing is undefined (nan)."""
    k = {key: np.nan if value is None else value for key, value in metrics['kpis'].items()}
    return {
        'return': k['return'], 'r_elec': k['reward_grid'] + k['reward_settlement'], 'r_comfort': k['reward_comfort'],
        'r_water': k['reward_hot_water'], 'r_wm': k['reward_laundry'], 'r_cmd': k['reward_command'],
        'no_command': k['return'] - k['reward_command'], 'cost': k['cost_cents_per_hour'],
        'fPV': 100 * k['pv_self_consumption_rate'], 'fA': 100 * k['discomfort_rate'],
        'fH': 100 * k['hot_water_unserved_fraction'], 'fW': 100 * k['laundry_on_time_rate'],
        'Nc': 3 * PER_DAY * k['setting_change_rate'], 'Nd': PER_DAY * metrics['decision_rate'],
        'starts': metrics.get('ac_starts_per_day', np.nan), 'fsmall': 100 * k['small_update_rate_10pct']}


class Results:
    """The stored runs; every run is checked against the configuration files when it is read."""

    def __init__(self, runs: Path = RUNS):
        self.runs = Path(runs)
        self.strongest = self._selected('strongest_baseline', BASELINES)
        self.best_fixed = self._selected('best_fixed_interval', FIXED)

    def _selected(self, name, options):
        """The configuration that the validation weeks select (pipeline/study.py)."""
        found = select(name, runs=self.runs)
        if found is None:
            raise FileNotFoundError(f'{self.runs}: the runs are not complete; run "python unpack.py" first')
        return next(o for o in options if o[2:] == (found['method'], found['delta']))

    def folders(self, item, home=HOME, seeds=SEEDS) -> list[Path]:
        return [self.runs / resolve(item[2], seed, item[3], household=home)['run_id'] for seed in seeds]

    def learned(self, item, home=HOME, seeds=SEEDS, metrics='test_metrics') -> dict[str, np.ndarray]:
        """Measures of every seed as arrays."""
        rows = []
        for seed, folder in zip(seeds, self.folders(item, home, seeds)):
            run, test = resolve(item[2], seed, item[3], household=home), read(folder / f'{metrics}.json')
            if read(folder / 'run.json') != run or test['weeks'] != run['environment']['weeks']['test']:
                raise ValueError(f'{folder.name}: other settings than in configs/')
            if test['audit']['status'] != 'passed':
                raise ValueError(f'{folder.name}: the audit of the evaluation did not pass')
            rows.append(measures(test))
        return {key: np.array([row[key] for row in rows]) for key in rows[0]}

    def reference(self, name, home=HOME) -> dict[str, np.ndarray]:
        return {key: np.array([value]) for key, value in measures(read(self.runs / f'{home}-{name}/test_metrics.json')).items()}

    def with_score(self, group, home=HOME):
        low, high = (self.reference(name, home)['return'] for name in ('thermostat', 'mpc'))
        return {**group, 'score': 100 * (group['return'] - low) / (high - low)}

    def main_home(self) -> dict[str, dict]:
        """Every controller of the main home."""
        base = self.strongest
        controls = {f'control/{key}': (key, label, base[2] + suffix, base[3]) for key, label, suffix in CONTROLS}
        found = {item[0]: self.learned(item) for item in (OURS, *BASELINES, *WHEN, *HOW)}
        found |= {key: self.learned(item) for key, item in controls.items()}
        found |= {key: self.reference(key) for key, _ in REFERENCES}
        found['shuffled'] = self.learned(OURS, metrics='test_shuffled_metrics')
        return {key: self.with_score(group) for key, group in found.items()}

    def other_homes(self) -> dict[str, dict[str, dict]]:
        chosen = {'ours': OURS, 'strongest': self.strongest, 'fixed': self.best_fixed}
        return {home: {key: self.with_score(group, home) for key, group in (
            *((key, self.learned(item, home, HOME_SEEDS)) for key, item in chosen.items()),
            *((key, self.reference(key, home)) for key in ('thermostat', 'mpc')))} for home in OTHER_HOMES}


    def other_weights(self) -> dict[str, dict[str, dict]]:
        """{weight of the command cost: {controller: measures}}, seeds 0 to 4; the return contains the cost with this weight."""
        return {f'{w:g}': {key: self.learned((*item[:2], item[2] + ('' if w == 0.1 else f'_command_{w:g}'), item[3]), seeds=HOME_SEEDS)
                           for key, item in (('ours', OURS), ('strongest', self.strongest))} for w in WEIGHTS}


# ---------------------------------------------------------------- statistics
def half_width(x):
    return stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def compare(a, b, paired=False) -> dict[str, float]:
    """a minus b: difference, 95 % interval, two-sided p. b with one value is a deterministic controller."""
    if paired or len(b) == 1:
        test = stats.ttest_1samp(a - b, 0)
    else:
        test = stats.ttest_ind(a, b, equal_var=False)
    low, high = test.confidence_interval(.95)
    return {'difference': float(a.mean() - b.mean()), 'low': float(low), 'high': float(high), 'p': float(test.pvalue)}


def holm(tests) -> None:
    """Add the corrected p-value to every comparison of one family."""
    order, floor = sorted(tests, key=lambda t: t['p']), 0.0
    for rank, test in enumerate(order):
        floor = max(floor, min(1.0, (len(order) - rank) * test['p']))
        test['p_corrected'] = floor


def comparisons(found: dict, homes: dict, weights: dict) -> dict[tuple[str, str], dict[str, dict]]:
    """{(research question, measure): {compared controller: ST-MHSAC minus this controller}}"""
    families = {'RQ1': [*(b[0] for b in BASELINES), *(f'control/{c[0]}' for c in CONTROLS), *(r[0] for r in REFERENCES)],
                'RQ2': [*(v[0] for v in WHEN), 'shuffled'], 'RQ3': [v[0] for v in HOW]}
    tests = {}
    for measure in TESTED:
        for question, keys in families.items():
            tests[question, measure] = {key: compare(found['ours'][measure], found[key][measure], key == 'shuffled')
                                        for key in keys}
        tests['RQ3', measure] |= {key: compare(found[a][measure], found[b][measure]) for key, (a, b) in WITHIN.items()}
        tests['RQ5', measure] = {w: compare(group['ours'][measure], group['strongest'][measure]) for w, group in weights.items()}
        tests['RQ6', measure] = {f'{home}/{key}': compare(group['ours'][measure], group[key][measure])
                                 for home, group in homes.items() for key in ('strongest', 'fixed', 'thermostat', 'mpc')}
        for question in QUESTIONS:
            holm(tests[question, measure].values())
    return tests


# ---------------------------------------------------------------- writing
def number(x, digits=0) -> str:
    text = f'{x:.{digits}f}'
    if float(text) == 0:
        text = text.lstrip('-')
    return text.replace('-', '$-$')


def row(label, group, keys, tests=None, key=None, count=False, difference=False) -> str:
    """One row of a table. `*`: significantly worse than ST-MHSAC, `+`: better (return, commands). `difference`: a column
    after the return with the return of ST-MHSAC minus this one and its 95 % interval."""
    cells = [label] + ([str(len(group['return']))] if count else [])
    for name in keys:
        x = group[name][~np.isnan(group[name])]
        text = number(x.mean(), MEASURES[name][0]) if len(x) else '--'
        if name == 'return' and len(x) > 1:
            text += rf'\,$\pm$\,{half_width(x):.0f}'
        if tests and name in TESTED and (test := tests[name][key])['p_corrected'] < .05:
            text += r'\rlap{$^{*}$}' if (test['difference'] > 0) == (name != 'Nc') else r'\rlap{$^{+}$}'
        cells.append(text)
        if name == 'return' and difference:
            cells.append('{} [{}, {}]'.format(*(number(tests[name][key][q]) for q in ('difference', 'low', 'high'))) if tests else '--')
    return ' & '.join(cells) + r' \\'


def heading(text, columns) -> str:
    return rf'\addlinespace[2pt]\multicolumn{{{columns}}}{{@{{}}l}}{{\textit{{{text}}}}}\\'


def plain(line: str) -> str:
    """A LaTeX table row or label as Markdown."""
    for old, new in ((r'\addlinespace[2pt]', ''), (r'\rlap{$^{*}$}', r'\*'), (r'\rlap{$^{+}$}', '+'), (r'\,$\pm$\,', ' ± '),
                     ('$-$', '−'), (r'$4\times$', '4×'), (r'$c_{\rm d}=0$', 'c_d = 0'), (r'$w\equiv1$', 'w = 1'),
                     (r'$w\equiv\bar{w}$', 'w = mean w'), (r'$\delta=0$', 'δ = 0'), (r'$\delta=0.10$', 'δ = 0.10'),
                     (r'\method{}', 'ST-MHSAC'), (r' \\', ''), (r'\\', '')):
        line = line.replace(old, new)
    if line.startswith(r'\multicolumn'):
        return f'*{line.split("textit{")[1].rstrip("}")}*'
    return line


def markdown(lines, columns) -> list[str]:
    table = ['| ' + ' | '.join(columns) + ' |', '|' + ' --- |' * len(columns)]
    for line in lines:
        cells = plain(line).split(' & ')
        table.append('| ' + ' | '.join(cells + [''] * (len(columns) - len(cells))) + ' |')
    return table


def values(results: Results, found: dict, homes: dict, weights: dict, tests: dict) -> dict[str, str]:
    """All numbers by name; the text quotes those of QUOTED."""
    groups = {**found, 'strongest': found[results.strongest[0]], 'best_fixed': found[results.best_fixed[0]],
              **{f'{home}/{key}': group for home, those in homes.items() for key, group in those.items()}}
    means = {name: {key: np.nanmean(x) for key, x in group.items() if not np.isnan(x).all()} for name, group in groups.items()}

    def against(own, other):   # in percent of the other controller, and the parts of the return
        return {**{f'{key}_saved': 100 * (1 - own[key] / other[key]) for key in ('cost', 'Nc', 'Nd')},
                **{f'{key}_gain': own[key] - other[key] for key in ('r_comfort', 'r_cmd')}}
    for name, mean in means.items():
        own = means[f'{name.split("/")[0]}/ours' if name.startswith('home') else 'ours']
        mean |= against(own, mean) if own is not mean else {}
    means |= {name: against(means[a], means[b]) for name, (a, b) in WITHIN.items()}
    digits = {key: decimals for key, (decimals, _) in MEASURES.items()}
    text = {f'{name}/{key}': number(x, digits.get(key, 0)) for name, mean in means.items() for key, x in mean.items()}
    text['best_fixed/minutes'] = results.best_fixed[0].removeprefix('fixed_')
    text['ours/Nd_half'] = number(half_width(found['ours']['Nd']))
    text['ours/interval'] = number((1440 / found['ours']['Nd']).mean())
    for w, group in weights.items():
        text |= {f'weight_{w}/{who}/{key}': number(x.mean(), digits.get(key, 0)) for who, those in group.items() for key, x in those.items()
                 if not np.isnan(x).any()}
    saved = {w: 100 * (1 - group['ours']['Nc'].mean() / group['strongest']['Nc'].mean()) for w, group in weights.items()}
    text |= {f'weight_{w}/Nc_saved': number(x) for w, x in saved.items()}
    text |= {'weights/Nc_saved_min': number(min(saved.values())), 'weights/Nc_saved_max': number(max(saved.values()))}
    spans = {'baselines': [b[0] for b in BASELINES],
             **{f'homes/{key}': [f'{home}/{key}' for home in homes] for key in ('ours', 'strongest', 'thermostat')}}
    for name, members in spans.items():
        for key in set.intersection(*(set(means[m]) for m in members)):
            text |= {f'{name}/{key}_{end}': number(find(means[m][key] for m in members), digits.get(key, 0))
                     for end, find in (('min', min), ('max', max))}
    for (question, measure), those in tests.items():
        alias = {'RQ1': {'strongest': results.strongest[0]}, 'RQ2': {'best_fixed': results.best_fixed[0]}}.get(question, {})
        for name, test in {**those, **{new: those[old] for new, old in alias.items()}}.items():
            decimals = int(measure == 'Nc')
            text |= {f'{question}/{measure}/{name}/{q}': number(test[q], decimals) for q in ('difference', 'low', 'high')}
            text[f'{question}/{measure}/{name}/size'] = number(abs(test['difference']), decimals)
            p = test['p_corrected']
            text[f'{question}/{measure}/{name}/p'] = 'p<0.001' if p < .001 else f'p={p:.3f}'
    return text


def meaning(name: str, labels: dict[str, str]) -> str:
    """What a quoted number is, in words."""
    from paper import conditions, operation
    known = operation.QUANTITIES | conditions.QUANTITIES
    *who, what = name.split('/')
    if who[0].startswith('RQ'):
        question, measure, *other = who
        other = '/'.join(other)
        a, b = (labels[k] for k in WITHIN[other]) if other in WITHIN else ('ST-MHSAC', labels[other])
        quantity = {'size': 'absolute difference', 'difference': 'difference', 'low': '95 % interval of the difference, lower end',
                    'high': '95 % interval of the difference, upper end', 'p': 'corrected p-value of the difference'}[what]
        return f'{MEASURES[measure][1]}, {a} minus {b}: {quantity}'
    who, end = '/'.join(who), ''
    if what.endswith(('_min', '_max')):
        what, end = what[:-4], f', {"smallest" if what.endswith("min") else "largest"} value'
    if who in WITHIN:
        own, other = (labels[k] for k in WITHIN[who])
    else:
        own, other = 'ST-MHSAC', labels[who]
    if what.endswith('_saved'):
        return f'{MEASURES[what[:-6]][1].split(",")[0]}: {own} below {other}, %{end}'
    if what.endswith('_gain'):
        return f'{MEASURES[what[:-5]][1]}: {own} above {other}{end}'
    text = {'Nd_half': 'decisions per day, half width of the 95 % interval', 'interval': 'mean interval between decisions, min',
            'minutes': 'interval, min'}.get(what) or (MEASURES.get(what) or known[what])[1]
    return f'{labels[who]}: {text}{end}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=RUNS)
    parser.add_argument('--out', type=Path, default=ROOT / 'paper' / 'results')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from paper.conditions import CONDITIONS, conditions
    from paper.operation import quantities
    results = Results(args.runs)
    found, homes, weights = results.main_home(), results.other_homes(), results.other_weights()
    tests = comparisons(found, homes, weights)

    def write(name, lines):
        (args.out / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')

    of = {question: {measure: tests[question, measure] for measure in TESTED} for question in QUESTIONS}
    base = results.strongest[1]
    overall = [row(r'\method{}', found['ours'], OVERALL, count=True)]
    overall += [row(b[1], found[b[0]], OVERALL, of['RQ1'], b[0], True) for b in BASELINES]
    overall += [heading('Controls for the strongest baseline', len(OVERALL) + 2)]
    overall += [row(f'{base}, {c[1]}', found[f'control/{c[0]}'], OVERALL, of['RQ1'], f'control/{c[0]}', True) for c in CONTROLS]
    overall += [heading('Without learning', len(OVERALL) + 2)]
    overall += [row(label, found[key], OVERALL, of['RQ1'], key, True) for key, label in REFERENCES]
    variants = [row(r'\method{}', found['ours'], VARIANTS, difference=True), heading('When to act (RQ2)', len(VARIANTS) + 2)]
    variants += [row(v[1], found[v[0]], VARIANTS, of['RQ2'], v[0], difference=True) for v in (*WHEN, SHUFFLED)]
    variants += [heading('How to act (RQ3)', len(VARIANTS) + 2)]
    variants += [row(v[1], found[v[0]], VARIANTS, of['RQ3'], v[0], difference=True) for v in HOW]
    by_condition, described = conditions(results)
    write('overall.tex', ['% generated by paper/results.py', *overall])
    write('variants.tex', ['% generated by paper/results.py', *variants])
    write('conditions.tex', ['% generated by paper/results.py', *by_condition])
    others = []
    names = {'ours': r'\method{}', 'strongest': base, 'fixed': results.best_fixed[1], 'thermostat': 'On/off thermostat', 'mpc': 'MPC'}
    for home, group in homes.items():
        others.append(heading(f'Home {home[-1]}', len(OVERALL) + 1))
        others += [row(label, group[key], OVERALL, of['RQ6'] if key != 'ours' else None, f'{home}/{key}') for key, label in names.items()]

    by_weight = []
    for w, group in weights.items():
        by_weight.append(heading(f'Weight {w}', len(OVERALL)))
        by_weight += [row(names[key], group[key], WEIGHTED, of['RQ5'] if key != 'ours' else None, w) for key in ('ours', 'strongest')]

    heads = {'no_command': 'Return without the command cost', 'return': 'Return', 'score': 'Score', 'cost': 'Cost (cent/h)', 'fPV': 'PV used (%)', 'fA': 'Discomfort (%)',
             'fH': 'Missing heat (%)', 'fW': 'Laundry on time (%)', 'Nc': 'Commands per day', 'Nd': 'Decisions per day',
             'starts': 'AC starts per day', 'r_elec': 'Electricity', 'r_comfort': 'Comfort', 'r_water': 'Hot water',
             'r_wm': 'Laundry', 'r_cmd': 'Commands', 'fsmall': 'Small adjustments (%)'}
    write('RESULTS.md', [
        '# Results', '', 'Generated by `paper/results.py`. Test weeks: 30 August to 26 September 2016. Mean over the seeds; '
        '± is the half width of the 95 % confidence interval. \\* significantly worse than ST-MHSAC, + significantly better '
        '(return and commands; p < 0.05 after Holm\'s correction). DB: with a deadband of 3 % of the rated power.', '',
        '## Table 6: main home, all controllers', '', *markdown(overall, ['Controller', 'Seeds', *(heads[k] for k in OVERALL)]), '',
        '## Table 7: main home, variants of ST-MHSAC', '', 'Difference: return of ST-MHSAC minus that of the variant, with its 95 % interval.', '',
        *markdown(variants, ['Variant', heads['return'], 'Difference', *(heads[k] for k in VARIANTS[1:])]), '',
        '## Table 8: main home, by condition', '', 'Contributions to an average day; differences: return of ST-MHSAC minus that of the other controller.', '',
        *markdown([line for line in by_condition if '&' in line], ['Condition', 'Share of the time (%)', 'Difference to the strongest baseline',
                                                                   'Difference to the thermostat', 'Commands, ST-MHSAC', 'Commands, strongest baseline', 'Commands, thermostat']), '',
        '## Figure 10: main home, other weights of the command cost (five seeds)', '',
        'The return contains the command cost with the weight of the group, so returns of different groups cannot be compared.', '',
        *markdown(by_weight, ['Controller', *(heads[k] for k in WEIGHTED)]), '',
        '## Figure 11: the other homes (five seeds)', '', *markdown(others, ['Controller', *(heads[k] for k in OVERALL)])])
    with (args.out / 'tests.csv').open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['question', 'measure', 'compared with', 'difference', 'low', 'high', 'p', 'p corrected'])
        for (question, measure), those in sorted(tests.items()):
            for name, test in those.items():
                writer.writerow([question, measure, name, *(f'{test[k]:.6g}' for k in ('difference', 'low', 'high', 'p', 'p_corrected'))])

    text = values(results, found, homes, weights, tests) | quantities(results) | described
    labels = {'ours': 'ST-MHSAC', **{i[0]: plain(i[1]) for i in (*BASELINES, *WHEN, *HOW, SHUFFLED, *REFERENCES)},
              **{f'control/{c[0]}': plain(f'{base}, {c[1]}') for c in CONTROLS}, 'strongest': base,
              'best_fixed': results.best_fixed[1], 'baselines': 'learning baselines', 'homes/ours': 'ST-MHSAC, other homes',
              'homes/strongest': f'{base}, other homes', 'homes/thermostat': 'On/off thermostat, other homes',
              'weights': f'{base}, all weights of the command cost',
              **{w: f'{base}, both with a weight of {w}' for w in weights}, **{f'conditions/{key}': label for key, label in CONDITIONS.items()},
              **{f'weight_{w}{end}': f'{name}, weight {w}' for w in weights for end, name in (('', 'ST-MHSAC'), ('/ours', 'ST-MHSAC'), ('/strongest', base))}}
    lines = ['# Numbers of the text', '', 'Generated by `paper/results.py`.', '', '| Section | Value | Quantity |', '| --- | --- | --- |']
    for section, names in QUOTED.items():
        lines += [f'| {section} | {plain(text[name])} | {meaning(name, labels)} |' for name in names.split()]
    write('NUMBERS.md', lines)
    print(f'{len(lines) - 6} numbers, {sum(map(len, tests.values()))} comparisons and the tables written to {args.out}')


if __name__ == '__main__':
    main()
