"""Evaluate the selected policy of a trained run on the test weeks.

    python -m pipeline.evaluate runs/<run_id> [--split test] [--output DIR] [--shuffled | --each-interval]

Writes ``<split>_metrics.json`` (pooled KPIs and per-week returns) and
``<split>_trace.csv.gz`` (every state, reward component and proposed command) into the run
folder or ``--output``. The trace is audited by :mod:`pipeline.audit` before the metrics are
written; an audit failure stops the evaluation.

``--shuffled`` asks whether it matters when the policy uses its intervals. The intervals
that it chose in each week are given to it again in random order, so it decides equally often
with the same intervals but not at the times it chose. ``<split>_shuffled_metrics.json``
pools all orders.

``--each-interval`` asks whether the commands depend on the interval. The policy runs with its
own intervals; at every decision in an occupied home it is also given each interval in turn, and
``<split>_each_interval.csv.gz`` records the cooling power that it would put in force.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium
import numpy as np
import pandas as pd
import torch

from hem.kpi import ac_starts_per_day, summarize
from hem_world import load_household
from pipeline.audit import audit_trace
from pipeline.config import evaluation_start_dates
from pipeline.evaluation import evaluate_policy, write_json
from pipeline.policies import load_policy
from pipeline.train import build_env, make_model

ORDERS = 10   # random orders per week with ``--shuffled``


class GivenIntervals(gymnasium.Wrapper):
    """Offers the policy one interval per decision: those of ``sequences[week]`` in random order.

    The masks of the factor NEXT, the last entries of the observation, leave this interval as the only choice. A
    week may need more decisions than the sequence has, because other decisions end early; it then starts again.
    """

    def __init__(self, env, sequences: list[list[int]], rng: np.random.Generator):
        super().__init__(env)
        self.sequences, self.rng, self.week = sequences, rng, -1

    def _offer(self, obs):
        self.steps = int(self.order[self.decisions % len(self.order)])
        intervals = self.env.intervals
        obs = np.array(obs, copy=True)
        obs[-len(intervals):] = np.eye(len(intervals))[intervals.index(self.steps)]
        return obs

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.week = 0 if seed is not None else self.week + 1   # a seed starts again with the first week
        self.order, self.decisions = self.rng.permutation(self.sequences[self.week]), 0
        return self._offer(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if info['decision_interval'] != self.steps:
            raise AssertionError('the policy did not take the interval given to it')
        self.decisions += 1
        return self._offer(obs), reward, terminated, truncated, info


def load_run(folder: Path):
    """Configuration, policy and identity of a finished run."""
    folder = Path(folder)
    run = json.loads((folder / 'run.json').read_text())
    if not json.loads((folder / 'validation.json').read_text())['finished']:
        raise ValueError(f'{folder} is not trained to its end')
    # The policy needs no replay memory.
    model = load_policy(make_model(run, build_env(run, 'val'), buffer_size=1), folder / 'policy.npz')
    return run, model, {key: run[key] for key in ('run_id', 'household', 'method', 'label', 'seed', 'delta')}


def evaluate_run(folder: Path, *, split: str = 'test', output: Path | None = None) -> dict:
    run, model, identity = load_run(folder)
    env = build_env(run, split)
    result = evaluate_policy(model, env, seed=run['environment']['evaluation_seed'], trace=True)
    return record_evaluation(Path(output or folder), split, env, run['environment'], result, identity)


def evaluate_shuffled(folder: Path, *, split: str = 'test', output: Path | None = None) -> dict:
    run, model, identity = load_run(folder)
    environment, seed = run['environment'], run['environment']['evaluation_seed']
    chosen = evaluate_policy(model, build_env(run, split), seed=seed)['intervals']
    results, audits = [], []
    for order in range(ORDERS):
        env = GivenIntervals(build_env(run, split), chosen, np.random.default_rng((run['seed'], order)))
        results.append(evaluate_policy(model, env, seed=seed, trace=True))
        audits.append(audit(results[-1], env, environment))
    metrics = {**identity, 'split': split, 'weeks': evaluation_start_dates(env.unwrapped), 'orders': ORDERS,
               'returns': [result['returns'] for result in results],
               'kpis': summarize([totals for result in results for totals in result['episodes']]),
               'decision_rate': float(np.mean([result['decision_rate'] for result in results])),
               'audit': {'status': 'passed', 'transitions': sum(errors['transitions'] for errors in audits),
                         'max_errors': {check: max(errors['max_errors'][check] for errors in audits)
                                        for check in audits[0]['max_errors']}}}
    write_json(Path(output or folder) / f'{split}_shuffled_metrics.json', metrics)
    return metrics


def evaluate_each_interval(folder: Path, *, split: str = 'test', output: Path | None = None) -> pd.DataFrame:
    """One row per decision of the policy in an occupied home: the temperature error (K) and, for every interval
    (columns, min), the cooling power in force after the decision as a fraction of the rated power. It is the power
    of a new command, the current power when the command is retained, and negative for heating."""
    run, model, _ = load_run(folder)
    env = build_env(run, split)
    raw, count, rows = env.unwrapped, len(env.intervals), []
    rated = raw.action_constraints.rated_power('AC')
    for week in range(len(raw.hem_env.episode_time_steps)):
        obs, _ = env.reset(seed=run['environment']['evaluation_seed']) if week == 0 else env.reset()
        done = False
        while not done:
            if raw.state['occupancy_history'][-1] > 0:
                offers = np.repeat(obs[None], count, axis=0)
                offers[:, -count:] = np.eye(count)   # the masks of NEXT leave one interval
                powers = []
                for action in model.predict(offers, deterministic=True)[0]:
                    command = raw.decoder.decode_masked_hybrid(np.delete(action, env.next_index))['AC']
                    mode, power = ((command['state_expectation'], command['power_expectation'])
                                   if command['control'] else raw.action_constraints.held_command('AC'))
                    powers.append(-mode * power / rated)   # mode -1 cools, 1 heats
                error = raw.state['indoor_temperature_history'][-1] - raw.state['target_temperature_history'][-1]
                rows.append([week, error, *powers])
            obs, _, terminated, truncated, _ = env.step(model.predict(obs, deterministic=True)[0])
            done = terminated or truncated
    table = pd.DataFrame(rows, columns=['week', 'temperature_error', *(5 * steps for steps in env.intervals)])
    table.to_csv(Path(output or folder) / f'{split}_each_interval.csv.gz', index=False)
    return table


def audit(result: dict, env, environment: dict) -> dict:
    """Audit an evaluation with trace; an error stops the evaluation."""
    return audit_trace(result['trace'], load_household(environment['household']),
                       env.unwrapped.reward_function.params(), environment['comfort_band_c'], result['kpis'])


def record_evaluation(output: Path, split: str, env, environment: dict, result: dict,
                      identity: dict) -> dict:
    """Audit an evaluation with trace and write ``<split>_trace.csv.gz`` and
    ``<split>_metrics.json``; ``identity`` names the controller in the metrics."""
    errors = audit(result, env, environment)
    output.mkdir(parents=True, exist_ok=True)
    result['trace'].to_csv(output / f'{split}_trace.csv.gz', index=False)
    metrics = {**identity, 'split': split, 'weeks': evaluation_start_dates(env.unwrapped),
               'returns': result['returns'], 'kpis': result['kpis'],
               'decision_rate': result['decision_rate'],
               'ac_starts_per_day': ac_starts_per_day(result['trace'], env.unwrapped.hem_env.MINUTES_PER_TIME_STEP),
               'audit': errors}
    write_json(output / f'{split}_metrics.json', metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='run directory')
    parser.add_argument('--split', default='test', choices=('val', 'test'))
    parser.add_argument('--output', type=Path, help='another folder for the results')
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument('--shuffled', action='store_true', help='give the chosen intervals in random order')
    extra.add_argument('--each-interval', action='store_true', help='record the commands for every interval')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.each_interval:
        print(evaluate_each_interval(args.run, split=args.split, output=args.output).describe())
        return
    evaluate = evaluate_shuffled if args.shuffled else evaluate_run
    metrics = evaluate(args.run, split=args.split, output=args.output)
    print(json.dumps({key: metrics[key] for key in ('run_id', 'split', 'returns', 'kpis')}, indent=2))


if __name__ == '__main__':
    main()
