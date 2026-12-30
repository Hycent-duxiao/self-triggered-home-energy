"""Train one run and select its best policy on the validation weeks.

    python -m pipeline.train --method st_mhsac --seed 0 [--delta 0.03] [--household home1]
                             [--runs runs] [--total-steps 100000]

Outputs in ``<runs>/<run_id>/``: ``run.json`` (resolved configuration), ``validation.json`` (return of every
validation) and ``policy.npz`` (the policy with the highest validation return). A GPU is used if there is one; the
policy of a seed depends on the hardware and the version of PyTorch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agents.features import ScaledFeatures
from agents.recorded import RecordedLearning
from agents.registry import ALGORITHMS
from pipeline.config import RUNS, make_env, resolve
from pipeline.evaluation import ValidationCallback, write_json


def build_env(run: dict, split: str):
    """Environment of ``split`` for ``run``."""
    return make_env(run['environment'], split, seed=run['seed'])


def learning_device(algorithm_class) -> str:
    """The GPU, if there is one and the algorithm can record its gradient steps; otherwise the CPU."""
    return 'cuda' if torch.cuda.is_available() and issubclass(algorithm_class, RecordedLearning) else 'cpu'


def make_model(run: dict, env, *, device: str = 'cpu', **overrides):
    """New model of the run's algorithm; ``overrides`` replace algorithm arguments."""
    algorithm = run['algorithm']
    offsets, scales = env.get_wrapper_attr('observation_normalization')()
    policy_kwargs = {'net_arch': algorithm['net_arch'], 'features_extractor_class': ScaledFeatures,
                     'features_extractor_kwargs': {'offsets': offsets.tolist(), 'scales': scales.tolist(),
                                                   'features_dim': 256}}
    return ALGORITHMS[algorithm['name']](
        'MlpPolicy', env, seed=run['seed'], device=device, gamma=algorithm['gamma'], policy_kwargs=policy_kwargs,
        **{**algorithm['kwargs'], **overrides})


def train(run: dict, output: Path, *, total_steps: int | None = None, **overrides) -> dict:
    """Train ``run`` into the new folder ``output`` and return its validation record.

    ``total_steps`` (base steps) and ``overrides`` (algorithm arguments) shorten a run for tests.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'run.json', run)
    total_steps = int(total_steps or run['training']['total_steps'])
    model = make_model(run, build_env(run, 'train'), device=learning_device(ALGORITHMS[run['algorithm']['name']]),
                       **overrides)
    validation = ValidationCallback(build_env(run, 'val'), seed=run['environment']['evaluation_seed'],
                                    interval=run['training']['evaluation_interval'], output=output, budget=total_steps)
    # Base steps; a decision covers at least one, and the callback stops the run. The last decision may pass the
    # budget by the rest of its interval.
    model.learn(total_steps, callback=validation)
    # The last gradient update follows the last callback; validate the final parameters.
    validation.validate(model, validation.env_steps)
    if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
        raise FloatingPointError('non-finite policy parameters')
    return validation.record(finished=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--method', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--delta', type=float, help='deadband width (default: that of the method)')
    parser.add_argument('--household', help='home1 to home5 (default: the main home)')
    parser.add_argument('--runs', type=Path, default=RUNS, help='folder of the runs')
    parser.add_argument('--total-steps', type=int, help='shorter budget for a trial')
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = resolve(args.method, args.seed, args.delta, household=args.household)
    record = train(run, args.runs / run['run_id'], total_steps=args.total_steps)
    print(json.dumps({key: record[key] for key in ('best_step', 'best_return')}, indent=2))


if __name__ == '__main__':
    main()
