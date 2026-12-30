"""Train every run of the paper and evaluate it on the test weeks.

    python -m pipeline.campaign --runs new_runs --jobs 8 [--batches main] [--methods st_mhsac taac] [--dry-run]

Each run is a separate process (``pipeline.train``, then ``pipeline.evaluate``) with its log in
``<runs>/<run_id>.log``. The controllers without learning come first. Runs that need a selected
configuration start as soon as the batch it is selected from is finished (:mod:`pipeline.study`).
Finished runs are skipped, so the command can be repeated. The folder of an interrupted run has to be
removed first. The 350 runs of the paper take several days on several computers.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from pipeline.config import EXPERIMENT, ROOT, load_yaml
from pipeline.study import study_runs, validation

ONE_CORE = {'OMP_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1'}   # of every process, also in the matrix library


def state(folder: Path) -> str:
    if (folder / 'test_metrics.json').exists():
        return 'evaluated'
    if validation(folder):
        return 'trained'
    return 'interrupted' if folder.exists() else 'new'


def call(module: str, *arguments: str, log) -> None:
    subprocess.run([sys.executable, '-m', f'pipeline.{module}', *arguments], stdout=log, stderr=subprocess.STDOUT,
                   cwd=ROOT, env={**os.environ, **ONE_CORE}, check=True)


def execute_run(run: dict, root: Path) -> None:
    folder = root / run['run_id']
    with (root / f'{run["run_id"]}.log').open('a') as log:
        if state(folder) not in ('trained', 'evaluated'):
            delta = [] if run['delta'] is None else ['--delta', str(run['delta'])]
            call('train', '--method', run['method'], '--seed', str(run['seed']), '--household', run['household'],
                 '--runs', str(root), *delta, log=log)
        if state(folder) != 'evaluated':
            call('evaluate', str(folder), log=log)
        examined = load_yaml(EXPERIMENT)['study']['examined']
        if all(run[key] == value for key, value in examined.items()):
            for option, name in (('--shuffled', 'test_shuffled_metrics.json'),
                                 ('--each-interval', 'test_each_interval.csv.gz')):
                if not (folder / name).exists():
                    call('evaluate', str(folder), option, log=log)


def execute_reference(name: str, household: str, root: Path) -> None:
    """Evaluate a controller without learning on the validation and the test weeks."""
    folder = root / f'{household}-{name}'
    with (root / f'{folder.name}.log').open('a') as log:
        for split in ('val', 'test'):
            if not (folder / f'{split}_metrics.json').exists():
                call('references', name, '--split', split, '--household', household, '--runs', str(root), log=log)


def tasks(args) -> tuple[dict, list[str]]:
    """Everything that can run now by name, and what waits for a selection."""
    runs, waiting = study_runs(args.batches, runs=args.runs)
    found = {}
    if not args.batches and not args.methods:
        for name, households in load_yaml(EXPERIMENT)['study']['references'].items():
            for household in households:
                found[f'{household}-{name}'] = (execute_reference, name, household, args.runs)
    for run in runs:
        if not args.methods or run['method'] in args.methods:
            found[run['run_id']] = (execute_run, run, args.runs)
    return found, waiting


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True, help='folder of the new runs')
    parser.add_argument('--jobs', type=int, default=1, help='runs in parallel (one CPU core each)')
    parser.add_argument('--batches', nargs='*', help='only these batches of configs/experiment.yaml')
    parser.add_argument('--methods', nargs='*', help='only these methods')
    parser.add_argument('--dry-run', action='store_true', help='list the runs and their state')
    args = parser.parse_args()
    args.runs = args.runs.resolve()
    found, waiting = tasks(args)
    if args.dry_run:
        for name in found:
            print(f'{name:44s} {state(args.runs / name)}')
        for name in waiting:
            print(f'{name:44s} waits for a selection')
        return
    args.runs.mkdir(parents=True, exist_ok=True)
    started, active, failed = set(), {}, []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        while True:
            for name, (function, *arguments) in tasks(args)[0].items():
                if len(active) < args.jobs and name not in started:
                    started.add(name)
                    active[pool.submit(function, *arguments)] = name
            if not active:
                break
            for future in wait(active, return_when=FIRST_COMPLETED).done:
                name, error = active.pop(future), future.exception()
                print(f'{name}: {f"failed ({error})" if error else "done"}', flush=True)
                failed += [name] if error else []
    if failed:
        sys.exit(f'{len(failed)} failed: {", ".join(failed)}')


if __name__ == '__main__':
    main()
