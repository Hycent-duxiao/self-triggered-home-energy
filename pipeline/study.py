"""Runs of the paper (``configs/experiment.yaml``) and the configurations selected from finished runs.

A batch may ask for a ``selected`` configuration, such as the strongest baseline. It is known once the batch it is
selected from is finished; until then the runs that need it are reported as waiting. The rule is applied by
:func:`select` alone, also for the tables of the paper, so that no selection is made by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.config import EXPERIMENT, RUNS, load_yaml, resolve


def validation(folder: Path) -> dict | None:
    """Validation record of a run that is trained to its end, else None."""
    path = Path(folder) / 'validation.json'
    record = json.loads(path.read_text()) if path.exists() else {'finished': False}
    return record if record['finished'] else None


def select(name: str, *, runs: Path = RUNS) -> dict | None:
    """Method and delta of selection ``name``, or None while a run of a candidate is unfinished.

    Among the runs of its batch with one of its methods, the configuration with the highest mean validation return
    over all seeds of the batch. Test results are not read.
    """
    study = load_yaml(EXPERIMENT)['study']
    rule = study['selections'][name]
    batch, best = study['batches'][rule['batch']], None
    for entry in batch['runs']:
        if entry.get('method') not in rule['methods']:
            continue
        returns = []
        for seed in batch['seeds']:
            record = validation(Path(runs) / resolve(entry['method'], seed, entry.get('delta'))['run_id'])
            if record is None:
                return None
            returns.append(record['best_return'])
        score = sum(returns) / len(returns)
        if best is None or score > best['validation_return']:
            best = {'method': entry['method'], 'delta': entry.get('delta'), 'validation_return': score}
    return best


def study_runs(batches: list[str] | None = None, *, runs: Path = RUNS) -> tuple[list[dict], list[str]]:
    """Runs of the batches, seed by seed, and descriptions of those that wait for a selection.

    A run listed in several batches appears once.
    """
    study, found, waiting = load_yaml(EXPERIMENT)['study'], {}, []
    unknown = set(batches or ()) - set(study['batches'])
    if unknown:
        raise KeyError(f'unknown batches {sorted(unknown)}')
    selected = {name: select(name, runs=runs) for name in study['selections']}
    for name in batches or study['batches']:
        batch = study['batches'][name]
        for seed in batch['seeds']:
            for household in batch.get('households', [None]):
                for entry in batch['runs']:
                    if 'selected' in entry and selected[entry['selected']] is None:
                        waiting.append('-'.join(filter(None, (household, entry['selected'] + entry.get('suffix', ''),
                                                              f's{seed}'))))
                        continue
                    source = selected[entry['selected']] if 'selected' in entry else entry
                    run = resolve(source['method'] + entry.get('suffix', ''), seed, source.get('delta'),
                                  household=household)
                    found.setdefault(run['run_id'], run)
    return list(found.values()), waiting
