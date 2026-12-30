"""Resolve runs from the experiment protocol and the method registry.

A run is identified by its home, method, seed and deadband width. :func:`resolve` merges
``configs/experiment.yaml`` and ``configs/methods.yaml`` into one self-contained run
configuration; :func:`make_env` builds its environment for one data split.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from hem.decision_period import ChosenInterval, FixedInterval
from hem.gated_setpoint import GatedSetpointEnv
from hem.gym_env import HouseholdEnv
from hem_world import load_household

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / 'configs' / 'experiment.yaml'
METHODS = ROOT / 'configs' / 'methods.yaml'
RUNS = ROOT / 'runs'
SPLITS = ('train', 'val', 'test')
MINUTES_PER_DAY = 1440
DEADBAND_PLACEMENTS = ('policy_and_runtime', 'runtime', 'optional', 'none')


def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def run_id(method: str, seed: int, delta: float | None, household: str) -> str:
    return '-'.join([household, method] + ([] if delta is None else [f'd{delta:g}']) + [f's{seed}'])


def method_spec(registry: dict, method: str) -> dict:
    """Entry ``method``; with ``extends`` it changes only the given keys of another entry."""
    if method not in registry['methods']:
        raise KeyError(f'unknown method {method!r}; known: {sorted(registry["methods"])}')
    spec = dict(registry['methods'][method])
    parent = spec.pop('extends', None)
    if parent is None:
        return spec
    base = method_spec(registry, parent)
    return {**base, **spec, 'kwargs': {**base.get('kwargs', {}), **spec.get('kwargs', {})}}


def action_interface(control_mode: str, placement: str, delta: float, retention: bool = True) -> dict:
    """Policy masks, runtime shield and deadband of one command interface; ``retention``: HOLD is a choice."""
    if placement not in DEADBAND_PLACEMENTS:
        raise ValueError(f'deadband must be one of {DEADBAND_PLACEMENTS}, got {placement!r}')
    hybrid = control_mode == 'masked_hybrid'
    if not hybrid and placement == 'policy_and_runtime':
        raise ValueError('only the masked hybrid interface has a deadband in the policy')
    if placement in ('runtime', 'policy_and_runtime') and control_mode == 'every_step':
        raise ValueError('the every-step interface sends every command')
    if not retention and not (hybrid and placement == 'none'):
        raise ValueError('only the masked hybrid interface without a deadband can do without retention')
    interface = {
        'policy_feasibility_mask': hybrid,
        'policy_alias_mask': hybrid,
        'policy_deadband_fraction': delta if placement == 'policy_and_runtime' else None,
        'policy_retention': retention,
        'runtime_shield': True,
        # A command that repeats the current one is no new command: the masked interface does not offer it, and a
        # deadband behind the policy retains the current command instead.
        'runtime_alias_filter': hybrid or placement != 'none',
        'runtime_deadband_fraction': delta if placement != 'none' else 0.0,
    }
    if not retention:   # HOLD is no choice, so a device is left as it is by repeating its command, which is not sent
        interface['policy_alias_mask'] = False
    return interface


def timing_settings(timing: dict | None, gamma: float) -> dict | None:
    """Decision timing of a method: every base step (None), ``fixed`` steps or ``chosen`` intervals."""
    if not timing:
        return None
    if set(timing) == {'fixed'}:
        return {'fixed': int(timing['fixed']), 'gamma': gamma} if timing['fixed'] > 1 else None
    if set(timing) == {'chosen', 'decision_cost'}:
        return {'chosen': list(timing['chosen']), 'decision_cost': float(timing['decision_cost']), 'gamma': gamma}
    raise ValueError(f'timing needs fixed, or chosen and decision_cost, got {sorted(timing)}')


def environment_settings(experiment: dict, control_mode: str, interface: dict,
                         timing: dict | None = None) -> dict:
    """The ``environment`` section of a run: the protocol of ``experiment`` with one
    command interface and decision timing."""
    evaluation = experiment['evaluation']
    return {
        'household': experiment['household'],
        'data': dict(experiment['data']),
        'episode_days': int(experiment['episode_days']),
        'initial_state': dict(experiment['initial_state']),
        'reward': dict(experiment['reward']),
        'control_mode': control_mode,
        'action_interface': interface,
        'timing': timing,
        'comfort_band_c': float(evaluation['comfort_band_c']),
        'evaluation_seed': int(evaluation['seed']),
        'weeks': {'val': list(evaluation['validation_weeks']),
                  'test': list(evaluation['test_weeks'])},
    }


def resolve(method: str, seed: int, delta: float | None = None, *, household: str | None = None) -> dict:
    """Return the complete configuration of one run.

    ``delta`` defaults to the deadband of the paper for methods with a deadband, to no deadband for
    methods where it is optional, and must be omitted for methods without one.
    ``household`` (``home1`` to ``home5``) defaults to the main home.
    """
    experiment, registry = load_yaml(EXPERIMENT), load_yaml(METHODS)
    experiment['household'] = household or experiment['household']
    spec, defaults = method_spec(registry, method), registry['defaults']
    experiment['reward'] = {**experiment['reward'], **spec.get('reward', {})}
    placement = spec['deadband']
    if placement == 'optional':
        placement = 'none' if delta is None else 'runtime'
    if placement == 'none':
        if delta is not None:
            raise ValueError(f'{method} has no command deadband')
        width = 0.0
    else:
        delta = float(experiment['study']['delta'] if delta is None else delta)
        width = delta

    gamma = float(spec.get('gamma', defaults['gamma']))
    return {
        'run_id': run_id(method, seed, delta, experiment['household']),
        'household': experiment['household'],
        'method': method,
        'label': spec['label'],
        'seed': int(seed),
        'delta': delta,
        'environment': environment_settings(experiment, spec['control_mode'],
                                            action_interface(spec['control_mode'], placement, width,
                                                             spec.get('retention', True)),
                                            timing_settings(spec.get('timing'), gamma)),
        'algorithm': {
            'name': spec['algorithm'],
            'gamma': gamma,   # per base step
            'net_arch': list(spec.get('net_arch', defaults['net_arch'])),
            'kwargs': {**defaults['kwargs'], **spec.get('kwargs', {})},
        },
        'training': dict(experiment['training']),
    }


def make_env(environment: dict, split: str, *, seed: int):
    """Environment of ``split`` for the ``environment`` section of a run.

    Training samples 7-day windows at random start steps. Validation and test tile
    their blocks into fixed weeks, visited in order, with initial states that depend
    only on the evaluation seed and the week, so every run sees the same episodes.
    The ``gated_setpoint`` interface wraps the trigger interface.
    """
    if split not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}')
    config = load_household(environment['household'])
    config['KPI_ATTRIBUTES'] = {'comfort_band_c': environment['comfort_band_c']}
    data = environment['data']
    start, days = int(data['start_day']), int(data['duration_days'])
    evaluation = split != 'train'
    initial_state = copy.deepcopy(environment['initial_state'])
    initial_state['deterministic'] = evaluation
    gated = environment['control_mode'] == 'gated_setpoint'
    env = HouseholdEnv(
        config=config,
        data_start_end=(start * MINUTES_PER_DAY, (start + days) * MINUTES_PER_DAY),
        episode_time_steps=MINUTES_PER_DAY // config['MINUTES_PER_TIME_STEP'] * environment['episode_days'],
        mode=split,
        random_seed=environment['evaluation_seed'] if evaluation else seed,
        control_mode='trigger' if gated else environment['control_mode'],
        action_interface=environment['action_interface'],
        reward_params=environment['reward'],
        data_split={'edge_validation_days': data['edge_validation_days'], 'test_days': data['test_days']},
        initial_state=initial_state,
        random_episode_split=not evaluation,
        rolling_episode_split=not evaluation)
    if evaluation:
        check_weeks(env, environment['weeks'][split])
    if gated:
        env = GatedSetpointEnv(env)
    timing = environment.get('timing')
    if timing is None:
        return env
    gamma = None if evaluation else timing['gamma']
    if 'fixed' in timing:
        return FixedInterval(env, timing['fixed'], gamma=gamma)
    return ChosenInterval(env, timing['chosen'], gamma=gamma, decision_cost=timing['decision_cost'])


def evaluation_start_dates(env: HouseholdEnv) -> list[str]:
    data = env.hem_env.data
    return [f'{int(data.year.iloc[s]):04d}-{int(data.month.iloc[s]):02d}-{int(data.day.iloc[s]):02d}'
            for s, _ in env.hem_env.episode_time_steps]


def check_weeks(env: HouseholdEnv, expected: list[str]) -> None:
    """Fail if the evaluation weeks built from the data differ from the declared ones."""
    actual = evaluation_start_dates(env)
    if actual != [str(date) for date in expected]:
        raise ValueError(f'evaluation weeks {actual} differ from the declared {expected}')
