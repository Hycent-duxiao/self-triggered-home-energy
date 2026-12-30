"""Evaluate the controllers without learning on the validation or test weeks.

    python -m pipeline.references NAME [--split test] [--household home1] [--runs runs]

``thermostat`` is :class:`hem.rule_controller.ThermostatController`; ``mpc`` and ``foresight`` are
:class:`hem.mpc_controller.MPCController` with a historical-profile and a perfect
forecast. Their settings are in ``configs/references.yaml``. They run under the protocol
of ``configs/experiment.yaml`` (weeks, initial states, reward) and the same command
interface as the learned controllers, without a deadband. Like :mod:`pipeline.evaluate`
this writes an audited ``<split>_metrics.json`` and ``<split>_trace.csv.gz``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium

from hem.mpc_controller import MPCController, PerfectForecast, ProfileForecast
from hem.rule_controller import ReferenceController, ThermostatController
from pipeline.config import EXPERIMENT, ROOT, RUNS, action_interface, environment_settings, load_yaml, make_env
from pipeline.evaluate import record_evaluation
from pipeline.evaluation import evaluate_policy

REFERENCES = ROOT / 'configs' / 'references.yaml'
# The controllers send device commands; the control mode only fixes the unused action space.
CONTROL_MODE = 'trigger'


class DeviceCommandEnv(gymnasium.Wrapper):
    """Takes device commands as the action (see ``HouseholdEnv.step_commands``)."""

    def step(self, commands: dict):
        return self.env.unwrapped.step_commands(commands)


class CommandPolicy:
    """A reference controller behind the ``predict`` interface of :func:`evaluate_policy`."""

    def __init__(self, controller: ReferenceController):
        self.controller = controller

    def predict(self, observation, deterministic: bool = True):
        return self.controller.act(), None


def reference_environment(household: str | None = None) -> dict:
    experiment = load_yaml(EXPERIMENT)
    experiment['household'] = household or experiment['household']
    return environment_settings(experiment, CONTROL_MODE,
                                action_interface(CONTROL_MODE, 'none', 0.0))


def build_controller(name: str, env, environment: dict) -> ReferenceController:
    """Controller ``name`` of ``configs/references.yaml`` for ``env``."""
    settings = load_yaml(REFERENCES)[name]
    settings.pop('label')
    hem, reward = env.unwrapped.hem_env, env.unwrapped.reward_function.params()
    if name == 'thermostat':
        return ThermostatController(hem, **settings)
    source = settings.pop('forecast')
    if source == 'perfect':
        forecast = PerfectForecast(hem)
    elif source == 'profile':
        history = make_env(environment, 'train', seed=0).unwrapped.hem_env.data
        forecast = ProfileForecast(hem, history)
    else:
        raise ValueError(f'unknown forecast {source!r}')
    return MPCController(hem, reward, forecast, **settings)


def evaluate_reference(name: str, output: Path, *, split: str = 'test', household: str | None = None) -> dict:
    environment = reference_environment(household)
    env = make_env(environment, split, seed=environment['evaluation_seed'])
    controller = build_controller(name, env, environment)
    result = evaluate_policy(CommandPolicy(controller), DeviceCommandEnv(env),
                             seed=environment['evaluation_seed'], trace=True)
    identity = {'run_id': f'{environment["household"]}-{name}', 'household': environment['household'], 'method': name,
                'label': load_yaml(REFERENCES)[name]['label'], 'seed': None, 'delta': None}
    if isinstance(controller, MPCController):
        identity['failed_plans'] = controller.failed_plans
    return record_evaluation(Path(output), split, env, environment, result, identity)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name', choices=tuple(load_yaml(REFERENCES)))
    parser.add_argument('--split', default='test', choices=('val', 'test'))
    parser.add_argument('--household', help='home1 to home5 (default: the main home)')
    parser.add_argument('--runs', type=Path, default=RUNS, help='folder of the runs')
    args = parser.parse_args()
    household = args.household or load_yaml(EXPERIMENT)['household']
    metrics = evaluate_reference(args.name, args.runs / f'{household}-{args.name}', split=args.split,
                                household=household)
    shown = ('run_id', 'split', 'failed_plans', 'returns', 'kpis')
    print(json.dumps({key: metrics[key] for key in shown if key in metrics}, indent=2))


if __name__ == '__main__':
    main()
