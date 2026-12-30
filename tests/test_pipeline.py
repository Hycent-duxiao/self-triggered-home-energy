"""Run configurations, and training and evaluation of every method."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hem.decision_period import NEXT
from pipeline.config import EXPERIMENT, METHODS as CONFIGS, evaluation_start_dates, load_yaml, resolve
from pipeline.evaluate import ORDERS, GivenIntervals, evaluate_each_interval, evaluate_run, evaluate_shuffled
from pipeline.evaluation import evaluate_policy
from pipeline.policies import save_policy
from pipeline.study import study_runs
from pipeline.train import build_env, make_model, train

METHODS = tuple(load_yaml(CONFIGS)['methods'])
BASELINES = ('every_step_sac', 'trigger_sac', 'taac', 'hybrid_sac', 'da_ac')
SMALL = {'warmup_steps': 40, 'base_steps_per_update': 4, 'batch_size': 8, 'buffer_size': 200}
torch.set_num_threads(1)


def small(method: str) -> dict:
    return {**SMALL, 'uniform_exploration_steps': 20} if method.startswith('da_ac') else dict(SMALL)


def flat(value, prefix=''):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flat(item, f'{prefix}{key}.').items()}
    return {prefix[:-1]: value}


def differences(run: dict, other: dict) -> set[str]:
    run, other = flat(run), flat(other)
    return ({k for k in run.keys() | other.keys() if run.get(k) != other.get(k)}
            - {'run_id', 'method', 'label'})


class ConfigTest(unittest.TestCase):
    def test_the_study_has_every_run_that_the_paper_reports(self):
        with tempfile.TemporaryDirectory() as empty:      # no finished run, so nothing is selected yet
            sizes = {name: tuple(map(len, study_runs([name], runs=Path(empty))))
                     for name in load_yaml(EXPERIMENT)['study']['batches']}
        self.assertEqual(sizes, {'main': (100, 0), 'variants': (130, 0), 'controls': (0, 20), 'command_cost': (20, 20),
                                 'homes': (20, 40)})

    def test_the_deadband_is_placed_as_declared(self):
        def widths(method, delta=None):
            interface = resolve(method, 0, delta)['environment']['action_interface']
            self.assertTrue(interface['runtime_shield'])
            # The masked interface offers no command that repeats the current one; elsewhere the deadband retains it.
            hybrid = resolve(method, 0, delta)['environment']['control_mode'] == 'masked_hybrid'
            self.assertEqual(interface['runtime_alias_filter'], hybrid or interface['runtime_deadband_fraction'] > 0)
            return interface['policy_deadband_fraction'], interface['runtime_deadband_fraction']
        self.assertEqual(widths('st_mhsac'), (0.03, 0.03))
        self.assertEqual(widths('st_mhsac', 0.1), (0.1, 0.1))
        self.assertEqual(widths('st_mhsac', 0.0), (0.0, 0.0))
        self.assertEqual(widths('propose_then_filter'), (None, 0.03))
        for method in BASELINES[1:]:
            self.assertEqual(widths(method), (None, 0.0))
            self.assertEqual(widths(method, 0.03), (None, 0.03))
        with self.assertRaises(ValueError):
            resolve('every_step_sac', 0, 0.03)

    def test_a_variant_changes_only_what_it_names(self):
        ours, interface = resolve('st_mhsac', 0), 'environment.action_interface.'
        for method, keys in {
                **{f'fixed_{minutes}': {'environment.timing.chosen'} for minutes in (5, 15, 30, 60)},
                'independent_commands': {'algorithm.kwargs.conditional_commands'},
                'no_decision_cost': {'environment.timing.decision_cost'},
                'unweighted_entropy': {'algorithm.kwargs.duration_entropy'},
                'equal_entropy': {'algorithm.kwargs.equal_entropy'},
                'propose_then_filter': {interface + 'policy_deadband_fraction', 'algorithm.kwargs.critic_input'}}.items():
            self.assertEqual(differences(ours, resolve(method, 0)), keys, method)
        for delta in (0.0, 0.1):
            self.assertEqual(differences(ours, resolve('st_mhsac', 0, delta)), {
                'delta', interface + 'policy_deadband_fraction', interface + 'runtime_deadband_fraction'})
        self.assertEqual(resolve('fixed_15', 0)['environment']['timing'],
                         {'chosen': [3], 'decision_cost': 0.1, 'gamma': 0.99})

    def test_another_weight_of_the_command_cost_changes_nothing_else(self):
        weight = 'environment.reward.DISPATCH_WEIGHT'
        for w in (0.025, 0.05, 0.2, 0.4):
            ours, baseline = resolve(f'st_mhsac_command_{w}', 0), resolve(f'hybrid_sac_command_{w}', 0, 0.03)
            self.assertEqual(differences(resolve('st_mhsac', 0), ours), {weight, 'environment.timing.decision_cost'})
            self.assertEqual(differences(resolve('hybrid_sac', 0, 0.03), baseline), {weight})
            self.assertEqual((ours['environment']['reward']['DISPATCH_WEIGHT'], ours['environment']['timing']['decision_cost'],
                              baseline['environment']['reward']['DISPATCH_WEIGHT']), (w, w, w))

    def test_a_control_changes_one_setting_of_its_baseline(self):
        run = resolve('hybrid_sac', 0)
        self.assertEqual(differences(run, resolve('hybrid_sac_15min', 0)), {'environment.timing.fixed', 'environment.timing.gamma'})
        self.assertEqual(resolve('hybrid_sac_15min', 0)['environment']['timing'], {'fixed': 3, 'gamma': 0.99})
        self.assertEqual(differences(run, resolve('hybrid_sac_each_step', 0)), {'algorithm.kwargs.base_steps_per_update'})

    def test_all_methods_share_the_settings(self):
        """The same home, data, reward, training length, update rate, network and learning rate."""
        for method in BASELINES:
            found = differences(resolve('st_mhsac', 0), resolve(method, 0))
            allowed = ('environment.control_mode', 'environment.action_interface', 'environment.timing', 'delta',
                       'algorithm.name', 'algorithm.kwargs')
            self.assertTrue(all(key.startswith(allowed) for key in found), found)
            shared = {'learning_rate': 1e-4, 'tau': 0.005, 'base_steps_per_update': 4}
            kwargs = resolve(method, 0)['algorithm']['kwargs']
            self.assertEqual({key: kwargs[key] for key in shared}, shared)


class EndToEndTest(unittest.TestCase):
    def trains_selects_and_passes_the_audit(self, method):
        with tempfile.TemporaryDirectory() as tmp:
            run, folder = resolve(method, 0), Path(tmp) / 'run'
            run['training'].update(evaluation_interval=300)
            record = train(run, folder, total_steps=300, **small(method))
            self.assertTrue(record['finished'] and 300 <= record['steps'][-1] < 312)
            metrics = evaluate_run(folder, split='val')
            self.assertEqual(metrics['audit']['status'], 'passed')
            self.assertEqual(metrics['weeks'], run['environment']['weeks']['val'])
            self.assertAlmostEqual(np.mean(metrics['returns']), max(record['returns']), places=6)      # the policy that was kept
            self.assertTrue(0 < metrics['decision_rate'] <= 1)
            self.assertTrue((folder / 'val_trace.csv.gz').exists())

    def test_the_test_weeks_are_those_of_the_paper(self):
        for home in ('home1', 'home2', 'home3', 'home4', 'home5'):
            env = build_env(resolve('st_mhsac', 0, household=home), 'test')
            self.assertEqual(evaluation_start_dates(env.unwrapped),
                             ['2016-08-30', '2016-09-06', '2016-09-13', '2016-09-20'])


class GivenIntervalTest(unittest.TestCase):
    """The evaluations of ST-MHSAC with intervals that it did not choose: in random order, and each in turn."""

    def interval_dependent_model(self, run):
        """An untrained actor gives every interval the same commands; this one does not."""
        model = make_model(run, build_env(run, 'train'), **SMALL)
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for head in (model.actor.component_logits, model.actor.power_mean):
                head.weight.normal_(0, .3, generator=generator)
        return model

    def test_each_interval_is_offered_at_every_decision_in_an_occupied_home(self):
        run = resolve('st_mhsac', 0)
        model = self.interval_dependent_model(run)
        with tempfile.TemporaryDirectory() as tmp:
            save_policy(model, Path(tmp) / 'policy.npz')
            for name, content in (('run', run), ('validation', {'finished': True})):
                (Path(tmp) / f'{name}.json').write_text(json.dumps(content))
            evaluate_each_interval(Path(tmp), split='val')
            table = pd.read_csv(Path(tmp) / 'val_each_interval.csv.gz')
        self.assertEqual(list(table.columns), ['week', 'temperature_error', *map(str, range(5, 61, 5))])
        powers = table.to_numpy()[:, 2:]

        # With the interval that the policy chose, the power is the one that the ordinary evaluation puts in force.
        env = build_env(run, 'val')
        trace = evaluate_policy(model, env, seed=42, trace=True)['trace'].reset_index(drop=True)
        decided = trace.index[trace['decision'] == 1]                # the first base step of a decision ...
        decided = decided[trace['occupancy'][decided - 1] > 0]       # ... taken in the state before it
        before, after = trace.loc[decided - 1], trace.loc[decided]
        self.assertEqual((len(table), sorted(set(table['week']))), (len(decided), [0, 1, 2, 3]))
        np.testing.assert_allclose(table['temperature_error'], before['indoor_temperature'].to_numpy()
                                   - before['target_temperature'].to_numpy(), atol=1e-9)
        np.testing.assert_allclose(powers[np.arange(len(table)), after['interval'].to_numpy(int) - 1],
                                   -after['AC_state'].to_numpy() * after['AC_command_power'].to_numpy() / 6.27, atol=1e-6)

        # With any other interval, it is the command that the actor computes for it.
        layout, row, different, labels = env.hybrid_layout, 0, 0, set()
        obs, _ = env.reset(seed=42)
        while row < 100:
            state = env.unwrapped.state
            if state['occupancy_history'][-1] > 0:
                held = -state['AC_state_history'][-1] * state['AC_command_power_history'][-1] / 6.27
                with torch.no_grad():
                    actions = model.actor.commands(torch.as_tensor(obs).repeat(12, 1), torch.arange(12),
                                                   deterministic=True)['action'].numpy()
                fraction = (actions[:, layout.n_factors] + 1) / 2
                label = [layout.decode_branch(value, 4) for value in actions[:, 0]]      # HOLD, off, cool, heat
                expected = np.choose(label, [np.full(12, held), np.zeros(12), fraction, -fraction])
                np.testing.assert_allclose(powers[row], expected, atol=1e-6)
                different += np.ptp(expected) > .01
                labels |= set(label)
                row += 1
            obs, *_ = env.step(model.predict(obs, deterministic=True)[0])
        self.assertGreater(different, 50)
        self.assertGreaterEqual(labels, {0, 1, 2})

    def test_the_policy_takes_the_given_intervals_with_the_commands_for_them(self):
        run = resolve('st_mhsac', 0)
        model = self.interval_dependent_model(run)
        env = build_env(run, 'val')
        env.unwrapped.hem_env.episode_time_steps = env.unwrapped.hem_env.episode_time_steps[:2]
        chosen = evaluate_policy(model, env, seed=42)['intervals']
        shuffled = GivenIntervals(env, chosen, np.random.default_rng(1))
        used = [[], []]
        layout = env.hybrid_layout
        for episode in range(2):
            obs, _ = shuffled.reset(seed=42) if episode == 0 else shuffled.reset()
            done = False
            while not done:
                self.assertEqual(obs[-12:].sum(), 1)
                interval = int(np.argmax(obs[-12:]))
                action, _ = model.predict(obs, deterministic=True)
                with torch.no_grad():       # the commands that the policy would send with this interval
                    plain = np.concatenate((obs[:-12], np.ones(12, np.float32)))
                    expected = model.actor.commands(torch.as_tensor(plain[None]), torch.tensor([interval]),
                                                    deterministic=True)['action'][0]
                np.testing.assert_allclose(action, expected.numpy(), atol=1e-6)
                self.assertEqual(layout.decode_branch(action[layout.index[NEXT]], 12), interval)
                obs, _, done, _, info = shuffled.step(action)
                used[episode].append(info['decision_interval'])
        for order, sequence in zip(used, chosen):
            count = min(len(order), len(sequence))
            self.assertGreater(count, 100)
            self.assertNotEqual(order[:count], sequence[:count])
            if len(order) >= len(sequence):     # each interval once before any is used again
                self.assertEqual(sorted(order[:count]), sorted(sequence))

    def test_the_result_pools_all_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, folder = resolve('st_mhsac', 0), Path(tmp) / 'run'
            run['training'].update(evaluation_interval=300)
            train(run, folder, total_steps=300, **SMALL)
            metrics = evaluate_shuffled(folder, split='val')
        self.assertEqual(np.shape(metrics['returns']), (ORDERS, 4))
        self.assertAlmostEqual(metrics['kpis']['return'], np.mean(metrics['returns']), places=6)
        self.assertEqual(metrics['audit']['status'], 'passed')


def add_tests(case, check: str, methods) -> None:
    """One test per method, so that the slow checks can run in separate processes."""
    for method in methods:
        setattr(case, f'test_{method}_{check}', lambda self, m=method: getattr(self, check)(m))


add_tests(EndToEndTest, 'trains_selects_and_passes_the_audit',
          [method for method in METHODS if not method.endswith('_each_step')])


if __name__ == '__main__':
    unittest.main()
