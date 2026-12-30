"""The controllers without training, under the experiment's command interface."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from hem.mpc_controller import (INPUTS, MPCController, PerfectForecast, ProfileForecast,
                                drawn_since_start)
from pipeline.references import (CommandPolicy, DeviceCommandEnv, reference_environment,
                                build_controller, evaluate_reference)
from pipeline.config import make_env

REGISTERED = ('AC', 'EWH')


def reference_env(split: str = 'val'):
    environment = reference_environment()
    return make_env(environment, split, seed=environment['evaluation_seed'])


def short_mpc(env, forecast=None, hours: float = 3.0) -> MPCController:
    hem = env.hem_env
    return MPCController(hem, env.reward_function.params(), forecast or PerfectForecast(hem),
                         horizon_hours=hours, hold_power_kw=0.1)


class CommandTest(unittest.TestCase):
    def check_commands(self, env, controller, steps: int) -> dict:
        policy, wrapped = CommandPolicy(controller), DeviceCommandEnv(env)
        sent = {device: 0 for device in REGISTERED}
        for _ in range(steps):
            commands, _ = policy.predict(None)
            for device in REGISTERED:
                if commands[device]['control']:
                    sent[device] += 1
                    mode, power = controller.registers.held_command(device)
                    repeat = commands[device]['state_expectation'] == mode and (
                        mode == 0 or abs(commands[device]['power_expectation'] - power) < 1e-9)
                    self.assertFalse(repeat, f'{device} re-sent its held command')
            if not env.state['occupancy_history'][-1]:
                ac = commands['AC']
                self.assertFalse(ac['control'] and ac['state_expectation'] != 0,
                                 'AC switched on in an empty home')
            _, _, _, _, info = wrapped.step(commands)
            corrections = {device: kinds for device, kinds in info['shield']['intervention'].items()
                           if any(kinds.values())}
            self.assertEqual(corrections, {}, 'the command interface had to correct the controller')
        return sent

    def test_thermostat_commands_are_feasible_and_repeats_are_held(self):
        env = reference_env()
        env.reset(seed=0)
        sent = self.check_commands(env, build_controller('thermostat', env, reference_environment()), 3 * 288)
        self.assertTrue(all(sent.values()), sent)

    def test_mpc_commands_are_feasible_and_repeats_are_held(self):
        env = reference_env()
        env.reset(seed=0)
        controller = short_mpc(env)
        self.check_commands(env, controller, 150)
        self.assertEqual(controller.failed_plans, 0)


class MPCTest(unittest.TestCase):
    def test_the_planned_first_step_is_what_the_simulator_executes(self):
        env = reference_env()
        env.reset(seed=0)
        controller = short_mpc(env)
        controller.hold_power_kw = 1e-9      # send the plan unchanged
        errors = []
        for _ in range(120):
            commands = controller.act()
            planned = {key: values[0] for key, values in controller.plan.items()}
            env.step_commands(commands)
            small = any(0 < abs(planned[key]) < 0.02 for key in ('ac', 'ewh'))
            if not small:
                errors.append(abs(planned['indoor'] - env.state['indoor_temperature_history'][-1]))
                self.assertAlmostEqual(planned['ewh'], env.hem_env.EWH.state * env.hem_env.EWH.power, places=5)
        self.assertGreater(len(errors), 50)
        self.assertLess(max(errors), 1e-5)

    def test_full_cooling_is_one_command_while_the_capacity_limit_varies(self):
        env = reference_env()
        env.reset(seed=0)
        hem, controller = env.hem_env, short_mpc(env)
        hem.AC.cooling_capacity = 4.0
        limit = controller._ac_limit(-1)
        self.assertLess(limit, hem.AC.nominal_power)
        self.assertTrue(controller._limited(-1, limit))
        self.assertFalse(controller._limited(-1, 0.5 * limit))
        self.assertFalse(controller._limited(1, hem.AC.nominal_power))
        hem.AC.state, hem.AC.command_power = -1, hem.AC.nominal_power
        self.assertEqual(controller._held('AC'), -limit)

    def test_a_plan_never_heats_and_cools_at_once(self):
        """Free solar surplus would pay for both, as on the morning of the third day."""
        env = reference_env()
        env.reset(seed=0)
        controller, solve, overlap = short_mpc(env), MPCController._linprog, []

        def recorded(cost, rows, bounds, low, high):
            result = solve(cost, rows, bounds, low, high)
            n = min(controller.horizon, env.hem_env.episode_tracker.episode_end_time_step - env.hem_env.time_step)
            overlap.append(np.minimum(result.x[:n], result.x[n:2 * n]).max())
            return result

        controller._linprog = recorded
        for _ in range(3 * 288 // 2):
            env.step_commands(controller.act())
        self.assertLess(np.mean(np.array(overlap) > 1e-6), 0.1)      # the plans before such steps are planned again
        self.assertGreater(len(overlap), 400)

    def test_the_profile_forecast_reads_nothing_beyond_the_next_step(self):
        environment = reference_environment()
        env = reference_env()
        env.reset(seed=0)
        history = make_env(environment, 'train', seed=0).hem_env.data
        forecast = ProfileForecast(env.hem_env, history)
        step, length = 100, 288
        before = forecast(step, length)
        # The draw is known for the current interval only, the other inputs one step further.
        for name, known in (*((name, 2) for name in INPUTS), ('hot_water_draw', 1)):
            forecast.actual.series[name] = forecast.actual.series[name].copy()
            forecast.actual.series[name][step + known:] += 7.0
        after = forecast(step, length)
        for name in INPUTS:
            np.testing.assert_array_equal(before[name], after[name])
            actual = np.asarray(getattr(env.hem_env.data, name), float)[step:step + 2]
            np.testing.assert_array_equal(before[name][:2], actual)
        np.testing.assert_array_equal(before['hot_water_draw'], after['hot_water_draw'])
        self.assertEqual(before['hot_water_draw'][0], env.hem_env.data.hot_water_draw[step])

    def test_the_hot_water_forecast_keeps_the_historical_volume(self):
        environment = reference_environment()
        env = make_env(environment, 'train', seed=0)
        env.reset(seed=0)
        data = env.hem_env.data
        forecast = ProfileForecast(env.hem_env, data)
        expected = sum(rate for _, rate in forecast.draw_classes) * np.asarray(data.occupancy)
        self.assertAlmostEqual(expected.sum() / np.asarray(data.hot_water_draw).sum(), 1.0, delta=0.05)
        self.assertEqual(len(forecast.draw_classes), 4)
        np.testing.assert_array_equal(drawn_since_start(np.array([0., 2, 3, 0, 0, 4, 0])), [0, 2, 5, 0, 0, 4, 0])

    def test_the_plan_reaches_the_end_of_the_episode(self):
        env = reference_env()
        env.reset(seed=0)
        hem = env.hem_env
        hem.episode_tracker.episode_end_time_step = hem.time_step + 20
        controller = short_mpc(env)
        for _ in range(20):
            env.step_commands(controller.act())
        self.assertEqual(controller.failed_plans, 0)


class EvaluationTest(unittest.TestCase):
    def test_evaluation_is_audited_and_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            metrics = evaluate_reference('thermostat', Path(directory), split='val')
            self.assertEqual(metrics['audit']['status'], 'passed')
            self.assertEqual(metrics['method'], 'thermostat')
            self.assertTrue((Path(directory) / 'val_metrics.json').exists())
            self.assertTrue((Path(directory) / 'val_trace.csv.gz').exists())


if __name__ == '__main__':
    unittest.main()
