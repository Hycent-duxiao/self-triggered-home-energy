"""Environment contracts: timing, episodes, reward, masks, shield, deadband and laundry queue."""

import unittest
from types import SimpleNamespace

import numpy as np
from stable_baselines3 import SAC

from hem.layout import LAYOUT
from hem_world.ami import AMI
from hem_world.laundry import LaundryTracker
from hem.kpi import episode_totals, summarize
from hem.shield import HEMActionConstraints
from tests.support import HOURS, command, household_env, hybrid_action

MASK, META = LAYOUT.mask_dim, LAYOUT.deadband_dim
EPISODE_STEPS = 7 * 24 * 60 // 5


def run_episode(env, action):
    env.reset()
    total, steps, done = 0.0, 0, False
    while not done:
        _, reward, terminated, truncated, _ = env.step(action(steps) if callable(action) else action)
        total += reward
        steps += 1
        done = terminated or truncated
        if not done:
            assert steps < EPISODE_STEPS
    return total, steps, terminated, truncated


class EpisodeTest(unittest.TestCase):
    def test_a_week_has_2016_transitions_and_terminates_with_the_settlement(self):
        env = household_env()
        total, steps, terminated, truncated = run_episode(env, hybrid_action())
        self.assertEqual((steps, terminated, truncated), (EPISODE_STEPS, True, False))
        recorded = sum(sum(values) for values in env.reward_history.values())
        self.assertAlmostEqual(total, recorded, places=8)
        settlement = env.reward_history['settlement']
        self.assertTrue(all(value == 0 for value in settlement[:-1]))

    def test_cost_uses_the_price_at_the_left_end_of_the_interval(self):
        env = household_env()
        env.reset()
        buffer = env.state
        for _ in range(288):
            left_price = buffer['electrical_price_history'][-1]
            env.step(hybrid_action())
            if buffer['electrical_price_history'][-1] != left_price:
                break
        else:
            self.fail('no price change within a day')
        self.assertEqual(buffer['interval_electrical_price_history'][-1], left_price)
        self.assertAlmostEqual(buffer['home_electrical_cost_history'][-1],
                               buffer['home_electrical_consumption_history'][-1] * left_price)
        before = env.reward_function.components(buffer)['grid']
        buffer['electrical_price_history'][-1] += 1000.0
        self.assertEqual(env.reward_function.components(buffer)['grid'], before)

    def test_evaluation_windows_keep_the_two_validation_blocks_apart(self):
        env = household_env()
        windows = env.hem_env.episode_time_steps
        self.assertEqual(windows, [(0, 2016), (2016, 4032), (4033, 6049), (6049, 8065)])
        tracker = env.hem_env.episode_tracker
        visited = []
        for _ in range(5):
            env.reset()
            visited.append((tracker.episode_start_time_step, tracker.episode_end_time_step))
        self.assertEqual(visited, windows + windows[:1])

    def test_evaluation_initial_states_do_not_depend_on_the_training_seed(self):
        first, _ = household_env(seed=0).reset()
        second, _ = household_env(seed=4).reset()
        np.testing.assert_array_equal(first, second)
        training = household_env(split='train', seed=0)
        a, _ = training.reset(seed=1)
        b, _ = training.reset(seed=1)
        np.testing.assert_array_equal(a, b)

    def test_forecasts_hold_at_the_end_of_a_data_segment(self):
        ami = object.__new__(AMI)
        ami._segment_ends = {2, 7}
        self.assertEqual([ami._forecast_index(t) for t in (1, 2, 3, 7)], [2, 2, 4, 7])
        ami._segment_ends = {7}
        self.assertEqual([ami._forecast_index(t) for t in (2, 7)], [3, 7])

    def test_the_last_transition_does_not_bootstrap(self):
        env = household_env('every_step_sac', split='train')
        env.hem_env.episode_time_steps = 2
        model = SAC('MlpPolicy', env, learning_starts=10, buffer_size=16, seed=0, device='cpu',
                    policy_kwargs={'net_arch': [8]})
        model.learn(2)
        replay = model.replay_buffer
        self.assertEqual((replay.dones[1, 0], replay.timeouts[1, 0]), (1.0, 0.0))
        index = env.hem_env.AMI.observation_variables.index('episode_remaining_steps')
        self.assertEqual(replay.next_observations[1, 0, index], 0.0)


class MaskedHybridInterfaceTest(unittest.TestCase):
    def test_observation_ends_with_the_deadband_metadata_and_the_masks(self):
        env = household_env('hybrid_sac')
        observation, _ = env.reset()
        self.assertEqual(env.action_space.shape, (LAYOUT.action_dim,))
        self.assertEqual(observation.shape[0], len(env.hem_env.AMI.observation_variables) + META + MASK)
        np.testing.assert_array_equal(observation[-MASK - META:-MASK], np.zeros(META))
        mask = observation[-MASK:]
        self.assertTrue(all(mask[s].sum() >= 1 for s in LAYOUT.mask_slices.values()))
        # At reset every device is off: re-sending off is an alias of HOLD, and the WM
        # cannot start without a pending task.
        np.testing.assert_array_equal(mask[LAYOUT.mask_slices['AC']], [1, 0, 1, 1])
        np.testing.assert_array_equal(mask[LAYOUT.mask_slices['WM']], [1, 0, 0])
        np.testing.assert_array_equal(mask[LAYOUT.mask_slices['EWH']], [1, 0, 1])
        self.assertFalse(hasattr(env.hem_env, 'shield'))  # the simulator never filters actions

    def test_an_empty_home_forces_the_running_ac_off_before_sampling(self):
        env = household_env('hybrid_sac')
        env.reset()
        env.state['occupancy_history'][-1] = 0
        env.hem_env.AC.state = 1
        mask = env._observe()[-MASK:]
        np.testing.assert_array_equal(mask[LAYOUT.mask_slices['AC']], [0, 1, 0, 0])
        env.step(hybrid_action({'AC': 1}))
        self.assertEqual(env.shield.stats['AC']['overwrite'] + env.shield.stats['AC']['forced_dispatch'], 0)
        self.assertEqual(env.hem_env.AC.state, 0)

    def test_without_masks_the_runtime_shield_still_enforces_safety(self):
        env = household_env('hybrid_sac', interface={'policy_feasibility_mask': False, 'policy_alias_mask': False})
        env.reset()
        env.state['occupancy_history'][-1] = 0
        np.testing.assert_array_equal(env._observe()[-MASK:], np.ones(MASK))
        env.step(hybrid_action({'AC': 3}, {'AC': 1.0}))
        self.assertEqual(env.shield.last_proposed_action['AC']['state_expectation'], 1)
        self.assertEqual(env.shield.last_executed_action['AC']['state_expectation'], 0)
        self.assertEqual(env.shield.stats['AC']['overwrite'], 1)

    def test_the_policy_input_is_normalized_and_resolves_the_comfort_error(self):
        for method in (None, 'st_mhsac', 'taac'):
            env = household_env(method)
            observation, _ = env.reset()
            offsets, scales = env.get_wrapper_attr('observation_normalization')()
            self.assertEqual(offsets.shape, observation.shape)
            self.assertLess(np.abs((observation - offsets) / scales).max(), 10.0)
            names, state = env.unwrapped.hem_env.AMI.observation_variables, env.unwrapped.state
            index = names.index('temperature_error')
            self.assertAlmostEqual((observation[index] - offsets[index]) / scales[index], state[
                'indoor_temperature_history'][-1] - state['target_temperature_history'][-1], places=4)

    def test_held_ewh_power_register_is_observable(self):
        env = household_env('every_step_sac')
        env.reset()
        names = env.hem_env.AMI.observation_variables
        # Score layout: AC (off, off, heat scores + power), WM (2), EWH (2 + power).
        action = np.array([-1, 1, -1, -1, 1, -1, -1, 1, 1], dtype=np.float32)
        observation, *_ = env.step(action)
        self.assertAlmostEqual(observation[names.index('EWH_command_power')], env.hem_env.EWH.nominal_power, places=5)


class DeadbandTest(unittest.TestCase):
    def test_metadata_marks_the_gap_around_the_held_power(self):
        env = household_env(delta=0.02)
        env.reset()
        tank = env.hem_env.EWH
        tank.reset(temperature=tank.max_temperature - 0.1)
        rated = tank.nominal_power
        tank.update(command(1, rated))
        self.assertLess(tank.power, tank.command_power)  # clipped by the temperature limit
        metadata = env.action_constraints.continuous_deadband_metadata(0.02)
        heat = LAYOUT.head_of[(LAYOUT.index['EWH'], 2)]
        # The gap is centred on the held register (rated power), not on the clipped power; the AC
        # is off, so its heads have no gap.
        np.testing.assert_allclose(metadata[2 * heat:2 * heat + 2], [0.98, 1.0], atol=1e-7)
        self.assertEqual(np.count_nonzero(metadata), 2)
        # A deadband of zero width still separates less from more power; without a deadband there is no gap.
        tank.update(command(1, 0.6 * rated))
        metadata = env.action_constraints.continuous_deadband_metadata(0.0)
        np.testing.assert_allclose(metadata[2 * heat:2 * heat + 2], [0.6, 0.6], atol=1e-7)
        self.assertEqual(np.count_nonzero(metadata), 2)
        self.assertFalse(env.action_constraints.continuous_deadband_metadata(None).any())
        tank.update(command(1, rated))
        for proposal, held in ((command(1, 0.99 * rated), 1), (command(1, 0.96 * rated), 0), (command(0), 0)):
            action = {key: dict(value, control=0) for key, value in env.hem_env.init_action.items()}
            action['EWH'] = dict(proposal, control=1)
            executed, intervention = env.action_constraints.project(
                action, canonicalize_aliases=True, deadband_fraction=0.02)
            self.assertEqual(intervention['EWH']['deadband_hold'], held, proposal)
            self.assertEqual(executed['EWH']['control'], 1 - held, proposal)

    def test_the_runtime_filter_holds_a_small_ac_update(self):
        env = household_env(delta=0.02)
        env.reset()
        env.state['occupancy_history'][-1] = 1
        env.hem_env.AC.state, env.hem_env.AC.command_power = 1, 1.0
        env.step(hybrid_action({'AC': 3}, {'AC': 2 * 0.99 / env.hem_env.AC.nominal_power - 1}))
        self.assertEqual(env.shield.last_proposed_action['AC']['control'], 1)
        self.assertEqual(env.shield.last_executed_action['AC']['control'], 0)
        self.assertEqual(env.shield.last_intervention['AC']['deadband_hold'], 1)

    def test_a_filter_behind_the_policy_retains_every_repeated_command(self):
        """OFF to a device that is off changes nothing; without the deadband it is sent and charged, as proposed."""
        off = np.array([-1, 1, 0, 1, 0, 0, -1, 1, 1, 0, -1, 1, 1, 0, 0], np.float32)     # gate, mode scores, power
        cool, start = off.copy(), off.copy()
        cool[2:5], start[8:10] = (1, 0, 0), (0, 1)
        for delta, sent in ((None, 1), (0.03, 0)):
            for occupied, action in ((1, off), (0, off), (0, cool), (1, start)):         # no laundry task is pending
                env = household_env('trigger_sac', delta=delta)
                env.reset()
                env.state['occupancy_history'][-1] = occupied
                env.step(action)
                executed = env.shield.last_executed_action
                self.assertEqual([executed[device]['control'] for device in ('AC', 'WM', 'EWH')], [sent] * 3)
                self.assertEqual((env.hem_env.AC.state, env.hem_env.WM.state, env.hem_env.EWH.command_state), (0, 0, 0))
                self.assertAlmostEqual(env.reward_history['command'][-1], -.1 * 3 * sent)
        env = household_env('trigger_sac', delta=0.03)      # a new mode is sent
        env.reset()
        env.state['occupancy_history'][-1] = 1
        env.step(cool)
        self.assertEqual((env.shield.last_executed_action['AC']['control'], env.hem_env.AC.state), (1, -1))

    def test_the_capacity_limit_does_not_move_the_held_command(self):
        """On a mild day the AC draws less than it was told; HOLD and the deadband follow the command."""
        env = household_env()
        env.reset()
        hem = env.hem_env
        hem.AC.cooling_capacity = 1.0
        env.state['occupancy_history'][-1] = 1
        env.step(hybrid_action({'AC': 2}, {'AC': 1.0}))
        rated = hem.AC.nominal_power
        self.assertLess(hem.AC.power, 0.5 * rated)
        self.assertEqual(env.action_constraints.held_command('AC'), (-1, rated))
        cool = LAYOUT.head_of[(LAYOUT.index['AC'], 2)]
        np.testing.assert_allclose(env.action_constraints.continuous_deadband_metadata(0.03)[2 * cool:2 * cool + 2],
                                   [0.97, 1.0], atol=1e-6)
        self.assertEqual(env.state['AC_command_power_history'][-1], rated)
        for value, held in ((0.98, 1), (0.5, 0)):
            action = {key: dict(command, control=0) for key, command in hem.init_action.items()}
            action['AC'] = {'control': 1, 'state_expectation': -1, 'power_expectation': value * rated}
            env.state['occupancy_history'][-1] = 1
            _, intervention = env.action_constraints.project(action, canonicalize_aliases=True, deadband_fraction=0.03)
            self.assertEqual(intervention['AC']['deadband_hold'], held, value)

    def test_with_filtered_proposals_the_policy_sees_no_gap_but_the_same_alias_masks(self):
        env = household_env('propose_then_filter')
        observation = env.reset()[0][:-len(env.intervals)]   # without the masks of NEXT
        np.testing.assert_array_equal(observation[-MASK - META:-MASK], np.zeros(META))
        mask = observation[-MASK:]
        for device in LAYOUT.names:
            self.assertEqual(mask[LAYOUT.mask_slices[device]][1], 0, device)


class TankInterfaceTest(unittest.TestCase):
    def test_the_draw_in_the_observation_is_the_one_of_the_next_interval(self):
        env = household_env()
        observation, _ = env.reset()
        index = env.hem_env.AMI.observation_variables.index('EWH_draw_l')
        drawn = 0.0
        for _ in range(288):
            announced = observation[index]
            observation, *_ = env.step(hybrid_action())
            self.assertAlmostEqual(env.hem_env.EWH.draw_l, announced, places=4)
            drawn += announced
        self.assertGreater(drawn, 0.0)

    def test_a_heat_deficit_at_the_end_is_settled_in_cost_and_return(self):
        for branch, deficit in ((0, True), (2, False)):  # never heated, always heated
            env = household_env()
            total, *_ = run_episode(env, lambda step: hybrid_action({'EWH': branch if step == 0 else 0}, {'EWH': 1.0}))
            buffer = env.state
            start, end = buffer['EWH_energy_history'][0], buffer['EWH_energy_history'][-1]
            debit = max(0.0, start - end) / 0.98 * env.hem_env.config['EWH_SETTLEMENT_PRICE_PER_KWH']
            self.assertEqual(debit > 0, deficit)
            self.assertAlmostEqual(sum(buffer['EWH_settlement_cost_history']), debit, places=10)
            net = np.asarray(buffer['home_electrical_power_history'][1:])
            imported = float((np.clip(net, 0, None) * HOURS * np.asarray(buffer['interval_electrical_price_history'][1:])).sum())
            kpis = summarize([episode_totals(env)])
            self.assertAlmostEqual(kpis['cost_cents_per_hour'] * 168, imported + debit, places=8)
            self.assertAlmostEqual(kpis['return'], total, places=7)


class LaundryQueueTest(unittest.TestCase):
    def test_a_start_at_the_left_end_cannot_serve_a_task_arriving_at_the_right_end(self):
        tracker = LaundryTracker(5, 4)
        tracker.register_arrival(False, 0, 10)
        self.assertFalse(tracker.register_service_start(10))
        tracker.register_arrival(True, 30, 11)
        self.assertEqual((tracker.total_count, tracker.served_count, len(tracker.pending_demands)), (1, 0, 1))

    def test_lateness_is_measured_against_the_allowed_wait(self):
        tracker = LaundryTracker(5, 4)
        tracker.register_arrival(True, 25, 100)
        self.assertTrue(tracker.register_service_start(105))  # exactly at the deadline
        tracker.register_arrival(True, 5, 200)
        self.assertEqual(tracker.snapshot(202)['delayed_duration'], 1.0)
        self.assertTrue(tracker.register_service_start(203))
        self.assertEqual(tracker.service_delays, [0.0, 10.0])
        self.assertEqual((tracker.served_count, tracker.on_time_count), (2, 1))

    def test_a_pending_task_counts_as_resolved_only_after_its_deadline(self):
        tracker = LaundryTracker(5, 4)
        tracker.register_arrival(True, 30, 100)
        tracker.snapshot(104)
        self.assertEqual(tracker.resolved_count, 0)
        tracker.snapshot(107)
        self.assertEqual(tracker.resolved_count, 1)

    def test_the_observation_holds_the_padded_queue_and_overflow_fails(self):
        tracker = LaundryTracker(5, 4)
        tracker.register_arrival(True, 10, 0)
        tracker.register_arrival(True, 20, 2)
        state = tracker.snapshot(3)
        self.assertEqual((state['pending_count'], state['deadline_slacks']), (2, [-5.0, 15.0, 0.0, 0.0]))
        small = LaundryTracker(5, 1)
        small.register_arrival(True, 10, 0)
        with self.assertRaises(OverflowError):
            small.register_arrival(True, 10, 2)

    def test_the_shield_allows_a_start_only_for_a_pending_task(self):
        def project(tracker, remaining=0):
            system = SimpleNamespace(AMI=SimpleNamespace(running_buffer={'occupancy_history': [1]},
                                                         laundry_tracker=tracker),
                                     AC=SimpleNamespace(state=0), WM=SimpleNamespace(remaining_cycle_minutes=remaining))
            start = {'AC': {'control': 0, 'state_expectation': 0, 'power_expectation': 0},
                     'WM': {'control': 1, 'state_expectation': 1, 'power_expectation': 1.2},
                     'EWH': {'control': 0, 'state_expectation': 0, 'power_expectation': 0}}
            return HEMActionConstraints(system).project(start, canonicalize_aliases=False, deadband_fraction=0.0)

        pending = LaundryTracker(5, 4)
        pending.register_arrival(True, 5, 100)
        self.assertEqual(project(pending)[1]['WM']['overwrite'], 0)
        self.assertEqual(project(LaundryTracker(5, 4))[1]['WM']['overwrite'], 1)
        self.assertEqual(project(LaundryTracker(5, 4), remaining=20)[1]['WM']['overwrite'], 0)

    def test_a_task_is_observed_and_served_through_the_environment(self):
        env = household_env('every_step_sac')
        env.reset()
        hem = env.hem_env
        start, stop = hem.time_step, hem.episode_tracker.episode_end_time_step + 1
        demand = np.asarray(hem.data.laundry_demand[start:stop])
        rise = int(np.flatnonzero((demand == 1) & (np.r_[0, demand[:-1]] == 0))[0])

        def action(wm_on):  # AC off, WM on or off, EWH off
            wm = [-1, 1] if wm_on else [1, -1]
            return np.array([-1, 1, -1, -1, *wm, 1, -1, -1], dtype=np.float32)

        for _ in range(rise):
            env.step(action(False))
        pending = hem.AMI.observation_variables.index('laundry_pending_count')
        self.assertEqual(len(hem.AMI.laundry_tracker.pending_demands), 1)
        observation, *_ = env.step(action(True))
        self.assertEqual((hem.WM.state, hem.AMI.laundry_tracker.served_count, observation[pending]), (1, 1, 0))


if __name__ == '__main__':
    unittest.main()
