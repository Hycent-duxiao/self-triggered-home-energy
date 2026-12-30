"""The variants without retention: every device receives a command at every decision (``retention: false``)."""

import unittest

import numpy as np
import torch as th

from hem.decision_period import ChosenInterval
from hem.layout import LAYOUT
from pipeline.config import make_env, resolve
from pipeline.evaluation import evaluate_policy
from pipeline.train import build_env, make_model
from tests import test_pipeline, test_st_mhsac as equations
from tests.support import household_env

th.set_num_threads(1)
CONTROL, OURS = 'fixed_15_no_retention', 'fixed_15'
DEVICES = ('AC', 'WM', 'EWH')


def split_masks(observation, intervals):
    """Masks of every device at the end of an observation with ``intervals`` entries of NEXT."""
    masks = observation[len(observation) - LAYOUT.mask_dim - intervals:len(observation) - intervals]
    return {device: masks[LAYOUT.mask_slices[device]] for device in DEVICES}


def randomized(method, seed=0, split='train'):
    """A model of ``method`` whose commands depend on the state, and its run."""
    run = resolve(method, seed)
    model = make_model(run, build_env(run, split))
    generator = th.Generator().manual_seed(seed)
    with th.no_grad():
        for head in (model.actor.component_logits, model.actor.power_mean):
            head.weight.normal_(0, .3, generator=generator)
    return model, run


class ChoicesTest(unittest.TestCase):
    def test_hold_is_left_only_while_a_washing_cycle_runs(self):
        """Every other label is offered as with retention, and the repeat of a command in the place of HOLD."""
        model, run = randomized(CONTROL)
        env, seen = build_env(run, 'train'), {'AC off': 0, 'AC on': 0, 'away': 0, 'cycle': 0, 'task': 0, 'EWH on': 0}
        for episode in range(6):
            obs, _ = env.reset(seed=episode)
            done = False
            while not done:
                raw = env.unwrapped
                masks, usual = split_masks(obs, 1), raw.action_constraints.hybrid_branch_masks()
                running = raw.hem_env.WM.remaining_cycle_minutes > 0
                for device in DEVICES:
                    mask, offered = masks[device].astype(bool), usual[device].astype(bool)
                    if device == 'WM' and running:
                        np.testing.assert_array_equal(mask, [True, False, False])
                        continue
                    self.assertFalse(mask[0], device)
                    # With retention, the repeat of OFF is not offered because it is HOLD.
                    np.testing.assert_array_equal(mask[2:], offered[2:], device)
                    self.assertTrue(mask[1], device)
                    self.assertEqual(offered[1], {'AC': raw.hem_env.AC.state != 0, 'WM': False,
                                                  'EWH': raw.hem_env.EWH.command_state != 0}[device], device)
                self.assertFalse(obs[-LAYOUT.observation_tail_dim - 1:-LAYOUT.mask_dim - 1].any())    # no deadband
                away = raw.state['occupancy_history'][-1] == 0
                seen['AC off'] += raw.hem_env.AC.state == 0
                seen['AC on'] += raw.hem_env.AC.state != 0
                seen['away'] += away
                seen['cycle'] += running
                seen['task'] += bool(masks['WM'][2])
                seen['EWH on'] += raw.hem_env.EWH.command_state != 0
                if away:
                    np.testing.assert_array_equal(masks['AC'], [0, 1, 0, 0])
                obs, _, done, _, _ = env.step(model.predict(obs)[0])
        self.assertTrue(all(count > 10 for count in seen.values()), seen)

    def test_probabilities_follow_the_equations_with_hold_masked(self):
        """The policy of Section 4 written a second time (tests/test_st_mhsac.py), on states without retention."""
        th.manual_seed(1)
        interface = {'policy_retention': False, 'policy_alias_mask': False, 'policy_deadband_fraction': None,
                     'runtime_deadband_fraction': 0.}
        intervals = equations.INTERVALS
        env = ChosenInterval(household_env(interface=interface), intervals, gamma=.99, decision_cost=.1)
        model = equations.make(env, critic_input='proposed')
        obs = equations.states(model)
        equations.PolicyTest.check_probabilities(self, model, obs)
        masks = obs[:, -10 - len(intervals):-len(intervals)] > .5
        with th.no_grad():
            sample = model.actor.commands(obs, th.zeros(len(obs), dtype=th.long))
        for device, name in ((0, 'AC'), (2, 'EWH')):
            self.assertFalse(sample['probabilities'][device][:, 0].any(), name)       # HOLD
        # A power is chosen from its whole range, also next to the current power: one range per label.
        self.assertFalse(sample['probabilities'][0][:, [2, 4]].any())
        self.assertFalse(sample['probabilities'][2][:, 2].any())
        self.assertGreater(masks[:, 2].sum(), 10)

    def test_the_configuration_differs_from_the_fixed_interval_in_retention_alone(self):
        interface = 'environment.action_interface.'
        self.assertEqual(test_pipeline.differences(resolve(OURS, 0), resolve(CONTROL, 0)), {
            'delta', interface + 'policy_retention', interface + 'policy_alias_mask', interface + 'policy_deadband_fraction',
            interface + 'runtime_deadband_fraction', 'algorithm.kwargs.critic_input'})
        self.assertEqual(resolve(CONTROL, 0)['environment']['timing'], resolve(OURS, 0)['environment']['timing'])
        self.assertEqual(resolve(CONTROL, 2)['run_id'], 'home1-fixed_15_no_retention-s2')

    def test_the_interface_refuses_retention_and_its_absence_at_once(self):
        environment = resolve(CONTROL, 0)['environment']
        for change in ({'policy_alias_mask': True}, {'policy_deadband_fraction': .03}, {'policy_feasibility_mask': False}):
            changed = {**environment, 'action_interface': {**environment['action_interface'], **change}}
            with self.assertRaises(ValueError):
                make_env(changed, 'val', seed=0)
        with self.assertRaises(ValueError):       # every other method keeps its settings: no key, retention
            make_env({**environment, 'action_interface': {**environment['action_interface'], 'other': 1}}, 'val', seed=0)


class OperationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.settings = randomized(CONTROL)
        cls.env = build_env(cls.settings, 'val')
        cls.result = evaluate_policy(cls.model, cls.env, seed=42, trace=True)

    def test_every_device_receives_a_command_at_every_decision(self):
        trace, sent_new = self.result['trace'], dict.fromkeys(DEVICES, 0)
        for _, week in trace.groupby('episode'):
            week = week.reset_index(drop=True)
            decided = week.index[week['decision'] == 1]
            self.assertGreater(len(decided), 600)                       # every 15 min, or earlier with occupancy
            steps = np.diff([*decided, len(week)])
            self.assertLessEqual(steps.max(), 3)
            before = week.loc[decided - 1].reset_index(drop=True)       # the state in which the decision is made
            after = week.loc[decided].reset_index(drop=True)
            busy = before['WM_remaining_cycle_minutes'] > 0
            for device in DEVICES:
                proposed = after[f'{device}_proposed_control'] == 1
                self.assertTrue((proposed == (~busy if device == 'WM' else True)).all(), device)
            between = week.index.difference([0, *decided])
            for device in DEVICES:
                self.assertFalse(week.loc[between, f'{device}_proposed_control'].any())
            # A command is not sent only where it repeats OFF to a device that is off.
            repeats = {'AC': (after['AC_proposed_state'] == 0) & (before['AC_state'] == 0),
                       'EWH': (after['EWH_proposed_state'] == 0) & (before['EWH_state'] == 0),
                       'WM': busy | (after['WM_proposed_state'] == 0)}
            for device, repeat in repeats.items():
                np.testing.assert_array_equal(after[f'{device}_control'] == 0, repeat, device)
                sent_new[device] += int((~repeat).sum())
            # Each command that is sent costs 0.1.
            sent = sum(week[f'{device}_control'][1:] for device in DEVICES)
            np.testing.assert_allclose(week['reward_command'][1:], -.1 * sent, atol=1e-12)
        self.assertTrue(all(sent_new.values()), sent_new)

    def test_a_running_device_gets_a_new_power_at_every_decision(self):
        """Nothing retains it, so that its power changes, also by less than the default deadband."""
        trace = self.result['trace']
        small = 0
        for device, rated in (('AC', 6.27), ('EWH', 5.5)):
            runs = (trace[f'{device}_state'] != 0) & (trace[f'{device}_state'].shift() == trace[f'{device}_state'])
            runs &= (trace['decision'] == 1) & (trace['episode'].shift() == trace['episode'])
            self.assertGreater(runs.sum(), 50, device)
            self.assertTrue((trace.loc[runs, f'{device}_control'] == 1).all(), device)
            change = trace[f'{device}_command_power'].diff()[runs].abs() / rated
            small += (change < .03).sum()
        self.assertGreater(small, 5)

    def test_the_interface_only_leaves_out_the_repeats(self):
        self.assertEqual(self.result['kpis']['shield_safety_rate'], 0)       # all weeks; the counts below are those of the last
        for device in DEVICES:
            stats = self.env.unwrapped.shield.stats[device]
            self.assertEqual((stats['overwrite'], stats['deadband_hold']), (0, 0), device)

    def test_the_same_behaviour_costs_one_command_for_every_held_running_device(self):
        """With HOLD, a device keeps its command for nothing. Without it, OFF again is free, the same power again costs 0.1."""
        th.manual_seed(3)
        model, _ = randomized(OURS)
        usual, control = (build_env(resolve(method, 0), 'val') for method in (OURS, CONTROL))
        (a, _), (b, _) = usual.reset(seed=42), control.reset(seed=42)
        raw, done, held = usual.unwrapped, False, {'running': 0, 'off': 0}
        while not done:
            np.testing.assert_allclose(a[:-LAYOUT.observation_tail_dim - 1], b[:-LAYOUT.observation_tail_dim - 1], rtol=0, atol=2e-4)
            action, running = model.predict(a)[0], 0
            again = action.copy()
            for index, slot, device in ((0, 4, 'AC'), (2, 5, 'EWH')):
                size = LAYOUT.branch_sizes[index]
                if LAYOUT.decode_branch(action[index], size) == 0:
                    mode, power = raw.action_constraints.held_command(device)
                    again[index] = LAYOUT.branch_code(1 if mode == 0 else {'AC': {-1: 2, 1: 3}, 'EWH': {1: 2}}[device][mode], size)
                    again[slot] = 2 * power / raw.action_constraints.rated_power(device) - 1
                    running += mode != 0
                    held['running' if mode else 'off'] += 1
            if LAYOUT.decode_branch(action[1], 3) == 0 and raw.hem_env.WM.remaining_cycle_minutes <= 0:
                again[1] = LAYOUT.branch_code(1, 3)
            a, reward, done, _, _ = usual.step(action)
            b, other, _, _, _ = control.step(again)
            self.assertAlmostEqual(reward - other, .1 * running, delta=1e-3)
        self.assertTrue(min(held.values()) > 20, held)

    def test_the_critic_input_makes_no_difference(self):
        """The command in force is the one that is chosen, so critics of executed and of proposed commands agree."""
        usual, _ = randomized(OURS)
        obs = th.as_tensor(np.stack([self.env.reset(seed=k)[0] for k in range(4)]))
        env, rows = build_env(self.settings, 'train'), []
        state, _ = env.reset(seed=5)
        for _ in range(300):
            rows.append(state)
            state, _, done, _, _ = env.step(self.model.predict(state)[0])
            if done:
                break
        obs = th.cat([obs, th.as_tensor(np.stack(rows))]).float()
        executed, proposed = usual.critic, self.model.critic
        self.assertTrue(executed.executed and not proposed.executed)
        proposed_state = proposed.state_dict()
        executed.load_state_dict(proposed_state)
        with th.no_grad():
            action = self.model.actor.sample(obs)['action']
            for left, right in zip(executed(obs, executed.one_hot(action)), proposed(obs, proposed.one_hot(action))):
                th.testing.assert_close(left, right, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
