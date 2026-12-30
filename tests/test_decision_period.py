"""Decision timing (hem/decision_period.py) and the replay of decisions (agents/st_mhsac.py, agents/clock.py).

The reference is the household itself, stepped one base step at a time.
"""

import copy
import unittest

import numpy as np
from stable_baselines3.common.utils import set_random_seed

from agents.clock import DiscountedReplayBuffer
from agents.st_mhsac import IntervalReplayBuffer
from hem.decision_period import HOLD_ALL, ChosenInterval, FixedInterval, extend
from hem.layout import LAYOUT
from pipeline.config import resolve
from pipeline.train import build_env, make_model
from tests.support import ScriptedMaskedPolicy, household_env

GAMMA, COST = 0.99, 0.1
INTERVALS = (1, 3, 6)
LAYOUT6 = extend(LAYOUT, INTERVALS)


def period(env, gamma=GAMMA):
    return ChosenInterval(env, INTERVALS, gamma=gamma, decision_cost=COST)


def with_interval(action, steps, intervals=INTERVALS):
    action = np.insert(np.asarray(action, dtype=np.float32), LAYOUT.n_factors, 0.0)
    action[LAYOUT6.index['NEXT']] = LAYOUT6.branch_code(intervals.index(steps), len(intervals))
    return action


class WrapperTest(unittest.TestCase):
    def test_interval_one_reproduces_the_household_step_by_step(self):
        plain, wrapped = household_env(), period(household_env(), None)
        obs, _ = plain.reset(seed=3)
        wobs, _ = wrapped.reset(seed=3)
        policy = ScriptedMaskedPolicy(0)
        for _ in range(300):
            np.testing.assert_array_equal(wobs[:-3], obs)
            np.testing.assert_array_equal(wobs[-3:], 1.0)
            action, _ = policy.predict(obs)
            obs, reward, done, _, _ = plain.step(action)
            wobs, wreward, wdone, _, info = wrapped.step(with_interval(action, 1))
            self.assertEqual(reward, wreward)
            self.assertEqual((info['decision_steps'], info['discount']), (1, 1.0))
            if done:
                break

    def test_interval_holds_and_sums_the_discounted_rewards_minus_the_cost(self):
        plain, wrapped = household_env(), period(household_env())
        obs, _ = plain.reset(seed=5)
        wrapped.reset(seed=5)
        proposals = []
        raw = wrapped.unwrapped
        step_commands = raw.step_commands

        def record(commands):
            proposals.append(commands)
            return step_commands(commands)
        raw.step_commands = record
        policy, checked, early = ScriptedMaskedPolicy(1), 0, 0
        for decision in range(400):
            steps = INTERVALS[decision % 3]
            action, _ = policy.predict(obs)
            occupancy = plain.unwrapped.state['occupancy_history'][-1]
            obs, reward, done, _, _ = plain.step(action)
            expected, n, prefixes = reward, 1, []
            while n < steps and not done and plain.unwrapped.state['occupancy_history'][-1] == occupancy:
                prefixes.append((obs, expected - COST, GAMMA ** n))
                obs, reward, done, _, _ = plain.unwrapped.step_commands(
                    {name: dict(c) for name, c in HOLD_ALL.items()})
                expected += GAMMA ** n * reward
                n += 1
            before = len(proposals)
            wobs, wreward, wdone, _, info = wrapped.step(with_interval(action, steps))
            # the first proposal is the decoded action, the others hold
            self.assertEqual(len(proposals) - before, n)
            self.assertTrue(all(c[d]['control'] == 0 for c in proposals[before + 1:] for d in HOLD_ALL))
            self.assertAlmostEqual(wreward, expected - COST, places=9)
            self.assertEqual((info['decision_steps'], info['decision_interval'], wdone), (n, steps, done))
            self.assertAlmostEqual(info['discount'], GAMMA ** n)
            np.testing.assert_array_equal(wobs[:-3], obs)
            # what the same commands with every shorter interval would have given
            self.assertEqual(len(info['prefixes']), n - 1)
            for (o, total, discount), (state, value, factor) in zip(info['prefixes'], prefixes):
                np.testing.assert_array_equal(o[:-3], state)
                self.assertAlmostEqual(total, value, places=9)
                self.assertAlmostEqual(discount, factor)
            checked += n > 1
            early += n < steps
            if done:
                break
        self.assertGreater(checked, 100)
        self.assertGreater(early, 2)

    def test_evaluation_charges_no_decision_and_no_discount(self):
        """The sum of the rewards of a week is the plain sum over its base steps."""
        plain, wrapped = household_env(), period(household_env(), None)
        obs, _ = plain.reset(seed=5)
        wrapped.reset(seed=5)
        policy, total, done, decision, covered = ScriptedMaskedPolicy(1), 0.0, False, 0, 0
        while not done:
            action, _ = policy.predict(wrapped.unwrapped._observe())
            _, reward, done, _, info = wrapped.step(with_interval(action, INTERVALS[decision % 3]))
            total, decision, covered = total + reward, decision + 1, covered + info['decision_steps']
        recorded = sum(sum(values) for values in wrapped.unwrapped.reward_history.values())
        self.assertAlmostEqual(total, recorded, places=6)
        self.assertEqual(covered, 2016)


class FixedIntervalTest(unittest.TestCase):
    def test_equals_a_chosen_interval_that_is_always_the_same(self):
        """Also when occupancy ends a decision early; there is no decision cost."""
        steps, intervals = 7, (1, 3, 7)      # occupancy changes on quarter hours, so it never cuts 15-min decisions
        fixed = FixedInterval(household_env(), steps, gamma=GAMMA)
        chosen = ChosenInterval(household_env(), intervals, gamma=GAMMA, decision_cost=0.0)
        obs, _ = fixed.reset(seed=5)
        chosen.reset(seed=5)
        policy, early, done = ScriptedMaskedPolicy(1), 0, False
        while not done:
            action, _ = policy.predict(obs)
            obs, reward, done, _, info = fixed.step(action)
            other, other_reward, other_done, _, other_info = chosen.step(with_interval(action, steps, intervals))
            np.testing.assert_array_equal(other[:-3], obs)
            self.assertAlmostEqual(reward, other_reward, places=9)
            self.assertEqual((info['decision_steps'], info['discount'], done),
                             (other_info['decision_steps'], other_info['discount'], other_done))
            early += info['decision_steps'] < steps
        self.assertGreater(early, 5)

    def test_every_baseline_holds_its_commands_between_decisions(self):
        """A decision every 15 min against the household stepped by hand: rewards, discounts and observations."""
        for method in ('every_step_sac', 'trigger_sac', 'taac', 'hybrid_sac', 'da_ac'):
            with self.subTest(method=method):
                run = resolve(method, 0)
                run['environment']['timing'] = {'fixed': 3, 'gamma': run['algorithm']['gamma']}
                env, reference = build_env(run, 'train'), build_env(resolve(method, 0), 'train')
                model = make_model(run, env, buffer_size=100)
                set_random_seed(0)
                obs, _ = env.reset(seed=2)
                start, _ = reference.reset(seed=2)
                np.testing.assert_array_equal(obs, start)
                raw, lengths = reference.unwrapped, []
                for _ in range(150):
                    action, _ = model.predict(obs)
                    occupancy = raw.state['occupancy_history'][-1]
                    expected, total, done, _, _ = reference.step(action)
                    n = 1
                    while n < 3 and not done and raw.state['occupancy_history'][-1] == occupancy:
                        held, reward, done, _, _ = raw.step_commands({k: dict(c) for k, c in HOLD_ALL.items()})
                        # TAAC observes its set point after the household's variables.
                        expected = np.concatenate([held, expected[len(held):]])
                        total += GAMMA ** n * reward
                        n += 1
                    obs, reward, ended, _, info = env.step(action)
                    self.assertEqual((info['decision_steps'], ended), (n, done))
                    self.assertAlmostEqual(info['discount'], GAMMA ** n)
                    self.assertAlmostEqual(reward, total, places=9)
                    np.testing.assert_allclose(obs, expected, rtol=1e-6)
                    lengths.append(n)
                self.assertEqual(set(lengths), {1, 2, 3} & set(lengths) | {3})


class ReplayTest(unittest.TestCase):
    """A decision replayed with a shorter interval equals the one obtained by really choosing that interval."""

    def test_the_replay_buffer_returns_the_stored_discounts(self):
        env = period(household_env())
        buffer = DiscountedReplayBuffer(10, env.observation_space, env.action_space, device='cpu', gamma=GAMMA)
        obs = np.zeros((1, env.observation_space.shape[0]), np.float32)
        for k in range(10):
            info = {} if k == 1 else {'discount': GAMMA ** k}     # without the entry: one base step
            buffer.add(obs, obs, np.zeros((1, 6)), np.array([k]), np.array([0.0]), [info])
        batch = buffer._get_samples(np.arange(10))
        np.testing.assert_allclose(batch.discounts.numpy().ravel(), GAMMA ** np.arange(10), rtol=1e-6)
        np.testing.assert_allclose(batch.rewards.numpy().ravel(), np.arange(10))

    def test_replayed_transitions_equal_executed_ones(self):
        env = period(household_env())
        buffer = IntervalReplayBuffer(400, env.observation_space, env.action_space, device='cpu', gamma=GAMMA,
                                      intervals=INTERVALS, interval_column=LAYOUT6.index['NEXT'])
        obs, _ = env.reset(seed=5)
        policy, executed = ScriptedMaskedPolicy(1), []
        for decision in range(240):
            base, _ = policy.predict(obs[:-3])
            outcomes = {}
            for steps in INTERVALS:   # execute every interval on a copy of the household
                action = with_interval(base, steps)
                outcomes[steps] = (action, *copy.deepcopy(env).step(action))
            action = with_interval(base, INTERVALS[decision % 3])
            next_obs, reward, done, _, info = env.step(action)
            buffer.add(obs[None], next_obs[None], action[None], np.array([reward]), np.array([done]), [info])
            executed.append((obs, outcomes, info['decision_steps']))
            obs = next_obs
            if done:
                break
        np.random.seed(0)
        rounds, seen = 90, {}
        for _ in range(rounds):
            batch = buffer._get_samples(np.arange(len(executed)))
            for i, (start, outcomes, _) in enumerate(executed):
                steps = INTERVALS[LAYOUT6.decode_branch(batch.actions[i, 3].item(), 3)]
                action, next_obs, reward, done, _, info = outcomes[steps]
                np.testing.assert_allclose(batch.actions[i].numpy(), action, atol=1e-6)
                np.testing.assert_array_equal(batch.observations[i].numpy(), start)
                np.testing.assert_array_equal(batch.next_observations[i].numpy(), next_obs)
                self.assertAlmostEqual(batch.rewards[i].item(), reward, places=4)
                self.assertAlmostEqual(batch.discounts[i].item(), info['discount'], places=6)
                self.assertEqual(bool(batch.dones[i]), done)
                seen.setdefault(i % 3, []).append(steps)
        # Every interval up to the chosen one equally often, none beyond it.
        for branch, steps in seen.items():
            shares = [np.mean(np.array(steps) == n) for n in INTERVALS]
            np.testing.assert_allclose(shares, [1 / (branch + 1)] * (branch + 1) + [0.0] * (2 - branch), atol=.02)
        self.assertGreater(sum(covered < INTERVALS[i % 3] for i, (*_, covered) in enumerate(executed)), 2)

    def test_replayed_decisions_are_interrupted_as_often_as_executed_ones(self):
        """A longer interval than the chosen one would be learned from interrupted decisions only; none is used.

        For every interval, the share of replayed decisions that occupancy cut short equals the share among decisions
        that were started for this interval, both from many decisions of the household.
        """
        env = period(household_env(split='train'))
        buffer = IntervalReplayBuffer(9000, env.observation_space, env.action_space, device='cpu', gamma=GAMMA,
                                      intervals=INTERVALS, interval_column=LAYOUT6.index['NEXT'])
        rng, policy = np.random.default_rng(0), ScriptedMaskedPolicy(1)
        obs, _ = env.reset(seed=1)
        cut = {n: [] for n in INTERVALS}
        for _ in range(9000):
            steps = int(rng.choice(INTERVALS))
            action = with_interval(policy.predict(obs[:-3])[0], steps)
            following, reward, done, _, info = env.step(action)
            buffer.add(obs[None], following[None], action[None], np.array([reward]), np.array([done]), [info])
            cut[steps].append(info['decision_steps'] < steps)
            obs = env.reset()[0] if done else following
        np.random.seed(0)
        batch = buffer._get_samples(np.random.randint(0, 9000, 60_000))
        steps = np.array(INTERVALS)[np.rint(batch.actions[:, 3].numpy() + 1).astype(int)]
        covered = np.rint(np.log(batch.discounts[:, 0].numpy()) / np.log(GAMMA)).astype(int)
        for n in INTERVALS:
            share = np.mean(covered[steps == n] < n)
            self.assertLess(abs(share - np.mean(cut[n])), .012, n)
        self.assertGreater(np.mean(cut[6]), .03)

    def test_old_decisions_are_overwritten_with_their_prefixes(self):
        env = period(household_env(split='train'))
        buffer = IntervalReplayBuffer(50, env.observation_space, env.action_space, device='cpu', gamma=GAMMA,
                                      intervals=INTERVALS, interval_column=LAYOUT6.index['NEXT'])
        buffer.CHUNK = 7
        policy, stored = ScriptedMaskedPolicy(3), {}
        obs, _ = env.reset(seed=1)
        for k in range(170):
            action = with_interval(policy.predict(obs[:-3])[0], INTERVALS[k % 3])
            following, reward, done, _, info = env.step(action)
            buffer.add(obs[None], following[None], action[None], np.array([reward]), np.array([done]), [info])
            stored[k % 50] = (obs, [*info['prefixes'], (following, reward, info['discount'])])
            obs = env.reset()[0] if done else following
        for seed in range(20):
            np.random.seed(seed)
            batch = buffer._get_samples(np.arange(50))
            for i, (start, outcomes) in stored.items():
                n = INTERVALS[LAYOUT6.decode_branch(batch.actions[i, 3].item(), 3)]
                state, total, discount = outcomes[min(n, len(outcomes)) - 1]
                np.testing.assert_array_equal(batch.observations[i].numpy(), start)
                np.testing.assert_array_equal(batch.next_observations[i].numpy(), state)
                self.assertAlmostEqual(batch.rewards[i].item(), total, places=4)
                self.assertAlmostEqual(batch.discounts[i].item(), discount, places=6)


if __name__ == '__main__':
    unittest.main()
