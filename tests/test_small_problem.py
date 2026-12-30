"""ST-MHSAC on a small semi-Markov problem whose soft-optimal policy is known by value iteration.

A level (0-4) moves up while a heater is on and down while it is off; the wanted level depends on a switch that flips
at random, which ends the decision, as an occupancy change does in the household. A valve takes a power; its best
value drifts during a decision, so it depends on the interval. The episode can end at any base step.
"""

import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch as th

from agents.registry import STMHSAC
from hybrid_space import Factor, HybridLayout

th.set_num_threads(1)
INTERVALS, GAMMA, COST = (1, 2, 4), .9, .1
UP, FLIP, END = .8, .1, .03                     # probabilities per base step
WANTED = (1, 3)                                 # level wanted for each position of the switch
BEST = np.array([.6, .2, -.2, -.6])             # best valve position at every base step of a decision
LAYOUT = HybridLayout((Factor('heater', ('hold', 'off', 'on')), Factor('valve', ('hold', 'set'), powered=(1,)),
                       Factor('NEXT', tuple(map(str, INTERVALS)))))


def observe(level, on, switch):
    """One-hot level, heater, switch; no deadband; masks: no repeated heater command, a valve position every time."""
    return np.array([*np.eye(5)[level], on, switch, 0, 0, 1, 1 - (not on), 1 - on, 0, 1, 1, 1, 1], dtype=np.float32)


def running_reward(level, switch):
    return -.5 * abs(level - WANTED[switch])


class Chain(gym.Env):
    observation_space = gym.spaces.Box(-10, 10, observe(0, 0, 0).shape, np.float32)
    action_space = gym.spaces.Box(-1, 1, (LAYOUT.action_dim,), np.float32)
    hybrid_layout, current_commands = LAYOUT, ()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.level, self.on, self.switch = (int(self.np_random.integers(n)) for n in (5, 2, 2))
        return observe(self.level, self.on, self.switch), {}

    def step(self, action):
        heater = LAYOUT.decode_branch(action[0], 3)
        steps = INTERVALS[LAYOUT.decode_branch(action[2], 3)]
        self.on = self.on if heater == 0 else heater - 1
        total, outcomes, flipped, ended = -COST, [], False, False
        while len(outcomes) < steps and not (flipped or ended):
            m = len(outcomes)
            if self.np_random.random() < UP:
                self.level = int(np.clip(self.level + (1 if self.on else -1), 0, 4))
            flipped, ended = self.np_random.random() < FLIP, self.np_random.random() < END
            self.switch ^= flipped
            total += GAMMA ** m * (running_reward(self.level, self.switch) - (float(action[3]) - BEST[m]) ** 2)
            outcomes.append((observe(self.level, self.on, self.switch), total, GAMMA ** (m + 1)))
        return *outcomes[-1][:2], ended, False, {'prefixes': outcomes[:-1], 'discount': outcomes[-1][2],
                                                 'decision_steps': len(outcomes)}


def solve(alpha, weighted):
    """Soft values and the policy that attains them, by value iteration.

    Returns V, Q, p(interval | state), p(heater label | state, interval) and the law of the valve per interval.
    """
    w = np.array([sum(GAMMA ** m for m in range(n)) if weighted else 1. for n in INTERVALS])
    grid = np.linspace(-1, 1, 4001)
    # Probability that a decision still runs at base step m does not depend on the choices.
    alive = ((1 - FLIP) * (1 - END)) ** np.arange(4)
    valve = np.array([-sum(GAMMA ** m * alive[m] * (grid - BEST[m]) ** 2 for m in range(n)) for n in INTERVALS])
    density = np.exp(valve / (alpha * w[:, None]))
    mass = density.sum(1) * (grid[1] - grid[0])
    valve_value = alpha * w * np.log(mass)
    mean = (density * grid).sum(1) / density.sum(1)
    spread = np.sqrt((density * grid ** 2).sum(1) / density.sum(1) - mean ** 2)

    V = np.zeros((5, 2, 2))
    for _ in range(400):
        Q = np.full((5, 2, 2, 3, 3), -np.inf)       # level, on, switch, interval, heater label
        for level, on, switch, label in np.ndindex(5, 2, 2, 3):
            if label == on + 1:
                continue
            now = on if label == 0 else label - 1
            p, gain = np.zeros(5), -COST            # law of the level while the decision runs
            p[level] = 1
            for m in range(4):
                moved = np.zeros(5)
                for k in range(5):
                    moved[np.clip(k + (1 if now else -1), 0, 4)] += UP * p[k]
                    moved[k] += (1 - UP) * p[k]
                for flip, share in ((1, FLIP), (0, 1 - FLIP)):
                    s = switch ^ flip
                    gain += GAMMA ** m * share * sum(moved[k] * running_reward(k, s) for k in range(5))
                    follow = GAMMA ** (m + 1) * share * (1 - END) * (moved * V[:, now, s]).sum()
                    if flip:
                        gain += follow              # ends the decision for every interval that is still open
                    else:
                        for i, n in enumerate(INTERVALS):
                            if n == m + 1:
                                Q[level, on, switch, i, label] = gain + follow
                p = moved * (1 - FLIP) * (1 - END)
        scale = alpha * w[:, None]
        top = Q.max(-1, keepdims=True)
        soft = top[..., 0] + scale[:, 0] * np.log(np.exp((Q - top) / scale).sum(-1)) + valve_value
        alpha_interval = alpha * w.mean()
        new = alpha_interval * np.log(np.exp(soft / alpha_interval).mean(-1))
        change, V = np.abs(new - V).max(), new
        if change < 1e-10:
            break
    interval = np.exp((soft - V[..., None]) / alpha_interval) / 3
    heater = np.exp((Q - top) / scale)
    return V, Q, interval, heater / heater.sum(-1, keepdims=True), SimpleNamespace(
        grid=grid, density=density / mass[:, None], mean=mean, spread=spread)


class SmallProblemTest(unittest.TestCase):
    ALPHA = .2

    def test_the_known_solution_has_the_value_that_simulation_gives(self):
        """Value iteration is checked by playing its policy in the environment."""
        V, _, interval, heater, valve = solve(self.ALPHA, True)
        w = np.array([sum(GAMMA ** m for m in range(n)) for n in INTERVALS])
        rng, env, returns = np.random.default_rng(0), Chain(), []
        env.reset(seed=0)
        for _ in range(3000):
            env.level, env.on, env.switch, total, discount, ended = 2, 1, 1, 0., 1., False
            while discount > 1e-4 and not ended:
                cell = env.level, env.on, env.switch
                i = rng.choice(3, p=interval[cell])
                h = rng.choice(3, p=heater[cell][i])
                g = rng.choice(len(valve.grid), p=valve.density[i] / valve.density[i].sum())
                bonus = -self.ALPHA * (w[i] * np.log(heater[cell][i][h] * valve.density[i][g])
                                       + w.mean() * np.log(3 * interval[cell][i]))
                _, reward, ended, _, info = env.step(np.array([h - 1, 1, i - 1, valve.grid[g]], dtype=np.float32))
                total += discount * (reward + bonus)
                discount *= info['discount']
            returns.append(total)
        self.assertLess(abs(np.mean(returns) - V[2, 1, 1]), 4 * np.std(returns) / len(returns) ** .5)

    def learns_the_soft_optimal_policy(self, weighted, tolerance):
        _, _, interval, heater, valve = solve(self.ALPHA, weighted)
        model = STMHSAC('MlpPolicy', Chain(), gamma=GAMMA, entropy_coef=self.ALPHA, duration_entropy=weighted,
                        learning_rate=1e-3, batch_size=128, buffer_size=50_000, warmup_steps=2000,
                        base_steps_per_update=2, tau=.01, seed=0, device='cpu', policy_kwargs={'net_arch': [64, 64]})
        model.learn(5000)
        obs = th.as_tensor(np.stack([observe(*cell) for cell in np.ndindex(5, 2, 2)]))
        rounds, p, h, powers = 12, 0., 0., []
        for _ in range(rounds):     # the mean over the last policies: single ones move with the critics' noise
            model.learn(250, reset_num_timesteps=False)
            with th.no_grad():
                p = p + model.actor.interval_probabilities(obs).numpy().reshape(5, 2, 2, 3) / rounds
                samples = [model.actor.commands(obs.repeat(50, 1), th.full((1000,), k)) for k in range(3)]
            h = h + np.stack([s['probabilities'][0][:20].numpy() for s in samples], 1).reshape(5, 2, 2, 3, 3) / rounds
            powers.append([s['action'][:, 3].numpy() for s in samples])
        powers = np.concatenate(powers, 1)
        # Mean distance in total variation, then the law of the valve for the intervals that matter.
        self.assertLess(.5 * np.abs(p - interval).sum(-1).mean(), tolerance[0])
        self.assertLess(.5 * np.abs(h - heater).sum(-1).mean(), tolerance[1])
        used = interval.reshape(-1, 3).mean(0) > .1
        np.testing.assert_allclose(powers.mean(1)[used], valve.mean[used], atol=.1)
        np.testing.assert_allclose((powers.std(1) / valve.spread)[used], 1, atol=.15)
        return used, valve.spread

    def test_with_the_entropy_weighted_by_the_interval(self):
        used, spread = self.learns_the_soft_optimal_policy(True, (.12, .09))
        self.assertTrue(used.all())
        other = solve(self.ALPHA, False)[-1].spread     # the valve tells the two bonuses apart
        self.assertGreater(spread[1] / other[1], 1.25)
        self.assertGreater(spread[2] / other[2], 1.7)

    def test_with_the_same_entropy_bonus_for_every_decision(self):
        self.learns_the_soft_optimal_policy(False, (.16, .11))   # a smaller weight: more sensitive to the critics' noise


if __name__ == '__main__':
    unittest.main()
