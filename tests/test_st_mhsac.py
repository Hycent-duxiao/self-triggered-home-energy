"""The method of the paper (agents/st_mhsac.py) against its equations.

The correct answers come from three sources that share no code with the method: the equations of Section 4 written a
second time with NumPy and SciPy, full enumeration of all decisions, and the simulator.
"""

import copy
import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np
import torch as th
from scipy import stats
from scipy.special import logsumexp

from agents.features import ScaledFeatures
from agents.registry import STMHSAC
from agents.st_mhsac import IntervalFirstSAC
from hem.decision_period import ChosenInterval
from hybrid_space import Factor, HybridLayout
from tests.support import household_env

th.set_num_threads(1)
INTERVALS, GAMMA, ALPHA, COST = (1, 3, 6, 12), .99, .05, .1
LABELS = {'AC': 4, 'WM': 3, 'EWH': 3}
HEADS = {('AC', 2): 0, ('AC', 3): 1, ('EWH', 2): 2}          # labels with a power
CHOICES = {'AC': [(0, 0), (1, 0), (2, 0), (2, 1), (3, 0), (3, 1)], 'WM': [(0, 0), (1, 0), (2, 0)],
           'EWH': [(0, 0), (1, 0), (2, 0), (2, 1)]}          # (label, power range), in the order of the logits


def length(steps):
    """w(nu) of the paper."""
    return (1 - GAMMA ** steps) / (1 - GAMMA)


def household(delta=None, split='val', intervals=INTERVALS):
    return ChosenInterval(household_env(split=split, delta=delta), intervals, gamma=GAMMA, decision_cost=COST)


def make(env=None, *, heads=.5, seed=0, **options):
    """A small model; ``heads`` randomizes its output layers, so choices depend on the state and the interval."""
    env = env or household()
    offsets, scales = env.observation_normalization()
    options = {'warmup_steps': 100, 'batch_size': 32, 'buffer_size': 2000, **options}
    model = STMHSAC('MlpPolicy', env, gamma=GAMMA, seed=seed, device='cpu', entropy_coef=ALPHA, policy_kwargs={
        'net_arch': [32, 32], 'features_extractor_class': ScaledFeatures,
        'features_extractor_kwargs': {'offsets': offsets, 'scales': scales, 'features_dim': 64}}, **options)
    with th.no_grad():
        for layer in (model.actor.component_logits, model.actor.power_mean, model.actor.power_log_std):
            layer.weight.normal_(0, heads)
    return model


def states(model, count=60, seed=3, skip=5):
    """Observations of a rollout of the model."""
    env, rows = model.get_env(), []
    env.seed(seed)
    obs = env.reset()
    for k in range(count * skip):
        if k % skip == 0:
            rows.append(obs[0].copy())
        obs, *_ = env.step(model.predict(obs)[0])
    return th.as_tensor(np.stack(rows))


def mass(low, high):
    """Probability that the fixed proposal y ~ N(0, exp(-2)), q = (1 + tanh y)/2 falls into [low, high]."""
    with np.errstate(divide='ignore'):
        return np.diff(stats.norm.cdf(np.arctanh(2 * np.array([low, high], dtype=float) - 1), scale=np.exp(-1)))[0]


def choices(row, deadband=True):
    """Feasible choices of every device from an observation: {(label, range): (low, high, reference weight)}."""
    row = row[:-len(INTERVALS)]
    bounds, masks, result = row[-16:-10].reshape(3, 2), np.split(row[-10:], (4, 7)), []
    for device, mask in zip(LABELS, masks):
        labels = np.flatnonzero(mask > .5)
        share, found = 1 / len(labels), {}
        for label in labels:
            if (device, label) not in HEADS:
                found[label, 0] = [None, None, found.get((label, 0), (0, 0, 0))[2] + share]
                continue
            low, high = bounds[HEADS[device, label]].astype(float)
            if (low, high) == (0, 0) or 0 not in labels:   # another label, or no command to retain
                found[label, 1] = [0., 1., share]
                continue
            for side, (a, b) in enumerate(((0., low), (high, 1.))):
                if b > a:
                    found[label, side] = [a, b, share * mass(a, b)]
            found[0, 0][2] += share * mass(low, high)
        result.append(found)
    return result


def network_outputs(actor, obs, interval):
    """Logits, means and standard deviations of the network for a chosen interval."""
    shown = th.zeros(len(obs), len(INTERVALS))
    shown[:, interval] = 1
    if not actor.conditional_commands:
        shown[:] = 1
    with th.no_grad():
        latent = actor.latent(th.cat([obs[:, :-len(INTERVALS)], shown], 1))
        return [x.double().numpy() for x in (actor.component_logits(latent), actor.power_mean(latent),
                                             actor.power_log_std(latent).clamp(-10, 2).exp())]


def distribution(row, logits, mean, std):
    """Per device {choice: (probability, low, high, mean, std)}, Eqs. (free gate) and (truncated sample)."""
    result, first = [], 0
    for device, found in zip(LABELS, choices(row)):
        z = {choice: logits[first + k] for k, choice in enumerate(CHOICES[device])}
        first += len(CHOICES[device])
        total = sum(weight * math.exp(z[c]) for c, (_, _, weight) in found.items())
        head = {c: HEADS.get((device, c[0])) for c in found}
        result.append({c: (weight * math.exp(z[c]) / total, low, high,
                           *((None, None) if head[c] is None else (mean[head[c]], std[head[c]])))
                       for c, (low, high, weight) in found.items()})
    return result


def power_law(low, high, mean, std):
    """The Gaussian y truncated to the power range [low, high] of q = (1 + tanh y)/2."""
    with np.errstate(divide='ignore'):
        a, b = (np.arctanh(2 * np.array([low, high]) - 1) - mean) / std
    return stats.truncnorm(a, b, loc=mean, scale=std)


def log_density(xi, *law):
    """log f of the action coordinate xi = tanh y, Eq. (conditional density)."""
    return power_law(*law).logpdf(np.arctanh(xi)) - np.log1p(-xi * xi)


def chosen(action, row):
    """Per device the choice of a flat action and its power coordinate (None without a power)."""
    result = []
    for d, (device, size) in enumerate(LABELS.items()):
        label = int(round((action[d] + 1) * (size - 1) / 2))
        if (device, label) not in HEADS:
            result.append(((label, 0), None))
            continue
        xi = float(action[4 + (device == 'EWH')])
        options = [c for c in choices(row)[d].items() if c[0][0] == label]
        choice = [c for c, (low, high, _) in options if low - 1e-6 <= (1 + xi) / 2 <= high + 1e-6]
        assert len(choice) == 1, (device, label, xi, options)
        result.append((choice[0], xi))
    return result


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.manual_seed(0)
        cls.model = make()
        cls.obs = states(cls.model)

    def test_probabilities_and_log_probabilities(self):
        self.check_probabilities(self.model, self.obs)

    def test_a_deadband_of_zero_width_leaves_less_and_more_power(self):
        model = make(household(delta=0.))
        obs = states(model)
        bounds = obs[:, -20:-14].reshape(-1, 3, 2)
        self.assertTrue((bounds[..., 0] == bounds[..., 1]).all())
        split = ((bounds[..., 0] > 0) & (bounds[..., 0] < 1)).sum(0)
        self.assertGreater(split[2], 5)
        self.assertGreater(split[:2].sum(), 5)
        self.check_probabilities(model, obs)

    def check_probabilities(self, model, obs):
        """Every choice probability and the log probability of sampled commands, for all states and intervals."""
        for interval in range(len(INTERVALS)):
            sample = model.actor.commands(obs, th.full((len(obs),), interval))
            outputs = network_outputs(model.actor, obs, interval)
            for i, row in enumerate(obs.numpy()):
                expected, total = distribution(row, *(x[i] for x in outputs)), 0.
                for d, device in enumerate(LABELS):
                    p = [expected[d].get(c, (0.,))[0] for c in CHOICES[device]]
                    np.testing.assert_allclose(sample['probabilities'][d][i].detach().numpy(), p, atol=1e-6)
                for d, (choice, xi) in enumerate(chosen(sample['action'][i].detach().numpy(), row)):
                    p, *law = expected[d][choice]
                    total += math.log(p) + (0. if xi is None else log_density(xi, *law))
                if np.abs(sample['action'][i, 4:].detach()).max() < .999:   # else float32 is too coarse near +-1
                    self.assertAlmostEqual(sample['log_prob'][i].item(), total, delta=2e-2)

    def test_samples_follow_the_distribution(self):
        """Frequencies of the choices and the law of the powers, 40,000 samples in three states."""
        count, tested = 40_000, 0
        running = [i for i, row in enumerate(self.obs.numpy()) if (row[-20:-14] > 0).any()]    # with a deadband
        for i in running[:3]:
            obs = self.obs[i:i + 1].repeat(count, 1)
            with th.no_grad():
                action = self.model.actor.commands(obs, th.full((count,), 2))['action'].double().numpy()
            law = distribution(self.obs[i].numpy(), *(x[0] for x in network_outputs(self.model.actor, obs[:1], 2)))
            for d, (device, size) in enumerate(LABELS.items()):
                label = np.rint((action[:, d] + 1) * (size - 1) / 2).astype(int)
                xi = action[:, 4 + (device == 'EWH')]
                self.assertLessEqual(set(label), {c[0] for c in law[d]})
                for (branch, _), (p, low, high, mean, std) in law[d].items():
                    here = label == branch
                    if low is not None:
                        here &= ((1 + xi) / 2 >= low - 1e-6) & ((1 + xi) / 2 <= high + 1e-6)
                    self.assertLess(abs(here.mean() - p), 4.5 * math.sqrt(p * (1 - p) / count) + 1e-9)
                    if low is not None and here.sum() > 500:
                        test = stats.kstest(np.arctanh(xi[here].clip(-1 + 1e-7, 1 - 1e-7)),
                                            power_law(low, high, mean, std).cdf)
                        self.assertGreater(test.pvalue, 1e-4)
                        tested += 1
        self.assertGreater(tested, 5)

    def test_the_untrained_policy_filters_the_fixed_proposal(self):
        """Simulated: a feasible label with equal probability and a power from the proposal; HOLD inside the deadband."""
        untrained, rng, n = make(heads=0.), np.random.default_rng(0), 200_000
        obs = self.obs[::7]
        got = untrained.actor.commands(obs, th.zeros(len(obs), dtype=th.long))['probabilities']
        for i, row in enumerate(obs.numpy()):
            row = row[:-len(INTERVALS)]
            bounds = row[-16:-10].reshape(3, 2)
            for d, (device, mask) in enumerate(zip(LABELS, np.split(row[-10:], (4, 7)))):
                label = rng.choice(np.flatnonzero(mask > .5), n)
                q = (1 + np.tanh(rng.normal(size=n) * np.exp(-1))) / 2
                side = np.zeros(n, int)
                for (owner, branch), head in HEADS.items():
                    if owner == device:
                        here = label == branch
                        inside = here & (q > bounds[head, 0]) & (q < bounds[head, 1]) & (mask[0] > .5)
                        side[here] = q[here] >= bounds[head, 1]
                        label[inside], side[inside] = 0, 0
                counted = [np.mean((label == b) & (side == s)) for b, s in CHOICES[device]]
                np.testing.assert_allclose(got[d][i].detach().numpy(), counted, atol=.006)

    def test_the_interval_comes_first_and_the_commands_follow_it(self):
        actor, obs = self.model.actor, self.obs
        p = actor.interval_probabilities(obs)
        with th.no_grad():
            logits = actor.component_logits(actor.latent(obs))[:, -len(INTERVALS):].double().numpy()
        np.testing.assert_allclose(p.detach().numpy(), np.exp(logits - logsumexp(logits, 1, keepdims=True)), rtol=1e-6)
        many = obs[:1].repeat(40_000, 1)
        with th.no_grad():
            shares = th.bincount(actor.sample(many)['interval'], minlength=4) / len(many)
        np.testing.assert_allclose(shares, p[0].detach(), atol=.012)
        for interval in range(len(INTERVALS)):      # an observation that offers one interval gives this interval
            given = obs.clone()
            given[:, -len(INTERVALS):] = th.eye(len(INTERVALS))[interval]
            action = self.model.predict(given.numpy(), deterministic=True)[0]
            np.testing.assert_allclose(action[:, 3], 2 * interval / 3 - 1, atol=1e-6)
            np.testing.assert_allclose(
                action, actor.commands(obs, th.full((len(obs),), interval), deterministic=True)['action'].detach(),
                rtol=0, atol=2e-7)
        powers = [actor.commands(obs, th.full((len(obs),), k), deterministic=True)['powers'] for k in (0, 3)]
        self.assertGreater((powers[0] - powers[1]).abs().max().item(), .05)
        independent = make(conditional_commands=False).actor
        a, b = (independent.commands(obs, th.full((len(obs),), k), deterministic=True) for k in (0, 3))
        for x, y in zip(a['probabilities'] + [a['powers']], b['probabilities'] + [b['powers']]):
            th.testing.assert_close(x, y, rtol=0, atol=0)

    def test_the_deterministic_action_is_the_most_probable_choice_and_the_median(self):
        action = self.model.predict(self.obs.numpy(), deterministic=True)[0]
        p = self.model.actor.interval_probabilities(self.obs).argmax(1).numpy()
        np.testing.assert_allclose(action[:, 3], 2 * p / 3 - 1, atol=1e-6)
        for i, row in enumerate(self.obs.numpy()):
            law = distribution(row, *(x[0] for x in network_outputs(self.model.actor, self.obs[i:i + 1], int(p[i]))))
            for d, (choice, xi) in enumerate(chosen(action[i], row)):
                best = max(law[d], key=lambda c: law[d][c][0])
                self.assertEqual(choice, best)
                if xi is not None:
                    self.assertAlmostEqual(xi, np.tanh(power_law(*law[d][best][1:]).median()), delta=2e-5)

    def test_every_choice_is_executed_as_it_is_made(self):
        """The command interface never changes a command of the policy, whatever its logits."""
        for delta in (.03, 0.):
            th.manual_seed(5)
            model = make(household(split='train', delta=delta), heads=2.)
            env, raw = model.get_env(), model.get_env().envs[0].unwrapped
            obs = env.reset()
            sent = 0
            for k in range(1500):
                obs[:, -len(INTERVALS):] = np.eye(len(INTERVALS))[0 if k % 3 else 1]
                obs, _, done, infos = env.step(model.predict(obs)[0])
                sent += any(raw.shield.last_executed_action[d]['control'] for d in ('AC', 'EWH'))
                if not done[0]:
                    self.assertEqual(sum(sum(kinds.values()) for kinds in raw.shield.stats.values())
                                     - self.forced(raw), 0)
            self.assertGreater(sent, 300)

    @staticmethod
    def forced(raw):
        """Commands that safety forces inside a held interval (the last occupant left), not after a decision."""
        return sum(kinds['forced_dispatch'] for kinds in raw.shield.stats.values())


MODES = {'AC': (None, 0, -1, 1), 'EWH': (None, 0, 1)}
PARTS = {'AC': (slice(0, 4), 14), 'EWH': (slice(7, 10), 15)}     # labels and power of a device in the critic encoding


class CriticTest(unittest.TestCase):
    def test_the_critics_see_the_commands_in_force(self):
        """The encoding of every decision equals the registers of the devices after the command interface."""
        th.manual_seed(1)
        model = make(household(split='train'))
        env, critic, counted = model.get_env(), model.critic, {'retained': 0, 'sent': 0}
        raw = env.envs[0].unwrapped
        registers, first, original = raw.action_constraints, [], raw.step_commands

        def record(commands):
            result = original(commands)
            first.append(({d: dict(raw.shield.last_executed_action[d]) for d in MODES},
                          {d: registers.held_command(d) for d in MODES}))
            return result
        raw.step_commands = record
        obs = env.reset()
        for _ in range(1000):
            action, _ = model.predict(obs)
            state = th.as_tensor(obs)
            encoding = critic.in_force(critic.held(state), critic.one_hot(th.as_tensor(action)))[0].numpy()
            before = {d: registers.held_command(d) for d in MODES}
            first.clear()
            obs, *_ = env.step(action)
            executed, after = first[0]
            wm = encoding[4:7]
            self.assertEqual((wm.sum(), wm.argmax()), (1, round(float(action[0, 1]) + 1)))
            self.assertEqual((encoding[10:14].sum(), encoding[10:14].argmax()), (1, round((float(action[0, 3]) + 1) * 1.5)))
            for device, (labels, slot) in PARTS.items():
                sent = executed[device]['control'] == 1
                self.assertEqual(encoding[labels][0], 0 if sent else 1)
                counted['sent' if sent else 'retained'] += 1
                mode, power = ((executed[device]['state_expectation'], executed[device]['power_expectation']) if sent
                               else before[device])
                self.assertEqual(after[device], (mode, power if mode else after[device][1]))
                self.assertEqual(encoding[labels][1:].tolist(), [float(m == mode) for m in MODES[device][1:]])
                expected = 2 * power / registers.rated_power(device) - 1 if mode else 0.
                self.assertAlmostEqual(encoding[slot], expected, places=5)
        self.assertGreater(min(counted.values()), 300)

    def test_a_critic_of_proposals_sees_hold_as_a_label(self):
        model = make(critic_input='proposed')
        obs = states(model, 20)
        action = th.as_tensor(model.predict(obs.numpy())[0])
        encoding = model.critic.one_hot(action)
        th.testing.assert_close(model.critic.in_force(model.critic.held(obs), encoding), encoding, rtol=0, atol=0)
        hold = encoding[:, 0] > .5
        self.assertTrue(hold.any() and (encoding[hold, 1:4] == 0).all() and (encoding[hold, 14] == 0).all())

    def test_the_fast_scores_equal_the_critics(self):
        """Values and gradients to the powers against the plain forward pass, after some training."""
        for critic_input in ('executed', 'proposed'):
            model = make(household(split='train'), critic_input=critic_input)
            model.learn(300)
            obs = model.replay_buffer.sample(64).observations
            rows = th.arange(64).repeat_interleave(5)
            with th.no_grad():
                encoding = model.actor.sample(obs[rows])['encoding']
            a, b = (encoding.clone().requires_grad_() for _ in range(2))
            plain = th.cat(model.critic(obs[rows], a), 1).min(1).values
            fast = model._scorer(obs)(rows, b, th.arange(len(rows)), th.tensor([14, 15]))
            th.testing.assert_close(fast, plain, rtol=2e-6, atol=2e-5)
            weight = th.randn(len(rows))
            (plain * weight).sum().backward()
            (fast * weight).sum().backward()
            th.testing.assert_close(b.grad[:, 14:], a.grad[:, 14:], rtol=1e-4, atol=1e-5)
            if critic_input == 'executed':      # the power of a retained command is not a choice
                self.assertTrue((a.grad[encoding[:, 0] > .5, 14] == 0).all())


def coupled_score(rows, encodings, *_):
    """A nonlinear value in which all devices interact; it exposes missing and doubled gradient paths."""
    labels, ac, water = encodings[:, :14], encodings[:, 14], encodings[:, 15]
    value = labels @ th.linspace(-.3, .5, 14)
    return (th.sin(ac - .3 * water) + .41 * ac * water + .22 * ac.square() - .35 * water.square() + value
            + .2 * labels[:, 5] * ac - .17 * labels[:, 3] * water + .3 * labels[:, 6] * labels[:, 2] + .1 * rows)


class LossTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.manual_seed(0)
        cls.model = make()
        cls.obs = states(cls.model)

    def test_the_command_loss_has_the_gradient_of_the_full_objective(self):
        """J of Eq. (actor objective), all combinations of choices enumerated, for given random numbers of the powers."""
        model, actor = self.model, self.model.actor
        parameters, original = list(actor.parameters()), actor.commands
        running = [i for i, row in enumerate(self.obs.numpy()) if (row[-20:-14] > 0).any()]    # with a deadband
        for i, interval in zip(running[:4], range(4)):
            obs, index = self.obs[i:i + 1], th.tensor([interval])
            uniform = th.rand(1, 3, 2, dtype=th.float64)
            sample = original(obs, index, uniform=uniform)
            p, densities, powers = sample['probabilities'], sample['log_densities'], sample['powers'].double()
            objective, estimate, total = 0., 0., 0.
            for picks in itertools.product(*(np.flatnonzero(x[0].detach().numpy() > 0) for x in p)):
                probability = math.prod(x[0, k] for x, k in zip(p, picks))
                # The encoding, written out.
                encoding = th.zeros(1, 16, dtype=th.float64)
                for (device, first), k in zip((('AC', 0), ('WM', 4), ('EWH', 7)), picks):
                    label, side = CHOICES[device][k]
                    encoding[0, first + label] = 1
                    if (device, label) in HEADS:
                        encoding[0, 14 + (device == 'EWH')] = powers[0, HEADS[device, label], side]
                encoding[0, 10 + interval] = 1
                log_pi = sum(x[0, k] for x, k in zip(densities, picks))
                q = coupled_score(th.zeros(1), encoding.float())[0]
                objective = objective + probability * (ALPHA * length(INTERVALS[interval]) * log_pi - q)
                # The estimator, given that these choices are sampled.
                points = []
                for x, k in zip(p, picks):
                    cumulative = x[0].detach().cumsum(0)
                    points.append(((cumulative[k] - x[0, k].detach() / 2) / cumulative[-1]).reshape(1, 1))
                with mock.patch.object(actor, 'commands', lambda o, n: original(o, n, uniform=uniform, points=th.stack(points, 1))), \
                        mock.patch('torch.randint', return_value=index):
                    estimate = estimate + probability.detach() * model._command_loss(obs, coupled_score)
                total += probability.item()
            self.assertAlmostEqual(total, 1, places=6)
            want = th.autograd.grad(objective, parameters, retain_graph=True)
            got = th.autograd.grad(estimate, parameters)
            size = th.cat([g.flatten() for g in want]).norm()
            for (name, _), a, b in zip(actor.named_parameters(), want, got):
                self.assertLess((a - b).norm().item(), 2e-4 * size.item(), name)

    def test_the_intervals_of_the_command_loss(self):
        """Uniform for commands that depend on the interval; else as often as the policy chooses each interval."""
        for conditional in (True, False):
            model = self.model if conditional else make(conditional_commands=False, heads=2.)
            obs, seen, original = self.obs[:1].repeat(20_000, 1), [], model.actor.commands
            with mock.patch.object(model.actor, 'commands', lambda o, n: (seen.append(n), original(o, n))[1]):
                model._command_loss(obs, coupled_score)
            shares = np.bincount(seen[0].numpy(), minlength=4) / len(obs)
            expected = np.full(4, .25) if conditional else model.actor.interval_probabilities(obs[:1])[0].detach().numpy()
            np.testing.assert_allclose(shares, expected, atol=.014)
        self.assertGreater(np.ptp(expected), .05)

    def test_the_interval_values_are_the_soft_values_of_the_commands(self):
        """V of Eq. (interval loss) against the mean over independently drawn commands under the plain critics."""
        for duration_entropy in (True, False):
            model = make(duration_entropy=duration_entropy)
            obs, n = self.obs[::12], 4000
            many = obs.repeat_interleave(n, 0)
            fast = model._interval_values(many, model._scorer(many)).reshape(len(obs), n, 4)
            slow = []
            with th.no_grad():
                for k, steps in enumerate(INTERVALS):
                    sample = model.actor.commands(many, th.full((len(many),), k))
                    q = th.cat(model.critic(many, sample['encoding']), 1).min(1).values
                    weight = ALPHA * (length(steps) if duration_entropy else 1)
                    slow.append((q - weight * sample['log_prob'][:, 0]).reshape(len(obs), n).double())
            slow = th.stack(slow, 2)
            z = (fast.mean(1) - slow.mean(1)) / ((fast.var(1) + slow.var(1)) / n).sqrt()
            self.assertLess(z.abs().max().item(), 4)
            # Common random numbers: differences between intervals carry less noise.
            noise = [(x - x[..., :1])[..., 1:].std(1).mean().item() for x in (fast, slow)]
            self.assertLess(noise[0], .7 * noise[1])

    def test_the_interval_loss(self):
        """Its gradient by finite differences of the formula, with the values held fixed."""
        model, obs = self.model, self.obs[:16]
        values = th.randn(16, 4, dtype=th.float64)
        with mock.patch.object(model, '_interval_values', lambda *a: values):
            loss, _, _ = model._interval_loss(obs, None)
        scale = ALPHA * np.mean([length(n) for n in INTERVALS])
        weight = model.actor.component_logits.weight
        gradient, = th.autograd.grad(loss, weight)

        def formula():
            p = model.actor.interval_probabilities(obs).detach().numpy()
            return np.mean((p * (scale * np.log(4 * p) - values.numpy())).sum(1))
        self.assertAlmostEqual(loss.item(), formula(), places=9)
        direction = th.randn_like(weight)
        change = []
        for step in (1e-2, -1e-2):
            with th.no_grad():
                weight += step * direction
            change.append(formula())
            with th.no_grad():
                weight -= step * direction
        self.assertAlmostEqual((change[0] - change[1]) / 2e-2, (gradient * direction).sum().item(), delta=2e-4)

    def test_the_value_of_the_next_decision(self):
        """The bracket of the target, Eq. (smdp target), from the formulas for the policy above."""
        for duration_entropy in (True, False):
            model = make(duration_entropy=duration_entropy)
            seen, original = [], model.actor.sample
            with mock.patch.object(model.actor, 'sample', lambda *a, **k: (seen.append(original(*a, **k)), seen[-1])[1]):
                value = model._next_value(self.obs)
            action, interval = seen[0]['action'].detach().numpy(), seen[0]['interval'].numpy()
            weights = [length(n) if duration_entropy else 1. for n in INTERVALS]
            q = th.cat(model.critic_target(self.obs, seen[0]['encoding']), 1).min(1).values
            for i, row in enumerate(self.obs.numpy()):
                outputs = network_outputs(model.actor, self.obs[i:i + 1], int(interval[i]))
                law, log_pi = distribution(row, *(x[0] for x in outputs)), 0.
                for d, (choice, xi) in enumerate(chosen(action[i], row)):
                    log_pi += math.log(law[d][choice][0]) + (0. if xi is None else log_density(xi, *law[d][choice][1:]))
                p = model.actor.interval_probabilities(self.obs[i:i + 1])[0, interval[i]].item()
                expected = (q[i].item() - ALPHA * weights[interval[i]] * log_pi
                            - ALPHA * np.mean(weights) * math.log(4 * p))
                self.assertAlmostEqual(value[i, 0].item(), expected, delta=2e-3)

    def test_one_gradient_step(self):
        """Critics toward r + Gamma (1 - b) V', then the actor against the improved critics, then the target networks."""
        model = make(household(split='train'), learning_rate=1e-3)
        model.learn(110)
        batch = model.replay_buffer.sample(32)
        batch = batch._replace(dones=(th.arange(32) % 4 == 0).float()[:, None])
        other = copy.deepcopy(model.policy)
        next_value = th.randn(32, 1)
        with mock.patch.object(model.replay_buffer, 'sample', lambda *a, **k: batch), \
                mock.patch.object(model, '_next_value', lambda obs: next_value):
            th.manual_seed(7)
            IntervalFirstSAC.train(model, 1, 32)
        target = batch.rewards + batch.discounts * (1 - batch.dones) * next_value
        q = other.critic(batch.observations, other.critic.one_hot(batch.actions))
        loss = .5 * (((q[0] - target) ** 2).mean() + ((q[1] - target) ** 2).mean())
        other.critic.optimizer.zero_grad()
        loss.backward()
        other.critic.optimizer.step()
        for a, b in zip(model.critic.parameters(), other.critic.parameters()):
            th.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
        shell = copy.copy(model)
        shell.policy, shell.actor, shell.critic = other, other.actor, other.critic
        th.manual_seed(7)
        score = shell._scorer(batch.observations)
        actor_loss = shell._command_loss(batch.observations, score) + shell._interval_loss(batch.observations, score)[0]
        other.actor.optimizer.zero_grad()
        actor_loss.backward()
        other.actor.optimizer.step()
        for a, b in zip(model.actor.parameters(), other.actor.parameters()):
            th.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
        for new, old, a in zip(model.critic_target.parameters(), other.critic_target.parameters(), model.critic.parameters()):
            th.testing.assert_close(new, .995 * old + .005 * a, rtol=1e-5, atol=1e-7)


class TrainingTest(unittest.TestCase):
    def test_the_warm_up_tries_every_interval(self):
        """Uniform intervals although the policy prefers one; the replay keeps the observation with all intervals open."""
        model = make(household(split='train'), warmup_steps=20_000, buffer_size=5000)
        with th.no_grad():
            model.actor.component_logits.bias[-4] = 50.
        model.learn(3500)
        self.assertLess(model.base_steps, 20_000)
        replay = model.replay_buffer
        branches = np.rint((replay.actions[:3500, 0, 3] + 1) * 1.5).astype(int)
        np.testing.assert_allclose(np.bincount(branches, minlength=4) / 3500, .25, atol=.03)
        for rows in (replay.observations, replay.next_observations):
            self.assertTrue((rows[:3500, 0, -4:] == 1).all())
        self.assertTrue((model.predict(replay.observations[:50, 0])[0][:, 3] == -1).all())

    def test_every_variant_learns_and_is_restored(self):
        for options in ({}, {'conditional_commands': False}, {'duration_entropy': False}, {'critic_input': 'proposed'}, 'fixed'):
            with self.subTest(options=options):
                fixed = options == 'fixed'
                env = household(split='train', intervals=(3,) if fixed else INTERVALS)
                model = make(env, **({} if fixed else options))
                before = copy.deepcopy(model.policy.state_dict())
                model.learn(150)
                self.assertEqual(model._n_updates, (model.base_steps - 100) // 4)
                moved = {name for name, value in model.policy.state_dict().items() if not th.equal(value, before[name])}
                self.assertEqual(moved, {name for name, _ in model.policy.named_parameters()})
                with tempfile.TemporaryDirectory() as folder:
                    model.save(Path(folder) / 'model')
                    loaded = STMHSAC.load(Path(folder) / 'model', device='cpu')
                for name in ('conditional_commands', 'duration_entropy', 'critic_input', 'intervals', 'base_steps'):
                    self.assertEqual(getattr(loaded, name), getattr(model, name))
                obs = model.replay_buffer.observations[:100, 0]
                action = model.predict(obs, deterministic=True)[0]
                np.testing.assert_array_equal(loaded.predict(obs, deterministic=True)[0], action)
                pair = [m.critic(th.as_tensor(obs), m.critic.one_hot(th.as_tensor(action))) for m in (model, loaded)]
                th.testing.assert_close(*pair, rtol=0, atol=0)
                if fixed:
                    self.assertTrue((action[:, 3] == -1).all())


if __name__ == '__main__':
    unittest.main()
