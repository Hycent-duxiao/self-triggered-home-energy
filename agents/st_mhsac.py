"""ST-MHSAC: self-triggered masked hybrid soft actor-critic (Section 4 of the paper).

A decision is an interval nu to the next decision and one command per device. The last factor of the hybrid layout,
``NEXT``, holds the intervals in base steps; the other factors are devices.

* Policy: p(nu | x) prod_i pi_i(a_i | x, nu). The interval is chosen first, then a command of every device for this
  interval. One network gives all factors: the NEXT entries at the end of its input are all one when it chooses the
  interval, and mark the chosen interval when it chooses the commands.
* Choices of a device (``HybridLayout.components``): HOLD, a label without power, or a label with the powers below or
  above the deadband around the current power. Every feasible choice has a logit of its own; the reference weights are
  the probabilities of filtering the power proposal of the untrained actor.
* Critics: twin joint critics over the commands in force after the decision. Where a device retains its command, they
  see the current mode and power and the mark 'not sent'.
* Learning: a decision that covers several base steps is one semi-Markov transition. The replay returns it with an
  interval drawn uniformly from those up to the chosen one, whose outcome the same decision contains.
* Entropy: the commands are weighted by the discounted length w(nu) of the interval; the interval is regularized
  toward the uniform distribution with a constant weight.
* Actor loss: commands at a uniformly drawn interval, with the choices of one device summed exactly while the other
  devices are sampled; intervals compared by the soft values of the commands chosen for them.

The options ``conditional_commands``, ``critic_input``, ``duration_entropy`` and ``equal_entropy`` give the variants of
the paper.
"""

from __future__ import annotations

import copy
from typing import Any, ClassVar

import numpy as np
import torch as th
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.sac import SAC
from stable_baselines3.sac.policies import SACPolicy
from torch import nn
from torch.nn import functional as F

from agents.clock import DiscountedReplayBuffer
from agents.common import attach_layout, constant, draw, mlp, pick
from agents.fast_rl import min_q_candidates, polyak_update
from agents.recorded import RecordedLearning
from agents.truncated_normal import EDGE, reference_masses, truncated_powers
from hybrid_space import CurrentCommand, HybridLayout

NEXT = 'NEXT'
LOG_STD_MIN, LOG_STD_MAX = -10.0, 2.0
TINY = 1e-300   # probability zero in a logarithm
CRITIC_INPUTS = ('executed', 'proposed')


# ---------------------------------------------------------------- replay
class IntervalReplayBuffer(DiscountedReplayBuffer):
    """Decisions with the outcome after every base step; a sample has an interval drawn up to the chosen one.

    The step info lists in ``prefixes`` the next observation, the reward and the discount after each base step but the
    last. Rows of overwritten decisions are not reclaimed: at most one per base step of the training.
    """

    CHUNK = 100_000
    WHOLE_ARRAYS = ('prefix_observations', 'prefix_rewards', 'prefix_discounts')   # rows are not decisions

    def __init__(self, buffer_size, observation_space, action_space, *args, intervals: tuple[int, ...],
                 interval_column: int, **kwargs):
        super().__init__(buffer_size, observation_space, action_space, *args, **kwargs)
        if self.n_envs != 1:
            raise ValueError('the interval replay needs a single environment')
        self.intervals, self.interval_column = np.asarray(intervals), int(interval_column)
        self.lengths = np.zeros(self.buffer_size, dtype=np.int64)  # executed interval in base steps
        self.starts = np.zeros(self.buffer_size, dtype=np.int64)   # first prefix row
        self.n_prefixes = 0
        self.prefix_observations = np.zeros((0, observation_space.shape[0]), dtype=np.float32)
        self.prefix_rewards = np.zeros(0, dtype=np.float32)
        self.prefix_discounts = np.zeros(0, dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        prefixes = infos[0]['prefixes']
        first, last = self.n_prefixes, self.n_prefixes + len(prefixes)
        if last > len(self.prefix_rewards):
            for name in self.WHOLE_ARRAYS:
                old = getattr(self, name)
                setattr(self, name, np.concatenate([old, np.zeros((self.CHUNK, *old.shape[1:]), old.dtype)]))
        for row, (observation, total, discount) in enumerate(prefixes, first):
            self.prefix_observations[row] = observation
            self.prefix_rewards[row] = total
            self.prefix_discounts[row] = discount
        self.lengths[self.pos], self.starts[self.pos], self.n_prefixes = len(prefixes) + 1, first, last
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        samples = super()._get_samples(batch_inds, env)
        lengths, spacing = self.lengths[batch_inds], max(len(self.intervals) - 1, 1)
        chosen = np.rint((self.actions[batch_inds, 0, self.interval_column] + 1) * spacing / 2).astype(int)
        branches = (np.random.random(len(batch_inds)) * (chosen + 1)).astype(int)
        steps = np.minimum(self.intervals[branches], lengths)
        actions = samples.actions.clone()
        actions[:, self.interval_column] = self.to_torch((2.0 * branches / spacing - 1.0).astype(np.float32))
        # The realized transition holds for every interval that reaches its end; the others stop at a prefix.
        next_observations, rewards = samples.next_observations.clone(), samples.rewards.clone()
        dones, discounts = samples.dones.clone(), samples.discounts.clone()
        short = np.flatnonzero(steps < lengths)
        rows = self.starts[batch_inds[short]] + steps[short] - 1
        next_observations[short] = self.to_torch(self.prefix_observations[rows])
        rewards[short, 0] = self.to_torch(self.prefix_rewards[rows])
        discounts[short, 0] = self.to_torch(self.prefix_discounts[rows])
        dones[short] = 0.0
        return samples._replace(actions=actions, next_observations=next_observations, rewards=rewards, dones=dones,
                                discounts=discounts)


# ---------------------------------------------------------------- networks
class IntervalFirstActor(nn.Module):
    """The policy: interval first, then the commands for it.

    The choices of all devices are computed together, as [batch, device, place]; a device with fewer choices leaves
    its last places empty.
    """

    def __init__(self, layout: HybridLayout, features_extractor: nn.Module, hidden: list[int],
                 activation: type[nn.Module], *, conditional_commands: bool = True):
        super().__init__()
        self.layout, self.conditional_commands = layout, bool(conditional_commands)
        self.n_intervals = layout.branch_sizes[-1]
        self.features_extractor = features_extractor
        self.trunk, latent_dim = mlp(features_extractor.features_dim, hidden, activation)
        self.component_logits = nn.Linear(latent_dim, layout.n_components)
        self.power_mean = nn.Linear(latent_dim, layout.n_heads)       # one Gaussian per label with a power
        self.power_log_std = nn.Linear(latent_dim, layout.n_heads)
        # Learning starts from the reference weights and the reference proposal N(0, exp(-1)^2).
        for head in (self.component_logits, self.power_mean, self.power_log_std):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.power_log_std.bias, -1.0)
        for name, value in self._tables(layout).items():
            self.register_buffer(name, value, persistent=False)

    @staticmethod
    def _tables(layout) -> dict[str, th.Tensor]:
        """Where the quantities of every choice are found."""
        devices = layout.components[:-1]
        first = [layout.mask_slices[name].start for name in layout.names]           # label HOLD of every device
        shape = len(devices), max(len(choices) for choices in devices)
        exists, code = th.zeros(shape, dtype=th.bool), th.zeros(shape)
        label, logit, tail = (th.zeros(shape, dtype=th.long) for _ in range(3))
        rows = []                                                                   # every choice of one device ...
        for device, choices in enumerate(devices):
            for place, (branch, head, side) in enumerate(choices):
                exists[device, place] = True
                label[device, place], logit[device, place] = first[device] + branch, len(rows)
                tail[device, place] = 0 if head < 0 else 1 + 2 * head + side        # column 0: without a power
                code[device, place] = 2 * th.tensor(float(branch)) / (layout.branch_sizes[device] - 1) - 1
                rows.append((device, first[device] + branch, tail[device, place].item()))
        own, slot, others = (fill(len(rows), layout.action_repr_dim) for fill in (th.zeros, th.zeros, th.ones))
        for row, (device, position, _) in enumerate(rows):                          # ... in the encoding of a decision
            own[row, position] = 1
            others[row, layout.mask_slices[layout.names[device]]] = 0
            if device in layout.slot_of:
                column = layout.mask_dim + layout.slot_of[device]
                slot[row, column], others[row, column] = 1, 0
        owner = th.zeros(layout.n_heads, len(devices), dtype=th.float64)
        for head, (device, _) in enumerate(layout.heads):
            owner[head, device] = 1
        return {'exists': exists, 'code': code, 'label': label, 'logit': logit, 'tail': tail, 'owner': owner,
                'head_label': th.tensor([first[device] + branch for device, branch in layout.heads]),
                'head_hold': th.tensor([first[device] for device, _ in layout.heads]),
                'slot_device': th.tensor(layout.slot_factors), 'row_own': own, 'row_slot': slot, 'row_others': others,
                'row_tail': th.tensor([row[2] for row in rows]),
                'row_powered': th.tensor([row for row, (_, _, column) in enumerate(rows) if column])}

    def latent(self, obs):
        return self.trunk(self.features_extractor(obs))

    def interval_probabilities(self, obs):
        """p(nu | x), [batch, intervals]. An observation with one NEXT entry left gives this interval."""
        offered = obs[:, -self.n_intervals:] > 0.5
        logits = self.component_logits(self.latent(obs.float()))[:, -self.n_intervals:]
        return F.softmax(logits.double().masked_fill(~offered, -th.inf), 1)

    def commands(self, obs, interval, *, deterministic=False, generator=None, uniform=None, points=None):
        """Commands of all devices for the interval index ``interval``, [batch].

        ``uniform`` [batch, head, tail] and ``points`` [batch, device, 1] replace the random numbers of the powers and
        of the choices. ``probabilities`` and ``log_densities`` hold, per device, p(k | x, nu) and
        log p(k | x, nu) + log f(power | x, nu, k) of every choice; ``powers`` the power of every head and tail.
        """
        layout, count, batch = self.layout, self.n_intervals, len(obs)
        given = F.one_hot(interval, count).float()
        shown = given if self.conditional_commands else th.ones_like(given)
        obs = th.cat([obs[:, :-count].float(), shown], 1)
        latent = self.latent(obs)
        feasible = layout.mask_tail(obs)[:, :-count] > 0.5
        # The deadband applies while the current command can be retained.
        bounds = layout.deadband_tail(obs).reshape(batch, layout.n_heads, 2)
        lower, upper = th.where(feasible[:, self.head_hold, None], bounds, th.zeros_like(bounds)).unbind(-1)
        shape = (batch, layout.n_heads, 2)
        if uniform is None:
            uniform = (th.full(shape, 0.5, dtype=th.float64, device=obs.device) if deterministic else
                       th.rand(shape, dtype=th.float64, device=obs.device, generator=generator))
        powers, densities = truncated_powers(
            self.power_mean(latent), self.power_log_std(latent).clamp(LOG_STD_MIN, LOG_STD_MAX), lower, upper,
            uniform.clamp(EDGE, 1 - EDGE))
        tails, gaps = reference_masses(lower, upper)

        # Every label has the same share of the reference; it cancels in the softmax. The deadband goes to HOLD.
        no_power, possible = powers.new_zeros(batch, 1), feasible[:, self.label]
        weight = possible * th.cat([no_power + 1, tails.flatten(1)], 1)[:, self.tail]
        retained = (feasible[:, self.head_label] * gaps) @ self.owner
        weight = th.cat([weight[..., :1] + retained[..., None], weight[..., 1:]], -1)
        # A power range is a choice unless the deadband leaves nothing of it.
        ranges = th.cat([th.ones_like(feasible[:, :1]), th.stack((lower > 0, upper < 1), -1).flatten(1)], 1)
        allowed = possible & self.exists & ranges[:, self.tail]
        score = weight.clamp_min(TINY).log() + self.component_logits(latent).double()[:, self.logit]
        p = F.softmax(score.masked_fill(~allowed, -th.inf), -1)
        log_p, density = p.clamp_min(TINY).log(), th.cat([no_power, densities.flatten(1)], 1)[:, self.tail]
        if deterministic and points is None:
            index = p.argmax(-1, keepdim=True)
        else:
            if points is None:
                points = th.rand((batch, len(self.label), 1), dtype=th.float64, device=obs.device, generator=generator)
            index = pick(p, points)[..., None]

        def chosen(values):
            return values.expand(batch, -1, -1).gather(2, index)[..., 0]
        labels = given.new_zeros(batch, feasible.shape[1]).scatter(1, chosen(self.label), 1.0)
        slots = chosen(th.cat([no_power, powers.flatten(1)], 1)[:, self.tail])[:, self.slot_device].float()
        interval_code = 2 * interval[:, None].float() / max(count - 1, 1) - 1
        sizes = layout.component_counts[:-1]
        return {'action': th.cat([chosen(self.code), interval_code, slots], 1), 'encoding': th.cat([labels, given, slots], 1),
                'log_prob': (chosen(log_p).sum(1).float() + chosen(density).sum(1).float())[:, None],
                'entropy': -((p * log_p).sum((1, 2)).float() + (p * density).sum((1, 2)).float())[:, None],
                'probabilities': [p[:, device, :size] for device, size in enumerate(sizes)],
                'log_densities': [x[:, :size] for x, size in zip((log_p + density).unbind(1), sizes)],
                'powers': powers.float()}

    def every_choice(self, sample):
        """Encodings of all choices of one device with the other devices as in ``sample``, [batch, choices, entries]."""
        powers = sample['powers'].flatten(1)
        power = th.cat([th.zeros_like(powers[:, :1]), powers], 1)[:, self.row_tail]
        return sample['encoding'].detach()[:, None] * self.row_others + self.row_own + power[..., None] * self.row_slot

    def sample(self, obs, deterministic=False, generator=None):
        """A decision: interval, then commands."""
        p = self.interval_probabilities(obs)
        interval = p.argmax(1) if deterministic else draw(p, generator)
        return {**self.commands(obs, interval, deterministic=deterministic, generator=generator),
                'interval': interval, 'interval_probabilities': p}

    def forward(self, obs, deterministic=False):
        return self.sample(obs, deterministic)['action']

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)


class CommandCritic(nn.Module):
    """Twin Q networks over the commands in force after a decision and its interval.

    The networks take the encoded state, a one-hot label per factor and one power per slot. A device that retains its
    command appears with the entry of HOLD ('not sent'), its current mode and its current power. With
    ``critic_input='proposed'`` HOLD is a label of its own, without a power.
    """

    def __init__(self, layout: HybridLayout, current_commands: tuple[CurrentCommand, ...],
                 features_extractor: nn.Module, hidden: list[int], activation: type[nn.Module], *,
                 n_critics: int = 2, critic_input: str = 'executed'):
        super().__init__()
        if critic_input not in CRITIC_INPUTS:
            raise ValueError(f'critic_input must be one of {CRITIC_INPUTS}')
        self.layout, self.executed = layout, critic_input == 'executed'
        self.features_extractor = features_extractor
        for name, value in self._tables(layout, current_commands if self.executed else ()).items():
            self.register_buffer(name, value, persistent=False)
        self.q_networks = nn.ModuleList()
        for _ in range(n_critics):
            trunk, latent_dim = mlp(features_extractor.features_dim + layout.action_repr_dim, hidden, activation)
            self.q_networks.append(nn.Sequential(trunk, nn.Linear(latent_dim, 1)))

    @staticmethod
    def _tables(layout, current_commands) -> dict[str, th.Tensor]:
        """Labels of every factor in the encoding, and where the observation shows the current commands."""
        first = [layout.mask_slices[name].start for name in layout.names]
        carries = th.zeros(layout.mask_dim, layout.n_slots)                       # labels with a power in a slot
        for slot, factor, branches, _ in layout.slot_heads:
            for branch in branches:
                carries[first[factor] + branch, slot] = 1
        entries, dim = th.arange(layout.action_repr_dim), layout.mask_dim
        table = {'first': th.tensor(first), 'last': th.tensor([size - 1.0 for size in layout.branch_sizes]), 'carries': carries,
                 'hold': th.zeros_like(entries), 'has_command': th.zeros_like(entries, dtype=th.bool),
                 'not_sent': th.zeros(dim), 'mode_column': th.zeros(dim, dtype=th.long), 'mode': th.full((dim,), th.nan),
                 'power_column': th.zeros(layout.n_slots, dtype=th.long), 'power_mode_column': th.zeros(layout.n_slots, dtype=th.long),
                 'rated_power': th.ones(layout.n_slots)}
        for command in current_commands:
            start, slot = first[command.factor], layout.slot_of[command.factor]
            for entry in (*range(start, start + len(command.modes)), dim + slot):
                table['hold'][entry], table['has_command'][entry] = start, True
            table['not_sent'][start] = 1
            for branch, mode in enumerate(command.modes[1:], 1):
                table['mode_column'][start + branch], table['mode'][start + branch] = command.mode_column, mode
            table['power_column'][slot], table['power_mode_column'][slot] = command.power_column, command.mode_column
            table['rated_power'][slot] = command.rated_power
        return table

    def one_hot(self, action):
        """One-hot labels and powers of a flat action; the power is zero where the label has none."""
        codes, powers = action.split([self.layout.n_factors, self.layout.n_slots], 1)
        branch = th.round((codes + 1.0) * self.last / 2.0).clamp_min(0).minimum(self.last).long()
        labels = codes.new_zeros(len(action), self.layout.mask_dim).scatter(1, self.first + branch, 1.0)
        return th.cat([labels, powers * (labels @ self.carries)], 1)

    def held(self, obs):
        """Entries of an encoding for the commands that the devices keep executing: 'not sent', mode and power."""
        labels = self.not_sent + (obs[:, self.mode_column] == self.mode)
        power = 2 * obs[:, self.power_column] / self.rated_power - 1
        return th.cat([labels, th.where(obs[:, self.power_mode_column] != 0, power, th.zeros_like(power))], 1)

    def in_force(self, held, encoding, rows=None):
        """``encoding`` with every HOLD replaced by the command that the device keeps executing.

        ``held`` belongs to the states; ``rows`` gives the state of every encoding (default: one each).
        """
        if not self.executed:
            return encoding
        retained = (encoding[:, self.hold] > 0.5) & self.has_command
        return th.where(retained, held if rows is None else held[rows], encoding)

    def forward(self, obs, encoding):
        """Q values of decisions given as one-hot labels and powers."""
        obs = obs.float()
        x = th.cat([self.features_extractor(obs), self.in_force(self.held(obs), encoding)], 1)
        return tuple(q(x) for q in self.q_networks)

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)


class IntervalFirstPolicy(SACPolicy):
    """Container of the actor, the critics and their targets."""

    actor_class: type[IntervalFirstActor] = IntervalFirstActor

    def __init__(self, *args, layout: HybridLayout, current_commands: tuple[CurrentCommand, ...],
                 conditional_commands: bool, critic_input: str, **kwargs):
        self.options = {'layout': layout, 'current_commands': current_commands,
                        'conditional_commands': conditional_commands, 'critic_input': critic_input}
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        return {**super()._get_constructor_parameters(), **self.options}

    def _build(self, lr_schedule) -> None:
        options, activation = self.options, self.net_args['activation_fn']
        self.actor = self.actor_class(
            options['layout'], self.make_features_extractor(), list(self.actor_kwargs['net_arch']), activation,
            conditional_commands=options['conditional_commands']).to(self.device)
        self.critic = CommandCritic(
            options['layout'], options['current_commands'], self.make_features_extractor(),
            list(self.critic_kwargs['net_arch']), activation, n_critics=self.critic_kwargs['n_critics'],
            critic_input=options['critic_input']).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_target.set_training_mode(False)
        for network in (self.actor, self.critic):
            network.optimizer = self.optimizer_class(network.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


# ---------------------------------------------------------------- learning
class IntervalFirstSAC(RecordedLearning, SAC):
    """Learning of ST-MHSAC. Its clock is :class:`agents.clock.UpdateClockMixin` (see ``agents/registry.py``).

    :param entropy_coef: entropy coefficient alpha.
    :param duration_entropy: weight the entropy of the commands by w(nu); otherwise w = 1.
    :param equal_entropy: every interval has the mean of the weights w(nu) (control: the strength of the entropy terms
        stays, only the dependence on the length is removed).
    :param conditional_commands: the commands depend on the chosen interval; otherwise on the state alone.
    :param critic_input: 'executed' for the commands in force, 'proposed' for the commands as chosen.
    """

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {'MlpPolicy': IntervalFirstPolicy}

    def __init__(self, *args, entropy_coef: float = 0.05, duration_entropy: bool = True, equal_entropy: bool = False,
                 conditional_commands: bool = True, critic_input: str = 'executed', **kwargs):
        self.entropy_coef, self.duration_entropy = float(entropy_coef), bool(duration_entropy)
        self.equal_entropy = bool(equal_entropy)
        self.conditional_commands, self.critic_input = bool(conditional_commands), critic_input
        # The temperature of the parent class is not used.
        super().__init__(*args, ent_coef=0.0, target_entropy=0.0, **kwargs)

    def _setup_model(self) -> None:
        layout = attach_layout(self)
        if layout.names[-1] != NEXT:
            raise ValueError(f'the last factor of the layout must be {NEXT}')
        if 'current_commands' not in self.policy_kwargs:
            executed = self.critic_input == 'executed'
            self.policy_kwargs = {
                **self.policy_kwargs, 'conditional_commands': self.conditional_commands,
                'critic_input': self.critic_input,
                'current_commands': self.env.get_attr('current_commands')[0] if executed else ()}
        self.intervals = tuple(int(name) for name in layout.factors[-1].branches)
        self.replay_buffer_class = IntervalReplayBuffer
        self.replay_buffer_kwargs = {'gamma': self.gamma, 'intervals': self.intervals,
                                     'interval_column': layout.n_factors - 1}
        # Draws of the Bellman target do not disturb the random numbers of the rollout and of the actor loss.
        seed = int(self.seed) if self.seed is not None else int(th.initial_seed())
        self._target_generator = th.Generator(device=self.device)
        self._target_generator.manual_seed((seed + 1_000_003) % (2**63 - 1))
        super()._setup_model()

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        """The policy also acts during the warm-up, for uniformly drawn intervals."""
        obs = self._last_obs
        if self.num_timesteps < learning_starts:
            obs, count = np.array(obs, copy=True), len(self.intervals)
            obs[:, -count:] = np.eye(count)[np.random.randint(count, size=len(obs))]
        action, _ = self.predict(obs, deterministic=False)
        scaled = self.policy.scale_action(action)
        return self.policy.unscale_action(scaled), scaled

    def interval_weights(self):
        """Discounted length w(nu) of every interval, their mean with ``equal_entropy``, or 1 without ``duration_entropy``."""
        weights = tuple(sum(self.gamma ** j for j in range(steps)) if self.duration_entropy else 1.0
                        for steps in self.intervals)
        if self.equal_entropy:
            weights = (sum(weights) / len(weights),) * len(weights)
        return constant(weights, self.device, th.float32)

    def _interval_penalty(self, p):
        """alpha_nu log(|V| p(nu | x)): zero for the uniform distribution."""
        scale = self.entropy_coef * self.interval_weights().mean().double()
        return scale * (p.clamp_min(TINY).log() + np.log(p.shape[1]))

    def _next_value(self, obs):
        """Soft value of the next decision under the target critics, from one sample, [batch, 1]."""
        sample = self.actor.sample(obs, generator=self._target_generator)
        interval = sample['interval'][:, None]
        q = th.cat(self.critic_target(obs, sample['encoding']), 1).min(1, keepdim=True).values
        bonus = self.entropy_coef * self.interval_weights()[interval] * sample['log_prob']
        return q - bonus - self._interval_penalty(sample['interval_probabilities']).gather(1, interval).float()

    def _scorer(self, obs):
        """Function (rows, encodings, rows and columns that need a gradient) -> smaller Q of decisions in obs[rows].

        The state is encoded once. Gradients reach the encodings only.
        """
        critic = self.critic
        with th.no_grad():
            features, held = critic.features_extractor(obs.float()), critic.held(obs.float())

        def score(rows, encodings, grad_rows=None, grad_columns=None):
            return min_q_candidates(critic.q_networks, features, rows, critic.in_force(held, encodings, rows),
                                    grad_rows, grad_columns).squeeze(1)
        return score

    def _command_loss(self, obs, score):
        """Loss of the commands at one interval per state; the choices of one device are summed exactly."""
        layout, batch = self.actor.layout, len(obs)
        if self.conditional_commands:   # every interval needs suitable commands
            interval = th.randint(len(self.intervals), (batch,), device=obs.device)
        else:                           # one command for all intervals: weighted as the policy uses them
            with th.no_grad():
                interval = draw(self.actor.interval_probabilities(obs))
        sample = self.actor.commands(obs, interval)
        encodings, first = self.actor.every_choice(sample), th.arange(batch, device=obs.device)[:, None]
        choices, powered = encodings.shape[1], self.actor.row_powered      # the powers alone need a gradient
        q = score(first.expand(-1, choices).flatten(), encodings.flatten(0, 1), (first * choices + powered).flatten(),
                  th.arange(layout.mask_dim, layout.action_repr_dim, device=obs.device)).reshape(batch, choices)
        weight = (self.entropy_coef * self.interval_weights()[interval])[:, None]
        p, log_density = (th.cat(sample[name], 1) for name in ('probabilities', 'log_densities'))
        return (p * (weight * log_density - q)).sum(1).mean()

    def _random_numbers(self, batch, device):
        """Numbers of the powers and of the choice of every device, for one set of commands per state."""
        layout = self.actor.layout
        return (th.rand((batch, layout.n_heads, 2), dtype=th.float64, device=device),
                th.rand((batch, layout.n_factors - 1, 1), dtype=th.float64, device=device))

    @th.no_grad()
    def _interval_values(self, obs, score):
        """Soft value of every interval with the commands sampled for it, [batch, intervals].

        All intervals of a state use the same random numbers, so their differences carry no sampling noise of the
        commands.
        """
        batch, count = len(obs), len(self.intervals)
        rows = th.arange(batch, device=obs.device).repeat_interleave(count)
        uniform, points = self._random_numbers(batch, obs.device)
        sample = self.actor.commands(obs[rows], th.arange(count, device=obs.device).repeat(batch),
                                     uniform=uniform[rows], points=points[rows])
        q, entropy = score(rows, sample['encoding']).reshape(batch, count), sample['entropy'].reshape(batch, count)
        return (q + self.entropy_coef * self.interval_weights() * entropy).double()

    def _interval_loss(self, obs, score):
        """Loss of the interval choice, exact over all intervals; with its probabilities and values."""
        values, p = self._interval_values(obs, score), self.actor.interval_probabilities(obs)
        return (p * (self._interval_penalty(p) - values)).sum(1).mean(), p, values

    LOGGED = ('critic_loss', 'normalized_td_rmse', 'q1_q2_disagreement', 'command_loss',
              'interval_loss', 'interval_entropy', 'interval_value_spread', 'shortest_interval')

    def _gradient_step(self, batch):
        """One step of the critics, the actor and the targets; returns the values named in ``LOGGED``."""
        with th.no_grad():
            target = (batch.rewards + (1 - batch.dones) * batch.discounts
                      * self._next_value(batch.next_observations))
        values = self.critic(batch.observations, self.critic.one_hot(batch.actions))
        critic_loss = 0.5 * sum(F.mse_loss(q, target) for q in values)
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        self.critic.optimizer.step()
        with th.no_grad():
            errors = th.cat(values, 1) - target
            logged = [critic_loss, errors.square().mean().sqrt() / target.square().mean().sqrt().clamp_min(1e-6),
                      (values[0] - values[1]).abs().mean()]

        # The improved critics score the actor; their parameters receive no gradient here.
        score = self._scorer(batch.observations)
        loss = self._command_loss(batch.observations, score)
        logged.append(loss)
        if len(self.intervals) > 1:
            interval_loss, p, interval_values = self._interval_loss(batch.observations, score)
            loss = loss + interval_loss
            with th.no_grad():
                logged += [interval_loss, -(p * p.clamp_min(TINY).log()).sum(1).mean(),
                           interval_values.std(1).mean(), p[:, 0].mean()]
        self.actor.optimizer.zero_grad()
        loss.backward()
        self.actor.optimizer.step()
        polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
        return th.stack([value.detach().double() for value in logged])

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])
        for _ in range(gradient_steps):
            values = self.learn_from(self.replay_buffer.sample(batch_size))
            for name, value in zip(self.LOGGED, values):
                self.logger.record_mean(f'train/{name}', value)
        self._n_updates += gradient_steps
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        return ['policy', 'actor.optimizer', 'critic.optimizer'], []
