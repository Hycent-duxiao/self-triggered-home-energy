"""Deterministic policy evaluation and best-checkpoint selection on the validation weeks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from hem.kpi import DEVICES, episode_totals, summarize
from pipeline.policies import save_policy


def json_safe(value):
    """Convert NumPy values and non-finite floats into strict JSON values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    """Write ``value`` atomically, so a reader never sees a partial file."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False))
    temporary.replace(path)


def _episode_trace(env, proposals: list[dict], intervals: list[int], episode: int) -> pd.DataFrame:
    """One row per state (reset record first) with all histories, rewards and proposals."""
    raw = env.unwrapped
    frame = pd.DataFrame({key[:-len('_history')]: values for key, values in raw.state.items()})
    for name, values in raw.reward_history.items():
        frame[f'reward_{name}'] = [np.nan, *values]
    for device in DEVICES:
        initial = raw.hem_env.init_action[device]
        for key, column in (('control', 'control'), ('state_expectation', 'state'),
                            ('power_expectation', 'power')):
            frame[f'{device}_proposed_{column}'] = [initial[key], *(p[device][key] for p in proposals)]
    frame['interval'] = [0, *intervals]   # base steps until the next planned decision, where the controller decided
    frame['decision'] = (frame['interval'] > 0).astype(int)
    frame.insert(0, 'episode', episode)
    return frame


def evaluate_policy(model, env, *, seed: int, trace: bool = False) -> dict:
    """Run every evaluation window of ``env`` once with the deterministic policy.

    ``env`` is the (possibly wrapped) evaluation environment; reseeding it with
    ``seed`` restarts the windows from the first one. Returns the pooled KPIs, the
    per-episode returns, totals and chosen intervals, the decisions per base step, and (with
    ``trace``) a step table of all episodes.
    """
    raw = env.unwrapped
    windows = len(raw.hem_env.episode_time_steps)
    totals, returns, chosen, decided, frames = [], [], [], [], []
    for episode in range(windows):
        observation, _ = env.reset(seed=seed) if episode == 0 else env.reset()
        proposals, intervals, episode_return, done = [], [], 0.0, False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            # A decision may cover several base steps (hem/decision_period.py).
            covered = info.get('proposals') or [info['shield']['proposed_device_action']]
            proposals += covered
            intervals += [info.get('decision_interval', 1)] + [0] * (len(covered) - 1)
            done = terminated or truncated
        totals.append(episode_totals(raw))
        returns.append(episode_return)
        chosen.append([steps for steps in intervals if steps])
        decided.append(len(chosen[-1]) / len(intervals))
        if trace:
            frames.append(_episode_trace(env, proposals, intervals, episode))
    kpis = summarize(totals)
    if not np.isclose(kpis['return'], np.mean(returns), rtol=1e-9, atol=1e-6):
        raise AssertionError('the KPI return differs from the summed step rewards')
    return {'kpis': kpis, 'returns': returns, 'episodes': totals, 'intervals': chosen,
            'decision_rate': float(np.mean(decided)),
            'trace': pd.concat(frames, ignore_index=True) if trace else None}


class ValidationCallback(BaseCallback):
    """Evaluate the policy every ``interval`` base steps and keep the best one.

    SB3 counts decisions; this callback counts the 5-min base steps they cover
    (``decision_steps`` of the step info) and stops the training at ``budget`` base steps.

    The best policy has the highest mean validation return; it is saved as ``policy.npz``.
    ``validation.json`` holds the step and the return of every validation.
    """

    def __init__(self, env, *, seed: int, interval: int, output: Path, budget: int | None = None, verbose: int = 1):
        super().__init__(verbose)
        if interval <= 0:
            raise ValueError('the validation interval must be positive')
        self.env, self.seed, self.interval, self.budget = env, int(seed), int(interval), budget
        self.output, self.env_steps = Path(output), 0
        self.steps: list[int] = []
        self.returns: list[float] = []

    def _on_step(self) -> bool:
        before = self.env_steps
        self.env_steps += sum(info.get('decision_steps', 1) for info in self.locals['infos'])
        if self.env_steps // self.interval > before // self.interval:
            self.validate(self.model, self.env_steps)
        return self.budget is None or self.env_steps < self.budget

    def validate(self, model, step: int) -> None:
        result = evaluate_policy(model, self.env, seed=self.seed)
        value, kpis = float(np.mean(result['returns'])), result['kpis']
        if value > max(self.returns, default=-np.inf):
            save_policy(model, self.output / 'policy.npz')
        self.steps.append(int(step))
        self.returns.append(value)
        self.record(finished=False)
        if self.verbose:
            print(f'validation step={step}: return={value:.2f} cost={kpis["cost_cents_per_hour"]:.2f} c/h '
                  f'discomfort={kpis["discomfort_rate"]:.3f} commands={kpis["command_rate"]:.4f}', flush=True)

    def record(self, *, finished: bool) -> dict:
        """Write and return the record of all validations so far."""
        best = int(np.argmax(self.returns))
        record = {'finished': finished, 'best_step': self.steps[best], 'best_return': self.returns[best],
                  'steps': self.steps, 'returns': self.returns}
        write_json(self.output / 'validation.json', record)
        return record
