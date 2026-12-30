"""Selection of episode windows within the simulated data."""

from __future__ import annotations

import numpy as np


class EpisodeTracker:
    """Chooses the start and end state index of each episode.

    Indices refer to stored states: an episode of T transitions spans the states
    ``start .. start + T``. Windows either come as an explicit list of
    ``(start, end)`` pairs (evaluation) or are cut from ``[first, last]`` with a fixed
    length, starting at every step (rolling) or at multiples of the length.
    """

    def __init__(self, simulation_start_time_step: int, simulation_end_time_step: int):
        self.simulation_start_time_step = int(simulation_start_time_step)
        self.simulation_end_time_step = int(simulation_end_time_step)
        self.episode = -1
        self.episode_start_time_step: int | None = None
        self.episode_end_time_step: int | None = None
        self._rng: np.random.Generator | None = None

    @property
    def episode_time_steps(self) -> int:
        return self.episode_end_time_step - self.episode_start_time_step

    def windows(self, episode_time_steps, rolling: bool) -> list[tuple[int, int]]:
        if isinstance(episode_time_steps, list):
            return episode_time_steps
        first = self.simulation_start_time_step
        last = self.simulation_end_time_step - episode_time_steps
        stride = 1 if rolling else episode_time_steps
        return [(start, start + episode_time_steps) for start in range(first, last + 1, stride)]

    def next_episode(self, episode_time_steps, rolling_episode_split: bool,
                     random_episode_split: bool, random_seed: int) -> None:
        """Advance to the next window: random draw for training, round robin otherwise."""
        self.episode += 1
        windows = self.windows(episode_time_steps, rolling_episode_split)
        if random_episode_split:
            if self._rng is None:
                self._rng = np.random.default_rng(np.random.SeedSequence(int(random_seed)))
            index = int(self._rng.integers(len(windows)))
        else:
            index = self.episode % len(windows)
        self.episode_start_time_step, self.episode_end_time_step = windows[index]

    def reseed(self, seed: int) -> None:
        """Restart window sampling from an independent reproducible stream."""
        self._rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
        self.episode = -1
