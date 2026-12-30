"""Queue of washing-machine tasks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LaundryTracker:
    """First-in-first-out queue of washing-machine tasks and their service statistics.

    A task arrives at a state endpoint and is served by the next cycle start. A start
    at the left end of an interval cannot serve a task that arrives at its right end,
    because the policy had not seen that task when it started the cycle. Waiting
    allowances are kept in whole minutes so that lateness has no binary rounding.
    """

    minutes_per_time_step: float
    max_pending_jobs: int
    pending_demands: list[tuple[int, int]] = field(default_factory=list)  # (arrival step, allowed min)
    served_count: int = 0
    on_time_count: int = 0
    total_count: int = 0
    service_delays: list[float] = field(default_factory=list)  # lateness of served tasks, minutes
    last_time_step: int = 0

    def __post_init__(self):
        if self.minutes_per_time_step <= 0 or self.max_pending_jobs <= 0:
            raise ValueError('minutes_per_time_step and max_pending_jobs must be positive')

    def register_arrival(self, arrived: bool, allowed_waiting_time: float, time_step: int) -> None:
        if arrived:
            if len(self.pending_demands) >= self.max_pending_jobs:
                raise OverflowError(f'more than {self.max_pending_jobs} pending laundry tasks; '
                                    'raise WM_ATTRIBUTES.max_pending_jobs')
            self.pending_demands.append((time_step, int(round(float(allowed_waiting_time)))))
            self.total_count += 1
        self.last_time_step = time_step

    def register_service_start(self, time_step: int) -> bool:
        """Serve the oldest pending task with a cycle that starts at ``time_step``."""
        if not self.pending_demands:
            return False
        arrival, allowed = self.pending_demands.pop(0)
        overdue = self._overdue_minutes(arrival, allowed, time_step)
        self.service_delays.append(overdue)
        self.served_count += 1
        self.on_time_count += int(overdue == 0.0)
        return True

    def _overdue_minutes(self, arrival: int, allowed_minutes: int, time_step: int) -> float:
        waited = (time_step - arrival) * self.minutes_per_time_step
        return float(max(0, waited - allowed_minutes))

    def current_delay(self, time_step: int) -> float:
        """Lateness of the oldest pending task, in steps (0 when on time or idle)."""
        if not self.pending_demands:
            return 0.0
        arrival, allowed = self.pending_demands[0]
        return self._overdue_minutes(arrival, allowed, time_step) / self.minutes_per_time_step

    def deadline_slacks(self, time_step: int) -> list[float]:
        """Minutes to each pending deadline, in queue order; negative once overdue."""
        return [float(allowed - (time_step - arrival) * self.minutes_per_time_step)
                for arrival, allowed in self.pending_demands]

    def snapshot(self, time_step: int) -> dict:
        """Queue state at ``time_step``; the slack vector is padded to ``max_pending_jobs``."""
        self.last_time_step = time_step
        slacks = self.deadline_slacks(time_step)
        return {'pending_count': len(slacks),
                'deadline_slacks': slacks + [0.0] * (self.max_pending_jobs - len(slacks)),
                'delayed_duration': self.current_delay(time_step)}

    @property
    def expired_pending_count(self) -> int:
        """Pending tasks whose deadline has already passed."""
        return sum(slack < 0.0 for slack in self.deadline_slacks(self.last_time_step))

    @property
    def resolved_count(self) -> int:
        """Tasks whose on-time outcome is known: started, or pending past the deadline."""
        return self.served_count + self.expired_pending_count

    @property
    def delay_sum(self) -> float:
        return float(sum(self.service_delays))

    def reset(self) -> None:
        self.pending_demands.clear()
        self.service_delays.clear()
        self.served_count = self.on_time_count = self.total_count = self.last_time_step = 0
