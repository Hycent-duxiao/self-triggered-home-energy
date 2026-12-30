"""Action feasibility and runtime safety filtering for the HEM environment.

This module deliberately sits between a controller and :class:`HEMEnv`:

    proposed action -> feasibility/shield -> executed action -> physical dynamics

The physical environment never rewrites a controller action.  The same
state-dependent constraint model is used both to expose a feasible hybrid-action
mask before sampling and to provide a final runtime fallback after sampling.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from hem.layout import LAYOUT, mode_of


SHIELDED_DEVICES = LAYOUT.names
INTERVENTION_KINDS = (
    'forced_dispatch', 'overwrite', 'alias_hold', 'deadband_hold',
)


def empty_intervention() -> dict[str, dict[str, int]]:
    return {
        device: {kind: 0 for kind in INTERVENTION_KINDS}
        for device in SHIELDED_DEVICES
    }


class HEMActionConstraints:
    """Single source of truth for state-dependent hard action feasibility.

    Only physical, task-validity, or explicitly configured command-interface
    constraints belong here.  Electricity-price rules and preferred schedules
    are control policies and must not be inserted into this component.
    """

    def __init__(self, system):
        self.system = system

    @staticmethod
    def _validate_deadband(fraction: float) -> float:
        fraction = float(fraction)
        if not 0.0 <= fraction < 0.5:
            raise ValueError('command deadband fraction must be in [0, 0.5)')
        return fraction

    @staticmethod
    def _normalized_gap(current_power: float, rated_power: float,
                        fraction: float) -> tuple[float, float]:
        """Forbidden target-power interval, normalized by the branch rating."""
        center = float(np.clip(current_power / rated_power, 0.0, 1.0))
        return max(0.0, center - fraction), min(1.0, center + fraction)

    def held_command(self, device: str) -> tuple[int, float]:
        """Zero-order-held (mode, power) register that a deadband compares to.

        The register can differ from the executed power: the cooling capacity limits
        the AC on mild days, the water temperature limits the EWH.
        """
        unit = getattr(self.system, device)
        mode = unit.state if device == 'AC' else unit.command_state
        return int(mode), float(unit.command_power)

    def rated_power(self, device: str) -> float:
        system = self.system
        if device == 'AC':
            return float(system.AC.nominal_power)
        if device == 'EWH':
            return float(system.EWH.nominal_power)
        raise ValueError(f'{device} has no continuous power')

    def continuous_deadband_metadata(self, fraction: float | None) -> np.ndarray:
        """Return forbidden power intervals of every conditional power head.

        Each head contributes ``[lower, upper]`` in normalized target-power
        coordinates.  ``[0, 0]`` means that the target mode differs from the
        held mode, so a mode change is meaningful at every power.  With a
        deadband of zero width both bounds of the held mode are the held power:
        they separate less from more power.  Without a deadband in the policy
        (None) all entries are zero.
        The actor uses these intervals to sample directly from the admissible
        continuous support instead of relying on post-sampling projection.
        """
        if fraction is None:
            return np.zeros(LAYOUT.deadband_dim, dtype=np.float32)
        fraction = self._validate_deadband(fraction)

        intervals = []
        for device_index, branch in LAYOUT.heads:
            device = LAYOUT.names[device_index]
            target_state = mode_of(device, branch)
            held_state, held_power = self.held_command(device)
            if target_state == held_state:
                intervals.extend(self._normalized_gap(
                    held_power, self.rated_power(device), fraction))
            else:
                intervals.extend((0.0, 0.0))
        return np.asarray(intervals, dtype=np.float32)

    def hybrid_branch_masks(
        self, include_semantic_aliases: bool = True, retention: bool = True,
    ) -> dict[str, np.ndarray]:
        """Return feasible branches for the current pre-action state.

        Physical/task constraints are always included. Exact command aliases
        are a separate structural choice: they exist even when the continuous
        deadband width is zero. Without ``retention`` HOLD is left only where a
        device can take no command, that is, while a washing cycle runs.
        """
        system = self.system
        occupancy = int(system.AMI.running_buffer['occupancy_history'][-1])
        if occupancy == 0:
            # If the AC is already active, hold would preserve an unsafe state.
            ac = [0, 1, 0, 0] if system.AC.state != 0 else [1, 1, 0, 0]
        else:
            ac = [1, 1, 1, 1]
        if include_semantic_aliases and system.AC.state == 0:
            # Re-sending OFF is exactly equivalent to HOLD.
            ac[1] = 0

        wm_running = system.WM.remaining_cycle_minutes > 0
        has_pending_job = bool(system.AMI.laundry_tracker.pending_demands)
        if wm_running:
            # Commands cannot alter a fixed running cycle; retain one canonical
            # branch instead of presenting three behaviorally identical actions.
            wm = [1, 0, 0]
        elif has_pending_job:
            wm = [1, 1, 1]
        else:
            wm = [1, 1, 0]
        if include_semantic_aliases and not wm_running:
            # An idle WM is already off; dispatch-off is a duplicate command.
            wm[1] = 0

        # High-limit regulation caps actual heating; a persistent heat command
        # remains meaningful when the tank subsequently loses heat or is drawn.
        ewh = [1, 1, 1]
        if include_semantic_aliases and system.EWH.command_state == 0:
            # Re-sending IDLE is exactly equivalent to HOLD.
            ewh[1] = 0
        if not retention:
            for branches in (ac, wm, ewh):
                branches[0] = int(not any(branches[1:]))
        return {
            'AC': np.asarray(ac, dtype=np.float32),
            'WM': np.asarray(wm, dtype=np.float32),
            'EWH': np.asarray(ewh, dtype=np.float32),
        }

    def project(
        self,
        proposed_action: dict[str, dict[str, Any]],
        *,
        canonicalize_aliases: bool,
        deadband_fraction: float,
    ):
        """Minimally project an action onto the runtime-safe set.

        This is a deterministic fallback, not a performance controller.  It
        returns both the executed action and an auditable intervention record.
        """
        system = self.system
        executed = copy.deepcopy(proposed_action)
        intervention = empty_intervention()
        deadband_fraction = self._validate_deadband(deadband_fraction)

        # AC must not remain active while the home is unoccupied.  Safety is a
        # property of the effective zero-order-held input, not packet dispatch.
        if int(system.AMI.running_buffer['occupancy_history'][-1]) == 0:
            ac = executed['AC']
            effective_state = (
                ac['state_expectation'] if ac['control'] == 1 else system.AC.state)
            if effective_state != 0:
                kind = 'overwrite' if ac['control'] == 1 else 'forced_dispatch'
                ac.update(control=1, state_expectation=0, power_expectation=0)
                intervention['AC'][kind] = 1

        # An idle WM may start only for a pending tracked job.  A running fixed
        # cycle is never rewritten, and raw demand pulses are not used here.
        if (system.WM.remaining_cycle_minutes <= 0
                and not system.AMI.laundry_tracker.pending_demands):
            wm = executed['WM']
            requested_start = wm['control'] == 1 and wm['state_expectation'] != 0
            if requested_start:
                wm.update(control=1, state_expectation=0, power_expectation=0)
                intervention['WM']['overwrite'] = 1

        # Exact semantic aliases are not a continuous deadband.  Keeping these
        # two operations separate allows each of them to be switched off on its own.
        # A command that was overwritten above can also repeat the current one.
        if canonicalize_aliases:
            ac = executed['AC']
            if (ac['control'] == 1 and int(ac['state_expectation']) == 0
                    and int(system.AC.state) == 0):
                ac['control'] = 0
                intervention['AC']['alias_hold'] = 1

            wm = executed['WM']
            if wm['control'] == 1:
                running = system.WM.remaining_cycle_minutes > 0
                idle_off = not running and int(wm['state_expectation']) == 0
                if running or idle_off:
                    wm['control'] = 0
                    intervention['WM']['alias_hold'] = 1

            ewh = executed['EWH']
            if (ewh['control'] == 1
                    and int(ewh['state_expectation']) == 0
                    and int(system.EWH.command_state) == 0):
                ewh['control'] = 0
                intervention['EWH']['alias_hold'] = 1

        if deadband_fraction > 0.0:
            fraction = deadband_fraction

            # AC compares against its zero-order-held set point.  A mode change
            # is always meaningful; the deadband applies only within one mode.
            ac = executed['AC']
            if ac['control'] == 1 and intervention['AC']['overwrite'] == 0:
                same_mode = int(ac['state_expectation']) == int(system.AC.state)
                difference = abs(float(ac['power_expectation']) - float(system.AC.command_power))
                threshold = fraction * float(system.AC.nominal_power)
                if same_mode and system.AC.state != 0 and difference < threshold:
                    ac['control'] = 0
                    intervention['AC']['deadband_hold'] = 1

            # EWH must be compared with the held command register rather than
            # actual power, which may be temporarily clipped by water-temperature high limit.
            ewh = executed['EWH']
            if ewh['control'] == 1:
                target_state = int(ewh['state_expectation'])
                same_mode = target_state == int(system.EWH.command_state)
                rated = system.EWH.nominal_power
                difference = abs(
                    float(ewh['power_expectation']) - float(system.EWH.command_power))
                if same_mode and (target_state == 0 or difference < fraction * float(rated)):
                    ewh['control'] = 0
                    intervention['EWH']['deadband_hold'] = 1

        return executed, intervention


class SafetyShield:
    """Controller/environment interface that records proposed and executed actions."""

    def __init__(
        self,
        constraints: HEMActionConstraints,
        enabled: bool,
        initial_action: dict,
        *,
        canonicalize_aliases: bool = False,
        deadband_fraction: float = 0.0,
    ):
        self.constraints = constraints
        self.enabled = bool(enabled)
        self.canonicalize_aliases = bool(canonicalize_aliases)
        self.deadband_fraction = constraints._validate_deadband(deadband_fraction)
        self.reset(initial_action)

    def reset(self, initial_action: dict) -> None:
        self.stats = empty_intervention()
        self.last_intervention = empty_intervention()
        self.last_proposed_action = copy.deepcopy(initial_action)
        self.last_executed_action = copy.deepcopy(initial_action)

    def apply(self, proposed_action: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        self.last_proposed_action = copy.deepcopy(proposed_action)
        if self.enabled:
            executed, intervention = self.constraints.project(
                proposed_action,
                canonicalize_aliases=self.canonicalize_aliases,
                deadband_fraction=self.deadband_fraction,
            )
        else:
            executed = copy.deepcopy(proposed_action)
            intervention = empty_intervention()

        self.last_intervention = intervention
        self.last_executed_action = copy.deepcopy(executed)
        for device in SHIELDED_DEVICES:
            for kind in INTERVENTION_KINDS:
                self.stats[device][kind] += intervention[device][kind]
        return executed
