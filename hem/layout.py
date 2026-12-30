"""Masked hybrid action layout of the household and the command of every branch.

The structure (factors, branches, power heads, masks, deadband intervals) follows
the contract in :mod:`hybrid_space`; this module fills it in for the three devices
and adds the command mode (``state_expectation``) that each branch transmits.
The environment, the shield and the controllers all derive their shapes from it.
"""

from __future__ import annotations

from hybrid_space import Factor, HybridLayout

LAYOUT = HybridLayout((
    Factor('AC', ('hold', 'off', 'cool', 'heat'), powered=(2, 3)),
    Factor('WM', ('hold', 'off', 'start')),
    Factor('EWH', ('hold', 'idle', 'heat'), powered=(2,)),
))

# Command mode of each branch; HOLD (branch 0) transmits no command.
BRANCH_MODES = {
    'AC': (None, 0, -1, 1),
    'WM': (None, 0, 1),
    'EWH': (None, 0, 1),
}


def mode_of(device: str, branch: int) -> int:
    """Command mode transmitted by ``branch`` of ``device``."""
    if branch == 0:
        raise ValueError('HOLD transmits no command mode')
    return BRANCH_MODES[device][branch]
