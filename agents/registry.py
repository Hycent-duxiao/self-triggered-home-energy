"""Learning algorithms by the names used in ``configs/methods.yaml``, all on the common training clock."""

from __future__ import annotations

from agents.clock import UpdateClockMixin
from agents.da_ac import DAAC
from agents.hybrid_sac import HybridSAC
from agents.sac import RecordedSAC
from agents.st_mhsac import IntervalFirstSAC
from agents.taac import TAAC


class STMHSAC(UpdateClockMixin, IntervalFirstSAC):
    """The method of the paper."""


class ClockedSAC(UpdateClockMixin, RecordedSAC):
    pass


class ClockedHybridSAC(UpdateClockMixin, HybridSAC):
    pass


class ClockedDAAC(UpdateClockMixin, DAAC):
    pass


class ClockedTAAC(UpdateClockMixin, TAAC):
    pass


ALGORITHMS = {
    'st_mhsac': STMHSAC,
    'sac': ClockedSAC,
    'hybrid_sac': ClockedHybridSAC,
    'da_ac': ClockedDAAC,
    'taac': ClockedTAAC,
}
