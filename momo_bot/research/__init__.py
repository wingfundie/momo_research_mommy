"""Causal crypto momentum research system.

This package is deliberately isolated from the production bot.  Its public
interfaces are versioned, deterministic, and safe to run in shadow mode.
"""

from . import pairs
from .models import (
    ActualFundingRecord,
    AssetIdentity,
    FundingEvent,
    PortfolioRun,
    BreakoutEligibilityRecord,
    PriceSegment,
    SignalRecord,
    UniverseSnapshot,
)

__all__ = [
    "pairs",
    "ActualFundingRecord",
    "AssetIdentity",
    "FundingEvent",
    "PortfolioRun",
    "BreakoutEligibilityRecord",
    "PriceSegment",
    "SignalRecord",
    "UniverseSnapshot",
]
