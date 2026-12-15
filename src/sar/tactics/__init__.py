"""Podpakiet tactics: rozszerzalne strategie poszukiwawcze WiSAR / GOPR (Strategy + Composite Pipeline)."""

from src.sar.tactics.bayesian_poa_tactic import BayesianPOASearchTactic
from src.sar.tactics.drainage_tactic import DrainageSearchTactic
from src.sar.tactics.profile_selector import AbstractTacticSelector, PipelineFactory, ProfileTacticSelector
from src.sar.tactics.sector_sweep_tactic import SectorSweepTactic
from src.sar.tactics.tactic_interface import (
    ISRID_MOUNTAIN_QUARTILES,
    AbstractSearchTactic,
    ISRIDMountainQuartiles,
    TacticPipeline,
)
from src.sar.tactics.trail_hasty_tactic import TrailHastySearchTactic

__all__ = [
    "ISRIDMountainQuartiles",
    "ISRID_MOUNTAIN_QUARTILES",
    "AbstractSearchTactic",
    "TacticPipeline",
    "TrailHastySearchTactic",
    "DrainageSearchTactic",
    "SectorSweepTactic",
    "BayesianPOASearchTactic",
    "PipelineFactory",
    "AbstractTacticSelector",
    "ProfileTacticSelector",
]
