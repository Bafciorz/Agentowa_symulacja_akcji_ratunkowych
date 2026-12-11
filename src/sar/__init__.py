"""
Moduł SAR (Search and Rescue — Poszukiwania Zaginionych WiSAR, niezależny od warstwy `src.core`):
- lost_person.py: Fasada obiektu zaginionego turysty (LPB / ISRID / Koester).
- search_manager.py: Fizyka detekcji sensorowej na siatce terenu (promień widoczności i POD).
- poa/: Estymacja Monte Carlo i bayesowska aktualizacja mapy prawdopodobieństwa (`AbstractPOAModel`, `BayesianPOAModel`).
- coordination/: `LostPersonSpec`, `ISRIDLostPersonProfileSampler`, `GroupStepCoordinator` i `SearchOperationContext`.
- tactics/: Strategie i potoki poszukiwawcze (`AbstractSearchTactic`, `TacticPipeline`, 4 taktyki, `ProfileTacticSelector`).
"""

from src.sar.coordination import (
    AbstractGroupStepCoordinator,
    AbstractLostPersonProfileSampler,
    GroupStepCoordinator,
    ISRIDLostPersonProfileSampler,
    LostPersonSpec,
    PatrolStep,
    SearchOperationContext,
)
from src.sar.lost_person import LostPerson
from src.sar.poa import AbstractPOAModel, BayesianPOAModel
from src.sar.search_manager import SearchConfig, SearchManager
from src.sar.tactics import (
    ISRID_MOUNTAIN_QUARTILES,
    AbstractSearchTactic,
    AbstractTacticSelector,
    BayesianPOASearchTactic,
    DrainageSearchTactic,
    ISRIDMountainQuartiles,
    ProfileTacticSelector,
    SectorSweepTactic,
    TacticPipeline,
    TrailHastySearchTactic,
)

__all__ = [
    "LostPerson",
    "SearchConfig",
    "SearchManager",
    "AbstractPOAModel",
    "BayesianPOAModel",
    "LostPersonSpec",
    "AbstractLostPersonProfileSampler",
    "ISRIDLostPersonProfileSampler",
    "PatrolStep",
    "AbstractGroupStepCoordinator",
    "GroupStepCoordinator",
    "SearchOperationContext",
    "ISRIDMountainQuartiles",
    "ISRID_MOUNTAIN_QUARTILES",
    "AbstractSearchTactic",
    "TacticPipeline",
    "TrailHastySearchTactic",
    "DrainageSearchTactic",
    "SectorSweepTactic",
    "BayesianPOASearchTactic",
    "AbstractTacticSelector",
    "ProfileTacticSelector",
]
