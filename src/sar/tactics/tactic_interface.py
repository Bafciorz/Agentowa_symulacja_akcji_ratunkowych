"""
Kontrakt bazowy taktyk poszukiwawczych (`AbstractSearchTactic`), kompozyt wieloetapowy (`TacticPipeline`)
oraz tabela górskich kwartyli odległości ISRID (`ISRID_MOUNTAIN_QUARTILES`, Koester 2008).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from src.routing.rescuee.rescuee_state import LostPersonCategory
from src.routing.routing_interface import AbstractRoutingService
from src.sar.coordination.search_context import SearchOperationContext

NodeId = Union[int, str]


@dataclass(frozen=True)
class ISRIDMountainQuartiles:
    """
    Kwartyle odległości poziomej od LKP [m] w terenie górskim wg statystyk ISRID (Koester, 2008).
    """

    q25_m: float
    q50_m: float
    q75_m: float
    q95_m: float


ISRID_MOUNTAIN_QUARTILES: Dict[LostPersonCategory, ISRIDMountainQuartiles] = {
    LostPersonCategory.TRAIL_RUNNER: ISRIDMountainQuartiles(2400.0, 4800.0, 8900.0, 21000.0),
    LostPersonCategory.HIKER: ISRIDMountainQuartiles(1100.0, 3100.0, 5800.0, 18300.0),
    LostPersonCategory.GATHERER: ISRIDMountainQuartiles(800.0, 1800.0, 3200.0, 8500.0),
    LostPersonCategory.CHILD: ISRIDMountainQuartiles(800.0, 1600.0, 3200.0, 8000.0),
    LostPersonCategory.DEMENTIA: ISRIDMountainQuartiles(300.0, 800.0, 1900.0, 5100.0),
    LostPersonCategory.BACKCOUNTRY_SKIER: ISRIDMountainQuartiles(1500.0, 3500.0, 8000.0, 16000.0),
}


class AbstractSearchTactic(ABC):
    """
    Abstrakcyjny interfejs pojedynczej strategii poszukiwawczej (Strategy Pattern / Open-Closed Principle).
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Czytelna nazwa taktyki do logów operacyjnych symulacji."""
        raise NotImplementedError

    @property
    def pod_modifier(self) -> float:
        """Mnożnik dokładności czesania wpływający na efektywne POD."""
        return 1.0

    @property
    def requires_foot(self) -> bool:
        """Czy taktyka wymusza zejście z quada i poruszanie się wyłącznie pieszo."""
        return False

    @abstractmethod
    def choose_next_node(
        self,
        group_id: str,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[NodeId]:
        """Wybiera następny węzeł do przeszukania z `current_node` (lub `None`, gdy faza została wyczerpana)."""
        raise NotImplementedError

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Sprawdza, czy bieżąca faza taktyki wyczerpała swój docelowy obszar."""
        return False


class TacticPipeline(AbstractSearchTactic):
    """
    Kompozytowy potok faz poszukiwawczych (Composite / Chain of Strategies):
    płynnie przełącza patrol do następnej fazy po wyczerpaniu bieżącej (np. z `TrailHasty` do `BayesianPOA`).
    """

    def __init__(self, stages: Sequence[AbstractSearchTactic]) -> None:
        if not stages:
            raise ValueError("TacticPipeline wymaga co najmniej jednego etapu AbstractSearchTactic.")
        self._stages: List[AbstractSearchTactic] = list(stages)
        self._active_index: int = 0

    @property
    def current_stage(self) -> AbstractSearchTactic:
        """Zwraca aktualnie aktywny etap taktyki w potoku."""
        return self._stages[min(self._active_index, len(self._stages) - 1)]

    @property
    def name(self) -> str:
        return self.current_stage.name

    @property
    def pod_modifier(self) -> float:
        return self.current_stage.pod_modifier

    @property
    def requires_foot(self) -> bool:
        return self.current_stage.requires_foot

    def choose_next_node(
        self,
        group_id: str,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[NodeId]:
        """Deleguje wybór węzła do aktywnej fazy lub przechodzi do kolejnego etapu po wyczerpaniu bieżącego."""
        raise NotImplementedError("Szablon metody TacticPipeline.choose_next_node do implementacji w Fazie 5.")

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Zwraca `True` po wyczerpaniu wszystkich etapów w potoku."""
        raise NotImplementedError("Szablon metody TacticPipeline.is_exhausted do implementacji w Fazie 5.")
