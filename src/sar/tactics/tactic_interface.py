"""
Kontrakt bazowy taktyk poszukiwawczych (`AbstractSearchTactic`), kompozyt wieloetapowy (`TacticPipeline`)
oraz tabela górskich kwartyli odległości ISRID (`ISRID_MOUNTAIN_QUARTILES`, Koester 2008).

Źródła literaturowe:
- Koester, R. J. (2008). *Lost Person Behavior: A Search and Rescue Guide on Where to Look —
  for Land, Air and Water*. dbS Productions (statystyki górskie ISRID Q25/Q50/Q75/Q95).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Union

import networkx as nx
import numpy as np

from src.routing.rescuee.rescuee_state import LostPersonCategory
from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import IMPASSABLE_WATER_TYPES, get_node_xy, is_passable_foot_edge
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
    Udostępnia również wspólne chronione metody pomocnicze dla taktyk pochodnych (dystans, woda, rezerwacja, krok A*).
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

    @staticmethod
    def _distance_m(graph: nx.DiGraph, node_a: NodeId, node_b: NodeId) -> float:
        """Wylicza odległość euklidesową [m] między węzłami na podstawie `get_node_xy` (fallback `0.0`/`inf`)."""
        if node_a == node_b:
            return 0.0
        xy_a = get_node_xy(graph, node_a)
        xy_b = get_node_xy(graph, node_b)
        if xy_a is not None and xy_b is not None:
            return math.hypot(xy_b[0] - xy_a[0], xy_b[1] - xy_a[1])
        edge_data = graph.get_edge_data(node_a, node_b) or graph.get_edge_data(node_b, node_a)
        if edge_data is not None:
            return float(edge_data.get("distance_2d", edge_data.get("distance_3d", 0.0)))
        return math.inf

    @staticmethod
    def _is_within_radius(graph: nx.DiGraph, center: NodeId, candidate: NodeId, max_radius_m: float) -> bool:
        """Sprawdza, czy węzeł leży w promieniu `max_radius_m` od `center` (lub dopuszcza brak współrzędnych)."""
        if center == candidate:
            return True
        xy_c = get_node_xy(graph, center)
        xy_n = get_node_xy(graph, candidate)
        if xy_c is None or xy_n is None:
            return True
        return math.hypot(xy_n[0] - xy_c[0], xy_n[1] - xy_c[1]) <= max_radius_m

    @staticmethod
    def _is_claimed_by_other(group_id: str, node_id: NodeId, context: SearchOperationContext) -> bool:
        """Zwraca `True`, jeśli inny patrol zarezerwował już węzeł `node_id` na tablicy koordynacyjnej."""
        for other_group, claimed_node in context.claimed_targets.items():
            if other_group != group_id and claimed_node == node_id:
                return True
        return False

    @staticmethod
    def _is_passable_edge(graph: nx.DiGraph, u: NodeId, v: NodeId) -> bool:
        """Zwraca `True`, jeśli krawędź `u -> v` nie wchodzi na nieprzekraczalną rzekę ani zbiornik wodny."""
        return is_passable_foot_edge(graph, u, v)

    @staticmethod
    def _is_water_node(graph: nx.DiGraph, node_id: NodeId) -> bool:
        """Sprawdza, czy węzeł reprezentuje przechodni ciek wodny lub strefę przybrzeżną (spójnie z modelem LPB)."""
        if node_id not in graph:
            return False
        data = graph.nodes[node_id]
        if data.get("water_type") in IMPASSABLE_WATER_TYPES:
            return False
        if data.get("is_stream") or data.get("near_water"):
            return True
        try:
            return float(data.get("water_proximity", 0.0)) > 0.0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _step_toward(
        current_node: NodeId,
        target_node: NodeId,
        routing_service: AbstractRoutingService,
        is_quad: bool = False,
    ) -> Optional[NodeId]:
        """Zwraca pierwszy krok (sąsiada) na najkrótszej ścieżce A* z `current_node` do `target_node`."""
        if current_node == target_node:
            return None
        try:
            path = routing_service.get_path(current_node, target_node, is_quad=is_quad)
        except Exception:
            if is_quad:
                try:
                    path = routing_service.get_path(current_node, target_node, is_quad=False)
                except Exception:
                    return None
            else:
                return None
        if len(path) >= 2:
            next_hop = path[1]
            graph = getattr(routing_service, "graph", None)
            if graph is not None and not graph.has_edge(current_node, next_hop):
                return None
            return next_hop
        return None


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
        """Deleguje wybór węzła bezpośrednio do aktywnej fazy (bez podwójnego BFS) i przechodzi dalej przy `None`."""
        while self._active_index < len(self._stages):
            stage = self._stages[self._active_index]
            chosen = stage.choose_next_node(
                group_id=group_id,
                current_node=current_node,
                context=context,
                routing_service=routing_service,
                rng=rng,
            )
            if chosen is not None:
                return chosen
            self._active_index += 1
        return None

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Zwraca `True`, gdy wszystkie pozostałe etapy potoku zgłosiły wyczerpanie obszaru."""
        for idx in range(self._active_index, len(self._stages)):
            if not self._stages[idx].is_exhausted(current_node, context, routing_service):
                return False
        return True
