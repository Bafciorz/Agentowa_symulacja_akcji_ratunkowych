"""
Taktyka NASAR Type I / SPD GOPR (`TrailHastySearchTactic` — Hasty Search & Szczegółowe Przeszukanie Dróg).

Źródła literaturowe:
- Koester, R. J. (2008). *Lost Person Behavior* — Hasty Search / Reflex Tasking (cechy liniowe, rozwidlenia, mosty).
- Doktryna Grupy Podhalańskiej GOPR — SPD (Szczegółowe Przeszukanie Dróg i szlaków z użyciem quadów ATV).
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import extract_edge_geometry
from src.sar.coordination.search_context import SearchOperationContext
from src.sar.tactics.tactic_interface import AbstractSearchTactic, NodeId


class TrailHastySearchTactic(AbstractSearchTactic):
    """
    Szybkie sprawdzenie cech liniowych (`on_path == True`), rozwidleń i mostów wychodzących od LKP.
    Może być realizowane na quadzie po odcinkach `quad_accessible == True`.
    """

    def __init__(
        self,
        max_radius_m: float = 5800.0,
        prefer_downhill_trails: bool = False,
        valley_containment: bool = False,
        thorough_roadside: bool = False,
        max_bfs_nodes: int = 400,
    ) -> None:
        self.max_radius_m = float(max_radius_m)
        self.prefer_downhill_trails = bool(prefer_downhill_trails)
        self.valley_containment = bool(valley_containment)
        self.thorough_roadside = bool(thorough_roadside)
        self.max_bfs_nodes = max(16, int(max_bfs_nodes))

    @property
    def name(self) -> str:
        return "TrailHastySearch (SPD)"

    @property
    def pod_modifier(self) -> float:
        return 1.05 if self.thorough_roadside else 0.90

    @property
    def requires_foot(self) -> bool:
        return False

    def _is_trail_edge(self, graph: nx.DiGraph, u: NodeId, v: NodeId) -> bool:
        """Sprawdza, czy krawędź należy do przechodnich cech liniowych sprawdzanych w SPD (szlak / droga / most)."""
        if not self._is_passable_edge(graph, u, v):
            return False
        edge_data = graph[u][v]
        if edge_data.get("on_path", False) or edge_data.get("quad_accessible", False):
            return True
        if edge_data.get("edge_type") == "bridge":
            return True
        if self.valley_containment and (edge_data.get("is_stream", False) or self._is_water_node(graph, v)):
            return True
        return False

    def _find_first_hop_to_unvisited_trail(
        self,
        graph: nx.DiGraph,
        start_node: NodeId,
        group_id: str,
        context: SearchOperationContext,
    ) -> Optional[NodeId]:
        """
        Ograniczone przeszukiwanie BFS po krawędziach szlakowych w promieniu `max_radius_m` od LKP,
        zwracające pierwszy krok prowadzący do najbliższego nieodwiedzonego i niezarezerwowanego węzła szlakowego.
        """
        queue: deque[Tuple[NodeId, Optional[NodeId]]] = deque([(start_node, None)])
        seen = {start_node}
        explored = 0

        while queue and explored < self.max_bfs_nodes:
            node, first_hop = queue.popleft()
            explored += 1

            for nb in graph.successors(node):
                if nb in seen:
                    continue
                if not self._is_trail_edge(graph, node, nb):
                    continue
                if not self._is_within_radius(graph, context.lkp_node, nb, self.max_radius_m):
                    continue

                hop = nb if first_hop is None else first_hop
                if nb not in context.visited_nodes and not self._is_claimed_by_other(group_id, nb, context):
                    return hop

                seen.add(nb)
                queue.append((nb, hop))

        return None

    def choose_next_node(
        self,
        group_id: str,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[NodeId]:
        """
        Wybiera kolejny nieodwiedzony węzeł szlakowy w promieniu `max_radius_m` od LKP
        z premią dla rozwidleń (stopień >= 3), mostów, spadku szlaku (dla `TRAIL_RUNNER` / `BACKCOUNTRY_SKIER`)
        oraz lokalnego `POA(v)`. Po wyczerpaniu bezpośrednich sąsiadów przechodzi korytarzem szlakowym
        do kolejnej nieodwiedzonej odnogi; gdy brak takich węzłów zwraca `None`.
        """
        graph = getattr(routing_service, "graph", None)
        if graph is None or current_node not in graph:
            return None

        unvisited_scored: List[Tuple[float, NodeId]] = []
        for nb in graph.successors(current_node):
            if not self._is_trail_edge(graph, current_node, nb):
                continue
            if not self._is_within_radius(graph, context.lkp_node, nb, self.max_radius_m):
                continue
            if nb in context.visited_nodes or self._is_claimed_by_other(group_id, nb, context):
                continue

            edge_data = graph[current_node][nb]
            score = 100.0

            # Premia za punkty decyzyjne (rozwidlenia szlaków o stopniu >= 3)
            trail_deg = sum(1 for nxt in graph.successors(nb) if self._is_trail_edge(graph, nb, nxt))
            if trail_deg >= 3:
                score += 12.0

            # Premia za mosty i przekroczenia potoków
            if edge_data.get("edge_type") == "bridge" or self._is_water_node(graph, nb):
                score += 15.0

            # Premia za przejezdność quadem (szybszy zasięg SPD)
            if edge_data.get("quad_accessible", False):
                score += 5.0

            if self.prefer_downhill_trails or self.valley_containment:
                geom = extract_edge_geometry(graph, current_node, nb)
                if geom.delta_h_m < -0.5:
                    score += 18.0 if self.valley_containment else 10.0

            if context.poa_model is not None:
                score += 25.0 * context.poa_model.get_node_poa(nb)

            if rng is not None:
                score += float(rng.uniform(0.0, 1e-3))

            unvisited_scored.append((score, nb))

        if unvisited_scored:
            unvisited_scored.sort(key=lambda item: item[0], reverse=True)
            return unvisited_scored[0][1]

        return self._find_first_hop_to_unvisited_trail(graph, current_node, group_id, context)

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Zwraca `True`, gdy w promieniu `max_radius_m` brak nieodwiedzonych, osiągalnych węzłów szlakowych."""
        graph = getattr(routing_service, "graph", None)
        if graph is None or current_node not in graph:
            return True
        return self._find_first_hop_to_unvisited_trail(graph, current_node, "", context) is None
