"""
Taktyka sektorowego czesania pierścieni Koestera (`SectorSweepTactic` — NASAR Type II / Szybka Trójka STP GOPR).

Źródła literaturowe:
- Koester, R. J. (2008). *Lost Person Behavior* — model „Koła Rowerowego” (Hub, Q25, Q50, sektory) oraz
  wysoka gęstość wykryć w bliskim promieniu dla osób z demencją (0–300 m) i dzieci (0–800 m).
- Doktryna Grupy Podhalańskiej GOPR — Szybka Trójka Poszukiwawcza (STP) w czesaniu sektorowym.
"""

from __future__ import annotations

from collections import deque
import math
from typing import List, Optional, Tuple

import networkx as nx
import numpy as np

from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import get_node_xy
from src.sar.coordination.search_context import SearchOperationContext
from src.sar.tactics.tactic_interface import AbstractSearchTactic, NodeId


class SectorSweepTactic(AbstractSearchTactic):
    """
    Dokładne przeszukiwanie pierścieni odległości (Hub / Q1 / Q2) wokół LKP w szyku STP
    (np. ciasny Hub `0-300 m` dla `DEMENTIA`, pierścienie leśne `0-800-1800 m` dla `GATHERER` i `CHILD`).
    """

    def __init__(
        self,
        ring_radii_m: Tuple[float, ...] = (800.0, 1800.0),
        prefer_off_path_forest: bool = False,
        thorough_visual: bool = False,
        sector_angle_bounds_rad: Optional[Tuple[float, float]] = None,
        max_bfs_nodes: int = 400,
    ) -> None:
        radii = sorted(max(1.0, float(r)) for r in ring_radii_m)
        self.ring_radii_m: Tuple[float, ...] = tuple(radii) if radii else (800.0, 1800.0)
        self.prefer_off_path_forest = bool(prefer_off_path_forest)
        self.thorough_visual = bool(thorough_visual)
        self.sector_angle_bounds_rad = sector_angle_bounds_rad
        self.max_bfs_nodes = max(16, int(max_bfs_nodes))

    @property
    def name(self) -> str:
        return "SectorSweep (STP)"

    @property
    def pod_modifier(self) -> float:
        return 1.20 if self.thorough_visual else 1.10

    @property
    def requires_foot(self) -> bool:
        return True

    def _in_sector(self, graph: nx.DiGraph, lkp_node: NodeId, candidate: NodeId) -> bool:
        """Sprawdza, czy kandydat mieści się w zadanym sektorze kątowym wokół LKP (jeśli skonfigurowano)."""
        if self.sector_angle_bounds_rad is None or candidate == lkp_node:
            return True
        xy_lkp = get_node_xy(graph, lkp_node)
        xy_cand = get_node_xy(graph, candidate)
        if xy_lkp is None or xy_cand is None:
            return True

        angle = math.atan2(xy_cand[1] - xy_lkp[1], xy_cand[0] - xy_lkp[0])
        low, high = self.sector_angle_bounds_rad
        two_pi = 2.0 * math.pi
        norm_angle = (angle - low) % two_pi
        norm_span = (high - low) % two_pi
        if norm_span <= 1e-9:
            return True
        return norm_angle <= norm_span

    def _find_first_hop_in_ring(
        self,
        graph: nx.DiGraph,
        start_node: NodeId,
        radius_m: float,
        group_id: str,
        context: SearchOperationContext,
    ) -> Optional[NodeId]:
        """Ograniczone BFS w promieniu `radius_m` od LKP szukające najbliższego nieodwiedzonego węzła sektora."""
        queue: deque[Tuple[NodeId, Optional[NodeId]]] = deque([(start_node, None)])
        seen = {start_node}
        explored = 0

        while queue and explored < self.max_bfs_nodes:
            node, first_hop = queue.popleft()
            explored += 1

            for nb in graph.successors(node):
                if nb in seen:
                    continue
                if not self._is_passable_edge(graph, node, nb):
                    continue
                if not self._is_within_radius(graph, context.lkp_node, nb, max(radius_m, self.ring_radii_m[-1])):
                    continue

                hop = nb if first_hop is None else first_hop
                if (
                    nb not in context.visited_nodes
                    and not self._is_claimed_by_other(group_id, nb, context)
                    and self._is_within_radius(graph, context.lkp_node, nb, radius_m)
                    and self._in_sector(graph, context.lkp_node, nb)
                ):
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
        Przeszukuje kolejno pierścienie `ring_radii_m` od najmniejszego (Hub) do największego:
        - w aktywnym pierścieniu preferuje nieodwiedzonych sąsiadów o wysokim `POA`,
        - przy `prefer_off_path_forest=True` (`GATHERER`) premiuje gęsty las poza szlakiem (`not on_path`),
        - przy `thorough_visual=True` (`DEMENTIA`, `CHILD`) premiuje bliskość LKP i schronienia/cieki.
        """
        graph = getattr(routing_service, "graph", None)
        if graph is None or current_node not in graph:
            return None

        for ring_r in self.ring_radii_m:
            scored: List[Tuple[float, NodeId]] = []
            for nb in graph.successors(current_node):
                if not self._is_passable_edge(graph, current_node, nb):
                    continue
                if nb in context.visited_nodes or self._is_claimed_by_other(group_id, nb, context):
                    continue
                if not self._is_within_radius(graph, context.lkp_node, nb, ring_r):
                    continue
                if not self._in_sector(graph, context.lkp_node, nb):
                    continue

                dist_lkp = self._distance_m(graph, context.lkp_node, nb)
                closeness = 1.0 - min(1.0, (dist_lkp / ring_r) if math.isfinite(dist_lkp) else 0.5)
                score = 100.0 + 20.0 * closeness

                edge_data = graph[current_node][nb]
                node_data = graph.nodes[nb]

                if self.prefer_off_path_forest:
                    if not edge_data.get("on_path", False):
                        score += 25.0
                    forest_density = float(node_data.get("forest_density", 0.0))
                    eta = float(node_data.get("eta_roughness", 1.0))
                    if forest_density > 0.3:
                        score += 20.0 * forest_density
                    elif eta > 1.2:
                        score += 10.0

                if self.thorough_visual:
                    score += 15.0 * closeness
                    if self._is_water_node(graph, nb) or node_data.get("is_shelter", False):
                        score += 12.0

                if context.poa_model is not None:
                    score += 40.0 * context.poa_model.get_node_poa(nb)

                if rng is not None:
                    score += float(rng.uniform(0.0, 1e-3))

                scored.append((score, nb))

            if scored:
                scored.sort(key=lambda item: item[0], reverse=True)
                return scored[0][1]

            bfs_hop = self._find_first_hop_in_ring(graph, current_node, ring_r, group_id, context)
            if bfs_hop is not None:
                return bfs_hop

        return None

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Sprawdza, czy wszystkie zdefiniowane pierścienie `ring_radii_m` wokół LKP zostały już pokryte."""
        graph = getattr(routing_service, "graph", None)
        if graph is None or current_node not in graph:
            return True
        max_ring = self.ring_radii_m[-1]
        return self._find_first_hop_in_ring(graph, current_node, max_ring, "", context) is None
