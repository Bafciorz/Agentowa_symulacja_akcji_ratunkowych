"""
Taktyka czesania cieków wodnych, żlebów i dolin potoków (`DrainageSearchTactic`).

Źródła literaturowe:
- Koester, R. J. (2008). *Lost Person Behavior* — tendencja zaginionych w górach do schodzenia w dół
  linii spadku terenu (`drainage`) i gromadzenia się wzdłuż cieków wodnych (`is_stream` / `near_water`).
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Tuple

import networkx as nx
import numpy as np

from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import extract_edge_geometry
from src.sar.coordination.search_context import SearchOperationContext
from src.sar.tactics.tactic_interface import AbstractSearchTactic, NodeId


class DrainageSearchTactic(AbstractSearchTactic):
    """
    Schodzi zgodnie ze spadkiem wysokości (`delta_h < 0`) do cieków (`is_stream` / `near_water`)
    i przeszukuje zlewnię w dół doliny (kluczowa dla `BACKCOUNTRY_SKIER`, `HIKER`, `GATHERER`, `CHILD`).
    Zastępuje wcześniejszą metodę `SearchManager.choose_search_step`.
    """

    def __init__(self, max_radius_m: float = 5800.0, max_bfs_nodes: int = 400) -> None:
        self.max_radius_m = float(max_radius_m)
        self.max_bfs_nodes = max(16, int(max_bfs_nodes))

    @property
    def name(self) -> str:
        return "DrainageSearch"

    @property
    def pod_modifier(self) -> float:
        return 1.05

    @property
    def requires_foot(self) -> bool:
        return True

    def _find_first_hop_to_unvisited_drainage(
        self,
        graph: nx.DiGraph,
        start_node: NodeId,
        group_id: str,
        context: SearchOperationContext,
    ) -> Optional[NodeId]:
        """
        Ograniczone BFS szukające najbliższego nieodwiedzonego, niezarezerwowanego węzła zlewni
        (ciek wodny lub położony nie wyżej niż LKP + 15 m) w promieniu `max_radius_m`.
        """
        lkp_z = float(graph.nodes[context.lkp_node].get("z", 0.0)) if context.lkp_node in graph else 0.0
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
                if not self._is_within_radius(graph, context.lkp_node, nb, self.max_radius_m):
                    continue

                hop = nb if first_hop is None else first_hop
                edge_data = graph[node][nb]
                nb_z = float(graph.nodes[nb].get("z", lkp_z))
                is_drainage_node = (
                    self._is_water_node(graph, nb)
                    or bool(edge_data.get("is_stream", False))
                    or nb_z <= (lkp_z + 15.0)
                )

                if (
                    is_drainage_node
                    and nb not in context.visited_nodes
                    and not self._is_claimed_by_other(group_id, nb, context)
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
        Wybiera kolejny węzeł prowadzący w dół spadku terenu lub wzdłuż potoku:
        - silnie preferuje nieodwiedzonych sąsiadów z `delta_h < -1.0 m` oraz ciekami (`is_stream` / `near_water`),
        - przy `rng is None` wybiera deterministycznie najlepszy węzeł,
        - przy przekazanym `rng` losuje proporcjonalnie do wag zlewni (zachowując różnorodność i priorytet dolin),
        - gdy wszyscy bezpośredni sąsiedzi są odwiedzeni, wykonuje krok w stronę najbliższego nieodwiedzonego
          odcinka doliny w promieniu `max_radius_m`.
        """
        graph = getattr(routing_service, "graph", None)
        if graph is None or current_node not in graph:
            return None

        candidates: List[NodeId] = []
        weights: List[float] = []

        for nb in graph.successors(current_node):
            if not self._is_passable_edge(graph, current_node, nb):
                continue
            if nb in context.visited_nodes:
                continue
            if self._is_claimed_by_other(group_id, nb, context):
                continue
            if not self._is_within_radius(graph, context.lkp_node, nb, self.max_radius_m):
                continue

            geom = extract_edge_geometry(graph, current_node, nb)
            edge_data = graph[current_node][nb]
            is_water = self._is_water_node(graph, nb) or bool(edge_data.get("is_stream", False))

            w = 1.0
            if geom.delta_h_m < -1.0:
                w *= 3.0 + min(3.0, abs(geom.delta_h_m) / 25.0)
            elif geom.delta_h_m > 5.0:
                w *= 0.25

            if is_water:
                w *= 4.0

            if context.poa_model is not None:
                w *= 1.0 + 4.0 * context.poa_model.get_node_poa(nb)

            candidates.append(nb)
            weights.append(max(1e-6, w))

        if candidates:
            if rng is None:
                best_idx = int(np.argmax(weights))
                return candidates[best_idx]
            probs = np.array(weights, dtype=float)
            probs /= probs.sum()
            chosen_idx = int(rng.choice(len(candidates), p=probs))
            return candidates[chosen_idx]

        return self._find_first_hop_to_unvisited_drainage(graph, current_node, group_id, context)

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Sprawdza, czy korytarz zlewni w promieniu `max_radius_m` został już przeszukany."""
        graph = getattr(routing_service, "graph", None)
        if graph is None or current_node not in graph:
            return True
        return self._find_first_hop_to_unvisited_drainage(graph, current_node, "", context) is None
