"""
Taktyka probabilistyczna sterowana modelem Bayesa (`BayesianPOASearchTactic` współpracująca z `AbstractPOAModel`).

Źródła literaturowe:
- Koopman, B. O. (1980). *Search and Screening* — alokacja wysiłku poszukiwawczego proporcjonalna
  do ilorazu prawdopodobieństwa obecności `POA(v)` i kosztu dotarcia.
- Koester, R. J. (2008). *Lost Person Behavior* — bariery wodne i zakrzaczenia jako punkty zatrzymania dla `DEMENTIA`.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import IMPASSABLE_WATER_TYPES
from src.sar.coordination.search_context import SearchOperationContext
from src.sar.tactics.tactic_interface import AbstractSearchTactic, NodeId


class BayesianPOASearchTactic(AbstractSearchTactic):
    """
    Kieruje zespół poszukiwawczy do obszarów o najwyższym aktualnym stosunku prawdopodobieństwa
    obecności `POA(v)` (z `context.poa_model`) do kosztu czasowego/dystansu dotarcia.
    """

    def __init__(self, emphasize_water_barriers: bool = False, candidate_limit: int = 25) -> None:
        self.emphasize_water_barriers = bool(emphasize_water_barriers)
        self.candidate_limit = max(5, int(candidate_limit))

    @property
    def name(self) -> str:
        return "BayesianPOASearch"

    @property
    def pod_modifier(self) -> float:
        return 1.10

    @property
    def requires_foot(self) -> bool:
        return True

    def choose_next_node(
        self,
        group_id: str,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[NodeId]:
        """
        Wybiera spośród `top_candidate_nodes` węzeł maksymalizujący `POA(v) / (1 + dist_m / 200)`
        (z premią dla nieodwiedzonych węzłów oraz barier wodnych przy `emphasize_water_barriers=True`),
        a następnie zwraca pierwszy krok najkrótszej ścieżki A* w jego kierunku.
        """
        graph = getattr(routing_service, "graph", None)
        if graph is None or current_node not in graph:
            return None

        scored_targets: List[Tuple[float, NodeId]] = []
        if context.poa_model is not None:
            for cand_node, poa in context.poa_model.top_candidate_nodes(limit=self.candidate_limit):
                if cand_node == current_node or cand_node not in graph:
                    continue
                if graph.nodes[cand_node].get("water_type") in IMPASSABLE_WATER_TYPES:
                    continue
                if poa <= 0.0 or self._is_claimed_by_other(group_id, cand_node, context):
                    continue

                dist_m = self._distance_m(graph, current_node, cand_node)
                cost_denom = 1.0 + (dist_m / 200.0 if math.isfinite(dist_m) else 5.0)
                unvisited_boost = 1.5 if cand_node not in context.visited_nodes else 1.0
                water_boost = (
                    1.35 if (self.emphasize_water_barriers and self._is_water_node(graph, cand_node)) else 1.0
                )
                score = (poa * unvisited_boost * water_boost) / cost_denom
                if rng is not None:
                    score += float(rng.uniform(0.0, 1e-6))
                scored_targets.append((score, cand_node))

        scored_targets.sort(key=lambda item: item[0], reverse=True)
        for _, target_node in scored_targets:
            if self._is_passable_edge(graph, current_node, target_node):
                return target_node
            next_hop = self._step_toward(current_node, target_node, routing_service, is_quad=False)
            if next_hop is not None and self._is_passable_edge(graph, current_node, next_hop):
                return next_hop

        # Fallback: najrzadziej odwiedzony przechodni sąsiad (nigdy nie wchodzi na rzekę/zbiornik)
        passable_neighbors = [
            nb for nb in graph.successors(current_node) if self._is_passable_edge(graph, current_node, nb)
        ]
        neighbors = [nb for nb in passable_neighbors if not self._is_claimed_by_other(group_id, nb, context)]
        if not neighbors:
            neighbors = passable_neighbors
        if not neighbors:
            return None

        neighbors.sort(
            key=lambda nb: (
                nb in context.visited_nodes,
                context.edge_visit_counts.get((current_node, nb), 0),
                -(context.poa_model.get_node_poa(nb) if context.poa_model is not None else 0.0),
            )
        )
        return neighbors[0]
