"""
Taktyka NASAR Type I / SPD GOPR (`TrailHastySearchTactic` — Hasty Search & Szczegółowe Przeszukanie Dróg).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.routing.routing_interface import AbstractRoutingService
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
    ) -> None:
        self.max_radius_m = float(max_radius_m)
        self.prefer_downhill_trails = bool(prefer_downhill_trails)
        self.valley_containment = bool(valley_containment)
        self.thorough_roadside = bool(thorough_roadside)

    @property
    def name(self) -> str:
        return "TrailHastySearch (SPD)"

    @property
    def pod_modifier(self) -> float:
        return 1.05 if self.thorough_roadside else 0.90

    @property
    def requires_foot(self) -> bool:
        return False

    def choose_next_node(
        self,
        group_id: str,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[NodeId]:
        """Wybiera kolejny nieodwiedzony węzeł szlakowy w promieniu `max_radius_m` od LKP."""
        raise NotImplementedError("Szablon metody TrailHastySearchTactic.choose_next_node do implementacji w Fazie 5.")

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Sprawdza, czy osiągalne szlaki w promieniu `max_radius_m` zostały już sprawdzone."""
        raise NotImplementedError("Szablon metody TrailHastySearchTactic.is_exhausted do implementacji w Fazie 5.")
