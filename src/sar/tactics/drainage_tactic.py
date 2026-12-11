"""
Taktyka czesania cieków wodnych, żlebów i dolin potoków (`DrainageSearchTactic`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.routing.routing_interface import AbstractRoutingService
from src.sar.coordination.search_context import SearchOperationContext
from src.sar.tactics.tactic_interface import AbstractSearchTactic, NodeId


class DrainageSearchTactic(AbstractSearchTactic):
    """
    Schodzi zgodnie ze spadkiem wysokości (`elevation_change < 0`) do cieków (`is_stream` / `near_water`)
    i przeszukuje zlewnię w dół doliny (kluczowa dla `BACKCOUNTRY_SKIER`, `HIKER`, `GATHERER`, `CHILD`).
    """

    def __init__(self, max_radius_m: float = 5800.0) -> None:
        self.max_radius_m = float(max_radius_m)

    @property
    def name(self) -> str:
        return "DrainageSearch"

    @property
    def pod_modifier(self) -> float:
        return 1.05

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
        """Wybiera kolejny węzeł prowadzący w dół spadku terenu lub wzdłuż potoku."""
        raise NotImplementedError("Szablon metody DrainageSearchTactic.choose_next_node do implementacji w Fazie 5.")

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Sprawdza, czy korytarz zlewni w promieniu `max_radius_m` został już przeszukany."""
        raise NotImplementedError("Szablon metody DrainageSearchTactic.is_exhausted do implementacji w Fazie 5.")
