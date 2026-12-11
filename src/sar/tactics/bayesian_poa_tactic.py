"""
Taktyka probabilistyczna sterowana modelem Bayesa (`BayesianPOASearchTactic` współpracująca z `AbstractPOAModel`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.routing.routing_interface import AbstractRoutingService
from src.sar.coordination.search_context import SearchOperationContext
from src.sar.tactics.tactic_interface import AbstractSearchTactic, NodeId


class BayesianPOASearchTactic(AbstractSearchTactic):
    """
    Kieruje zespół poszukiwawczy do obszarów o najwyższym aktualnym stosunku prawdopodobieństwa
    obecności `POA(v)` (z `context.poa_model`) do kosztu czasowego dotarcia.
    """

    def __init__(self, emphasize_water_barriers: bool = False) -> None:
        self.emphasize_water_barriers = bool(emphasize_water_barriers)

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
        """Wybiera węzeł maksymalizujący oczekiwany zysk detekcji na podstawie `context.poa_model`."""
        raise NotImplementedError("Szablon metody BayesianPOASearchTactic.choose_next_node do implementacji w Fazie 5.")
