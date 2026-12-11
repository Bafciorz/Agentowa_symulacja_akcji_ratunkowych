"""
Taktyka sektorowego czesania pierścieni Koestera (`SectorSweepTactic` — NASAR Type II / Szybka Trójka STP GOPR).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from src.routing.routing_interface import AbstractRoutingService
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
    ) -> None:
        self.ring_radii_m = tuple(float(r) for r in ring_radii_m)
        self.prefer_off_path_forest = bool(prefer_off_path_forest)
        self.thorough_visual = bool(thorough_visual)
        self.sector_angle_bounds_rad = sector_angle_bounds_rad

    @property
    def name(self) -> str:
        return "SectorSweep (STP)"

    @property
    def pod_modifier(self) -> float:
        return 1.20 if self.thorough_visual else 1.10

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
        """Wybiera kolejny nieodwiedzony węzeł w aktywnym pierścieniu / sektorze kątowym wokół LKP."""
        raise NotImplementedError("Szablon metody SectorSweepTactic.choose_next_node do implementacji w Fazie 5.")

    def is_exhausted(
        self,
        current_node: NodeId,
        context: SearchOperationContext,
        routing_service: AbstractRoutingService,
    ) -> bool:
        """Sprawdza, czy zadane pierścienie wokół LKP zostały już pokryte."""
        raise NotImplementedError("Szablon metody SectorSweepTactic.is_exhausted do implementacji w Fazie 5.")
