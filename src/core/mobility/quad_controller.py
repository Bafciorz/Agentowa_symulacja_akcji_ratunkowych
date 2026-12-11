"""
Implementacja współdzielonego kontrolera stanu quada dla zespołu ratowniczego (`QuadMobilityController`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from src.core.mobility.quad_interface import (
    AbstractQuadMobilityController,
    NodeId,
    QuadGaragePolicyConfig,
)
from src.routing.rescuer.quad_route_planner import (
    AbstractQuadRoutePlanner,
    QuadRoutePlan,
    QuadRoutePlanner,
)

if TYPE_CHECKING:
    from src.core.base import RescueBase


class QuadMobilityController(AbstractQuadMobilityController):
    """
    Jedno źródło prawdy o stanie quada (`is_mounted`, `parked_at_node`, `checked_out_quads`) dla całego `PatrolGroup`.
    Planowanie trasy deleguje do `AbstractQuadRoutePlanner`, a wyliczanie ETA pozostaje w `Rescuer` / `PatrolGroup`.
    """

    def __init__(
        self,
        garage_config: Optional[QuadGaragePolicyConfig] = None,
        route_planner: Optional[AbstractQuadRoutePlanner] = None,
        has_permanent_quad: bool = False,
    ) -> None:
        self.garage_config = garage_config or QuadGaragePolicyConfig()
        self._route_planner: AbstractQuadRoutePlanner = route_planner or QuadRoutePlanner()
        self.has_permanent_quad = bool(has_permanent_quad)
        self._checked_out_quads: int = 0
        self._is_mounted: bool = bool(has_permanent_quad)
        self._parked_at_node: Optional[NodeId] = None

    @property
    def route_planner(self) -> AbstractQuadRoutePlanner:
        return self._route_planner

    @property
    def is_mounted(self) -> bool:
        return self._is_mounted

    @property
    def parked_at_node(self) -> Optional[NodeId]:
        return self._parked_at_node

    @property
    def checked_out_quads(self) -> int:
        return self._checked_out_quads

    def required_quads_for_group(self, group_size: int) -> int:
        """Zwraca `ceil(group_size / quad_capacity)`."""
        raise NotImplementedError("Szablon metody required_quads_for_group do implementacji w Fazie 2.")

    def try_checkout_for_group(
        self,
        base: Optional["RescueBase"],
        group_size: int,
        route_plan: QuadRoutePlan,
        disable_quads: bool = False,
    ) -> bool:
        """Atomowo pobiera quady z garażu bazy dla całej grupy."""
        raise NotImplementedError("Szablon metody try_checkout_for_group do implementacji w Fazie 2.")

    def park_quad(self, node_id: NodeId) -> None:
        """Parkuje quada w węźle `node_id` przed zejściem pieszym."""
        raise NotImplementedError("Szablon metody park_quad do implementacji w Fazie 2.")

    def remount_quad(self, current_node: NodeId) -> bool:
        """Podejmuje zaparkowanego quada po powrocie do `parked_at_node`."""
        raise NotImplementedError("Szablon metody remount_quad do implementacji w Fazie 2.")

    def return_quads_to_home_base(
        self,
        base: Optional["RescueBase"],
        current_node: NodeId,
        home_base_node: NodeId,
    ) -> int:
        """Zwraca wypożyczone quady do garażu macierzystej stacji `home_base_node`."""
        raise NotImplementedError("Szablon metody return_quads_to_home_base do implementacji w Fazie 2.")
