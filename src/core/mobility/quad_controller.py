"""
Implementacja współdzielonego kontrolera stanu quada dla zespołu ratowniczego (`QuadMobilityController`).

Źródła operacyjne:
- Procedury SPD Grupy Podhalańskiej GOPR (`quad_capacity = 2` ratowników na 1 quada ATV: kierowca + nawigator).
- Taktyka „Park & Hike”: dojazd po sieci `quad_accessible == True` do `dismount_node`, zaparkowanie i odbiór w `RETURNING`.
"""

from __future__ import annotations

import math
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
    Planowanie trasy deleguje do `AbstractQuadRoutePlanner`.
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
        """Zwraca `ceil(group_size / quad_capacity)` (1 quad na 1-2 ratowników, 2 quady na 3-4 ratowników)."""
        capacity = max(1, int(self.garage_config.quad_capacity))
        return int(math.ceil(max(1, int(group_size)) / capacity))

    def try_checkout_for_group(
        self,
        base: Optional["RescueBase"],
        group_size: int,
        route_plan: QuadRoutePlan,
        disable_quads: bool = False,
    ) -> bool:
        """
        Atomowo pobiera wymaganą liczbę quadów (`ceil(group_size / quad_capacity)`) z garażu bazy
        wyłącznie wtedy, gdy cała grupa może jechać razem (nigdy nie rozrywa pary BHP / trójki STP).
        """
        if disable_quads or not route_plan.use_quad:
            return False

        if self._checked_out_quads > 0 or self.has_permanent_quad:
            if self._parked_at_node is None:
                self._is_mounted = True
            return self._is_mounted

        if base is None:
            return False

        needed_quads = self.required_quads_for_group(group_size)
        if base.available_quads < needed_quads:
            return False

        checked = 0
        for _ in range(needed_quads):
            if base.checkout_quad():
                checked += 1
            else:
                break

        if checked < needed_quads:
            for _ in range(checked):
                base.return_quad()
            return False

        self._checked_out_quads = checked
        self._is_mounted = True
        self._parked_at_node = None
        return True

    def park_quad(self, node_id: NodeId) -> None:
        """Parkuje quada(y) patrolu w węźle `node_id` przed zejściem pieszym w teren `quad_accessible == False`."""
        if self._is_mounted and (self._checked_out_quads > 0 or self.has_permanent_quad):
            self._is_mounted = False
            self._parked_at_node = node_id

    def remount_quad(self, current_node: NodeId) -> bool:
        """Wsiada z powrotem na zaparkowanego quada po dotarciu patrolu do `parked_at_node`."""
        if (
            self._parked_at_node is not None
            and current_node == self._parked_at_node
            and (self._checked_out_quads > 0 or self.has_permanent_quad)
        ):
            self._is_mounted = True
            self._parked_at_node = None
            return True
        return False

    def return_quads_to_home_base(
        self,
        base: Optional["RescueBase"],
        current_node: NodeId,
        home_base_node: NodeId,
    ) -> int:
        """
        Zwraca wszystkie wypożyczone quady do garażu macierzystej stacji wyłącznie po fizycznym powrocie
        do `home_base_node` (z odebranym wcześniej pojazdem: `parked_at_node is None`).
        """
        if current_node != home_base_node or self._parked_at_node is not None:
            return 0

        returned = 0
        if base is not None and self._checked_out_quads > 0:
            for _ in range(self._checked_out_quads):
                base.return_quad()
                returned += 1

        self._checked_out_quads = 0
        self._is_mounted = self.has_permanent_quad
        self._parked_at_node = None
        return returned
