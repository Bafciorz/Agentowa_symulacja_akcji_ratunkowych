"""
Kontrakt współdzielonego kontrolera mobilności quada ATV (`AbstractQuadMobilityController`).
Przypinany jako jedno źródło prawdy do `PatrolGroup` (lub ratownika solo), podczas gdy samo wyznaczanie
węzła przesiadkowego `dismount_node` deleguje do `AbstractQuadRoutePlanner` z warstwy `src.routing`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

from src.routing.rescuer.quad_route_planner import AbstractQuadRoutePlanner, QuadRoutePlan

if TYPE_CHECKING:
    from src.core.base import RescueBase

NodeId = Union[int, str]


@dataclass(frozen=True)
class QuadGaragePolicyConfig:
    """
    Zasady dysponowania quadami z garażu bazy GOPR.

    :param quad_capacity: Maksymalna liczba ratowników jadących wspólnie na 1 quadzie ATV (kierowca + nawigator = 2).
    """

    quad_capacity: int = 2


class AbstractQuadMobilityController(ABC):
    """
    Współdzielony stan pojazdu dla całego patrolu (`PatrolGroup`):
    zarządza wypożyczeniem quadów z garażu bazy, parkowaniem w `dismount_node` oraz odbiorem pojazdu w drodze powrotnej.
    """

    @property
    @abstractmethod
    def route_planner(self) -> AbstractQuadRoutePlanner:
        """Zwraca planer tras dwuetapowych „Park & Hike”."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_mounted(self) -> bool:
        """Czy patrol jedzie w tej chwili fizycznie na quadzie."""
        raise NotImplementedError

    @property
    @abstractmethod
    def parked_at_node(self) -> Optional[NodeId]:
        """Węzeł sieci `quad_accessible`, w którym pozostawiono zaparkowanego quada (lub `None`)."""
        raise NotImplementedError

    @property
    @abstractmethod
    def checked_out_quads(self) -> int:
        """Liczba quadów wypożyczonych z garażu macierzystej stacji `RescueBase`."""
        raise NotImplementedError

    @abstractmethod
    def required_quads_for_group(self, group_size: int) -> int:
        """Oblicza liczbę quadów `ceil(group_size / quad_capacity)` wymaganych do zabrania całej grupy razem."""
        raise NotImplementedError

    @abstractmethod
    def try_checkout_for_group(
        self,
        base: Optional["RescueBase"],
        group_size: int,
        route_plan: QuadRoutePlan,
        disable_quads: bool = False,
    ) -> bool:
        """Atomowo pobiera wymaganą liczbę quadów z garażu bazy wyłącznie wtedy, gdy cała grupa jedzie razem."""
        raise NotImplementedError

    @abstractmethod
    def park_quad(self, node_id: NodeId) -> None:
        """Parkuje quada(y) patrolu w węźle `node_id` przed zejściem pieszo poza sieć `quad_accessible`."""
        raise NotImplementedError

    @abstractmethod
    def remount_quad(self, current_node: NodeId) -> bool:
        """Wsiada z powrotem na zaparkowanego quada po dotarciu patrolu do `parked_at_node`."""
        raise NotImplementedError

    @abstractmethod
    def return_quads_to_home_base(
        self,
        base: Optional["RescueBase"],
        current_node: NodeId,
        home_base_node: NodeId,
    ) -> int:
        """Zwraca wszystkie wypożyczone quady do garażu macierzystej bazy po powrocie do `home_base_node`."""
        raise NotImplementedError
