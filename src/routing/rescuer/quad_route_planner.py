"""
Jedno źródło prawdy dla planowania dwuetapowych tras quadowych „Park & Hike” w warstwie `routing`.
Eliminuje duplikację wyszukiwania węzła przesiadkowego `dismount_node` pomiędzy poszczególnymi
implementacjami `AbstractRoutingService`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union

from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions

NodeId = Union[int, str]


@dataclass(frozen=True)
class QuadRouteConfig:
    """
    Parametry wyszukiwania punktu przesiadkowego `dismount_node` dla taktyki „Park & Hike”.

    :param allow_park_and_hike: Czy dopuszczać częściowy podjazd quadem do `dismount_node` i dalszy marsz pieszy.
    :param min_park_and_hike_gain_min: Minimalny zysk czasowy [min] względem trasy 100% pieszej uzasadniający użycie quada.
    :param candidate_search_radius_m: Promień [m] wokół celu do zawężenia kandydatów węzłów sieci `quad_accessible`.
    """

    allow_park_and_hike: bool = True
    min_park_and_hike_gain_min: float = 2.0
    candidate_search_radius_m: float = 3000.0


@dataclass(frozen=True)
class QuadRoutePlan:
    """
    Wynik zaplanowania trasy z opcjonalnym odcinkiem quadowym („Park & Hike”).

    :param use_quad: Czy użycie quada na pierwszym odcinku jest przejezdne i opłacalne czasowo.
    :param dismount_node: Węzeł pozostawienia quada (`destination` przy pełnym dojeździe lub węzeł przesiadkowy).
    :param quad_leg_time_min: Szacowany czas odcinka quadowego `origin -> dismount_node` [min].
    :param foot_leg_time_min: Szacowany czas odcinka pieszego `dismount_node -> destination` [min].
    """

    use_quad: bool
    dismount_node: Optional[NodeId] = None
    quad_leg_time_min: float = 0.0
    foot_leg_time_min: float = 0.0

    @property
    def estimated_total_time_min(self) -> float:
        """Łączny szacowany czas trasy dwuetapowej [min]."""
        return self.quad_leg_time_min + self.foot_leg_time_min


class AbstractQuadRoutePlanner(ABC):
    """Abstrakcyjny kontrakt planera tras dwuetapowych „Park & Hike” działającego na `AbstractRoutingService`."""

    @abstractmethod
    def plan_route(
        self,
        origin: NodeId,
        destination: NodeId,
        routing_service: AbstractRoutingService,
        quad_speed_factor: float,
        foot_speed_factor: float,
        weather: Optional[WeatherConditions] = None,
    ) -> QuadRoutePlan:
        """Buduje kompletny `QuadRoutePlan` (pełny dojazd quadem, „Park & Hike” z `dismount_node` lub marsz pieszy)."""
        raise NotImplementedError


class QuadRoutePlanner(AbstractQuadRoutePlanner):
    """Domyślny planer tras „Park & Hike” współdzielony przez wszystkie serwisy `AbstractRoutingService`."""

    def __init__(self, config: Optional[QuadRouteConfig] = None) -> None:
        self.config = config or QuadRouteConfig()

    def _find_best_dismount_node(
        self,
        origin: NodeId,
        destination: NodeId,
        routing_service: AbstractRoutingService,
        quad_speed_factor: float,
        foot_speed_factor: float,
        weather: Optional[WeatherConditions] = None,
    ) -> Optional[NodeId]:
        """Prywatny krok pomocniczy wyznaczający optymalny węzeł przesiadkowy `dismount_node` w otoczeniu celu."""
        raise NotImplementedError("Szablon metody QuadRoutePlanner._find_best_dismount_node do implementacji w Fazie 2.")

    def plan_route(
        self,
        origin: NodeId,
        destination: NodeId,
        routing_service: AbstractRoutingService,
        quad_speed_factor: float,
        foot_speed_factor: float,
        weather: Optional[WeatherConditions] = None,
    ) -> QuadRoutePlan:
        """Porównuje czas trasy dwuetapowej z trasą pieszą i zwraca `QuadRoutePlan`."""
        raise NotImplementedError("Szablon metody QuadRoutePlanner.plan_route do implementacji w Fazie 2.")
