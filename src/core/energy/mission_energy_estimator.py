"""
Serwis estymacji kosztu energetycznego odcinków, ścieżek i pełnych misji (`MissionEnergyEstimator`).
"""

from __future__ import annotations

from typing import Optional, Sequence

from src.core.energy.energy_interface import (
    AbstractMissionEnergyEstimator,
    AbstractRescuerMetabolicModel,
    NodeId,
    RescuerActivityMode,
)
from src.core.energy.metabolic_model import PandolfRescuerMetabolicModel
from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import EdgeGeometry
from src.routing.weather_conditions import WeatherConditions


class MissionEnergyEstimator(AbstractMissionEnergyEstimator):
    """
    Łączy `AbstractRescuerMetabolicModel` z `AbstractRoutingService` (z automatycznym fallbackiem
    płaskiej geometrii dla abstrakcyjnych serwisów testowych `MockRoutingService` bez grafu `nx.DiGraph`).
    """

    def __init__(self, metabolic_model: Optional[AbstractRescuerMetabolicModel] = None) -> None:
        self.metabolic_model: AbstractRescuerMetabolicModel = metabolic_model or PandolfRescuerMetabolicModel()

    def _resolve_edge_geometry(
        self,
        u: NodeId,
        v: NodeId,
        duration_min: float,
        routing_service: AbstractRoutingService,
        fraction: float = 1.0,
    ) -> EdgeGeometry:
        """Pobiera geometrię krawędzi z grafu lub wylicza zastępczą płaską geometrię dla `MockRoutingService`."""
        raise NotImplementedError("Szablon metody _resolve_edge_geometry do implementacji w Fazie 1.")

    def calculate_edge_traversal_kj(
        self,
        u: NodeId,
        v: NodeId,
        duration_min: float,
        routing_service: AbstractRoutingService,
        total_load_kg: float,
        is_quad_mounted: bool = False,
        weather: Optional[WeatherConditions] = None,
        fraction: float = 1.0,
    ) -> float:
        """Wylicza koszt energetyczny [kJ] pokonania krawędzi `u -> v` (lub jej ułamka `fraction` przy Interrupt)."""
        raise NotImplementedError("Szablon metody calculate_edge_traversal_kj do implementacji w Fazie 1.")

    def estimate_path_kj(
        self,
        path: Sequence[NodeId],
        routing_service: AbstractRoutingService,
        speed_factor: float,
        total_load_kg: float,
        is_quad_mounted: bool = False,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Szacuje łączny wydatek energii [kJ] na całej ścieżce węzłów."""
        raise NotImplementedError("Szablon metody estimate_path_kj do implementacji w Fazie 1.")

    def estimate_return_to_base_kj(
        self,
        current_node: NodeId,
        home_base_node: NodeId,
        routing_service: AbstractRoutingService,
        foot_speed_factor: float,
        total_load_kg: float,
        parked_quad_node: Optional[NodeId] = None,
        is_currently_mounted: bool = False,
        quad_speed_factor: float = 2.6,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Szacuje koszt energetyczny [kJ] powrotu z bieżącego węzła (i przez ew. `parked_quad_node`) do bazy."""
        raise NotImplementedError("Szablon metody estimate_return_to_base_kj do implementacji w Fazie 1.")

    def estimate_full_mission_kj(
        self,
        start_node: NodeId,
        target_node: NodeId,
        home_base_node: NodeId,
        routing_service: AbstractRoutingService,
        rescue_duration_min: float,
        foot_speed_factor: float,
        outbound_load_kg: float,
        on_scene_mode: RescuerActivityMode = RescuerActivityMode.ON_SCENE_TRAUMA_CARE,
        handoff_base_node: Optional[NodeId] = None,
        evacuation_load_kg: Optional[float] = None,
        evacuation_speed_factor: Optional[float] = None,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Szacuje całkowity koszt energetyczny [kJ] nowej misji wraz z ewakuacją i powrotem do bazy macierzystej."""
        raise NotImplementedError("Szablon metody estimate_full_mission_kj do implementacji w Fazie 1.")
