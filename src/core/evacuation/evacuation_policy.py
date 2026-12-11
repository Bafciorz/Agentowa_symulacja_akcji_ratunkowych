"""
Domyślna implementacja polityki ewakuacji poszkodowanego (`EvacuationPolicy`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

from src.core.equipment.equipment_interface import AbstractEquipmentRequirementPolicy
from src.core.equipment.equipment_policy import GOPREquipmentRequirementPolicy
from src.core.evacuation.evacuation_interface import (
    AbstractEvacuationPolicy,
    EvacuationKinematicsConfig,
    EvacuationMode,
    EvacuationPlan,
    NodeId,
)
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions

if TYPE_CHECKING:
    from src.core.base import RescueBase
    from src.core.incident import Incident


class EvacuationPolicy(AbstractEvacuationPolicy):
    """
    Określa tryb transportu po zakończeniu `ON_SCENE` i kieruje zespół do najbliższej czasowo
    **działającej (`is_active == True`)** stacji `RescueBase` z dojazdem karetki (`has_ambulance_access == True`).
    """

    def __init__(
        self,
        kinematics: Optional[EvacuationKinematicsConfig] = None,
        equipment_policy: Optional[AbstractEquipmentRequirementPolicy] = None,
    ) -> None:
        self._kinematics = kinematics or EvacuationKinematicsConfig()
        self.equipment_policy: AbstractEquipmentRequirementPolicy = (
            equipment_policy or GOPREquipmentRequirementPolicy()
        )

    @property
    def kinematics(self) -> EvacuationKinematicsConfig:
        return self._kinematics

    def _classify_mode(self, incident: "Incident") -> EvacuationMode:
        """Prywatny krok pomocniczy rozstrzygający tryb powrotu (`NONE`, `STRETCHER`, `ASSISTED_WALK`)."""
        raise NotImplementedError("Szablon metody _classify_mode do implementacji w Fazie 4.")

    def _select_operating_ambulance_base(
        self,
        origin_node: NodeId,
        home_base_node: NodeId,
        operating_bases: Sequence["RescueBase"],
        routing_service: AbstractRoutingService,
        evacuation_speed_factor: float,
        weather: Optional[WeatherConditions] = None,
    ) -> tuple[NodeId, Optional[str]]:
        """Prywatny krok pomocniczy wybierający najbliższą działającą (`is_active == True`) bazę z karetką."""
        raise NotImplementedError("Szablon metody _select_operating_ambulance_base do implementacji w Fazie 4.")

    def build_evacuation_plan(
        self,
        incident: "Incident",
        current_node: NodeId,
        home_base_node: NodeId,
        team_size: int,
        base_team_speed_factor: float,
        operating_bases: Sequence["RescueBase"],
        routing_service: AbstractRoutingService,
        weather: Optional[WeatherConditions] = None,
    ) -> EvacuationPlan:
        """Buduje kompletny `EvacuationPlan` korzystając z `equipment_policy` do wyliczenia obciążenia."""
        raise NotImplementedError("Szablon metody build_evacuation_plan do implementacji w Fazie 4.")

    def edge_evacuation_speed_factor(
        self,
        u: NodeId,
        v: NodeId,
        base_team_speed_factor: float,
        plan: EvacuationPlan,
        routing_service: AbstractRoutingService,
    ) -> float:
        """Wylicza prędkość przejścia pojedynczej krawędzi `u -> v` w fazie `EVACUATING`."""
        raise NotImplementedError("Szablon metody edge_evacuation_speed_factor do implementacji w Fazie 4.")
