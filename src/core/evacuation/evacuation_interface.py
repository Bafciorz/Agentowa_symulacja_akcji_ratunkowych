"""
Kontrakt polityki ewakuacji poszkodowanego (`RescuerState.EVACUATING`) vs powrotu (`RescuerState.RETURNING`).
Wykorzystuje `AbstractEquipmentRequirementPolicy` (brak duplikacji mas noszy i pacjenta) oraz wybiera wyłącznie
**działające (`is_active == True`) placówki posiadające dojazd karetki (`has_ambulance_access == True`)**.

Źródła literaturowe dla kinematyki transportu (zob. literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md):
- Campbell, Dennison, Butler & Page (2019), Applied Geography, 106, 93-107 & Sullivan et al. (2020), Int. J. Wildland Fire:
  10. centyl prędkości Lorentza (EvacuationTeam) = 0.63 m/s vs 1.33 m/s (50. centyl) -> mnożnik `0.47x` (`0.35x` dla |S| > 0.27),
  25. centyl (marsz z pustymi noszami) = 1.03 m/s -> mnożnik `0.77x`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import enum
from typing import TYPE_CHECKING, Optional, Sequence, Union

from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions

if TYPE_CHECKING:
    from src.core.base import RescueBase
    from src.core.incident import Incident

NodeId = Union[int, str]


class EvacuationMode(str, enum.Enum):
    """Tryb zakończenia akcji medycznej po fazie `ON_SCENE`."""

    NONE = "NONE"                    # Zaopatrzenie na miejscu -> powrót bez poszkodowanego (RETURNING)
    STRETCHER = "STRETCHER"          # Transport poszkodowanego w noszach alpejskich (EVACUATING, 10. centyl prędkości)
    ASSISTED_WALK = "ASSISTED_WALK"  # Sprowadzenie mobilnego odnalezionego pieszo w jego tempie (EVACUATING)


@dataclass(frozen=True)
class EvacuationKinematicsConfig:
    """
    Wyłącznie parametry kinematyczne transportu ewakuacyjnego (masy sprzętu trzyma `EquipmentLoadSpec`).

    Źródła: Campbell et al. (2019), Applied Geography; Sullivan et al. (2020), Int. J. Wildland Fire.
    """

    stretcher_flat_speed_ratio: float = 0.47
    stretcher_steep_speed_ratio: float = 0.35
    steep_slope_threshold: float = 0.27
    empty_stretcher_speed_ratio: float = 0.77


@dataclass(frozen=True)
class EvacuationPlan:
    """
    Kompletny plan fazy ewakuacji poszkodowanego po zakończeniu działań `ON_SCENE`.

    :param mode: Wybrany tryb ewakuacji (`NONE`, `STRETCHER`, `ASSISTED_WALK`).
    :param destination_node: Węzeł docelowy przekazania pacjenta (najbliższa działająca baza z karetką lub `home_base_node`).
    :param destination_base_id: Identyfikator wybranej działającej placówki `RescueBase` (lub `None`).
    :param speed_multiplier: Bazowy mnożnik prędkości zespołu ewakuacyjnego.
    :param extra_load_per_rescuer_kg: Dodatkowe obciążenie [kg] na ratownika wyliczone z `EquipmentLoadSpec`.
    """

    mode: EvacuationMode
    destination_node: Optional[NodeId] = None
    destination_base_id: Optional[str] = None
    speed_multiplier: float = 1.0
    extra_load_per_rescuer_kg: float = 0.0

    @property
    def requires_evacuation(self) -> bool:
        """Czy zespół przechodzi przez nieprzerywalny stan `RescuerState.EVACUATING`."""
        return self.mode != EvacuationMode.NONE


class AbstractEvacuationPolicy(ABC):
    """Abstrakcyjny kontrakt polityki ewakuacji i wyboru działającej placówki przekazania PRM."""

    @property
    @abstractmethod
    def kinematics(self) -> EvacuationKinematicsConfig:
        """Zwraca parametry kinematyczne transportu noszowego."""
        raise NotImplementedError

    @abstractmethod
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
        """
        Buduje kompletny `EvacuationPlan` (tryb `NONE`/`STRETCHER`/`ASSISTED_WALK`, węzeł docelowy
        najbliższej działającej placówki z `has_ambulance_access == True`, mnożnik prędkości i obciążenie [kg]).
        """
        raise NotImplementedError

    @abstractmethod
    def edge_evacuation_speed_factor(
        self,
        u: NodeId,
        v: NodeId,
        base_team_speed_factor: float,
        plan: EvacuationPlan,
        routing_service: AbstractRoutingService,
    ) -> float:
        """Wylicza efektywny `speed_factor` na krawędzi `u -> v` podczas `EVACUATING` (uwzględniając stromy stok > 15°)."""
        raise NotImplementedError
