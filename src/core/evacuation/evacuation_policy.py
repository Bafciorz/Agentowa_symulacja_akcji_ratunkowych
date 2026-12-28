"""
Domyślna implementacja polityki ewakuacji poszkodowanego (`EvacuationPolicy`).

Źródła literaturowe:
- Campbell, Dennison, Butler & Page (2019), Applied Geography, 106, 93-107 — 10. centyl prędkości Lorentza
  dla zespołu transportującego nosze (`0.63 m/s` vs `1.33 m/s` = `0.47x`, spadek do `0.35x` dla `|slope| > 0.27`).
- Sullivan et al. (2020), Int. J. Wildland Fire — kinematyka i obciążenie zespołu ewakuacyjnego w terenie górskim.
- Callender, Ellerton & MacDonald (2012), Emerg. Med. J., 29(9), 753-757 — masy sprzętu z `EquipmentLoadSpec`.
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
from src.core.incident import Priority
from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import extract_edge_geometry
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
        """
        Rozstrzyga tryb powrotu po zakończeniu `ON_SCENE`:
        - `MAJOR_TRAUMA` (`HIGH`) / `CRITICAL_CARDIAC` (`CRITICAL`) -> `STRETCHER`,
        - `SEARCH`: `STRETCHER`, jeśli odnaleziony jest unieruchomiony / wyczerpany (`energy <= 0`)
          lub ma kontuzję `MODERATE`/`SEVERE`; `ASSISTED_WALK`, gdy jest mobilny; `NONE`, gdy brak obiektu `lost_person`,
        - `MINOR_INJURY` (`LOW` / lekkie `MEDIUM`) -> `NONE` (zaopatrzenie na miejscu, powrót `RETURNING`).
        """
        inc_type = str(incident.incident_type).upper()

        if inc_type in ("MAJOR_TRAUMA", "CRITICAL_CARDIAC") or incident.priority >= Priority.HIGH:
            return EvacuationMode.STRETCHER

        if inc_type == "SEARCH":
            lost_person = getattr(incident, "lost_person", None)
            if lost_person is None:
                return EvacuationMode.NONE

            is_mobile = bool(getattr(lost_person, "is_mobile", True))
            energy = float(getattr(lost_person, "energy", 1.0))
            raw_injury = getattr(lost_person, "injury", None)
            injury_name = str(getattr(raw_injury, "value", raw_injury or "")).upper()

            if (not is_mobile) or energy <= 0.0 or injury_name in ("MODERATE", "SEVERE"):
                return EvacuationMode.STRETCHER
            return EvacuationMode.ASSISTED_WALK

        return EvacuationMode.NONE

    def _select_operating_ambulance_base(
        self,
        origin_node: NodeId,
        home_base_node: NodeId,
        operating_bases: Sequence["RescueBase"],
        routing_service: AbstractRoutingService,
        evacuation_speed_factor: float,
        weather: Optional[WeatherConditions] = None,
    ) -> tuple[NodeId, Optional[str]]:
        """
        Wybiera najbliższą czasowo pieszo (`is_quad=False`) **działającą (`is_active == True`)**
        stację `RescueBase` posiadającą dojazd karetki PRM (`has_ambulance_access == True`).
        W przypadku braku takich stacji zwraca bezpieczny fallback `(home_base_node, None)`.
        """
        graph = getattr(routing_service, "graph", None)
        best_node: Optional[NodeId] = None
        best_base_id: Optional[str] = None
        best_time = float("inf")

        for base in operating_bases:
            if not getattr(base, "is_active", False):
                continue
            if not getattr(base, "has_ambulance_access", False):
                continue
            target_node = getattr(base, "node_id", None)
            if target_node is None:
                continue
            if graph is not None and target_node not in graph:
                continue

            try:
                travel_time = float(
                    routing_service.get_total_time(
                        origin_node,
                        target_node,
                        speed_factor=evacuation_speed_factor,
                        weather=weather,
                        is_quad=False,
                    )
                )
            except Exception:
                continue

            if travel_time < best_time:
                best_time = travel_time
                best_node = target_node
                best_base_id = base.base_id

        if best_node is None:
            return home_base_node, None
        return best_node, best_base_id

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
        Buduje kompletny `EvacuationPlan`:
        - wyznacza tryb (`NONE` / `STRETCHER` / `ASSISTED_WALK`),
        - oblicza bazowy mnożnik prędkości (Campbell et al. 2019: `0.47x` dla noszy; tempo poszkodowanego dla `ASSISTED_WALK`),
        - oblicza dodatkowe obciążenie [kg/ratownika] z `EquipmentLoadSpec` (Callender et al. 2012),
        - wyznacza cel przekazania PRM spośród działających stacji z karetką.
        """
        mode = self._classify_mode(incident)
        if mode == EvacuationMode.NONE:
            return EvacuationPlan(mode=EvacuationMode.NONE)

        safe_team = max(1, int(team_size))
        safe_base_speed = max(0.1, float(base_team_speed_factor))

        if mode == EvacuationMode.STRETCHER:
            speed_multiplier = self._kinematics.stretcher_flat_speed_ratio
            extra_load_kg = self.equipment_policy.compute_extra_load_per_rescuer_kg(
                has_aed=False,
                has_empty_stretcher=False,
                is_evacuating_stretcher=True,
                team_size=safe_team,
            )
        else:
            lost_person = getattr(incident, "lost_person", None)
            lp_speed = float(getattr(lost_person, "speed_factor", 0.7)) if lost_person is not None else 0.7
            speed_multiplier = max(0.1, min(1.0, lp_speed / safe_base_speed))
            extra_load_kg = 0.0

        evac_speed_factor = max(0.1, safe_base_speed * speed_multiplier)
        dest_node, dest_base_id = self._select_operating_ambulance_base(
            origin_node=current_node,
            home_base_node=home_base_node,
            operating_bases=operating_bases,
            routing_service=routing_service,
            evacuation_speed_factor=evac_speed_factor,
            weather=weather,
        )

        return EvacuationPlan(
            mode=mode,
            destination_node=dest_node,
            destination_base_id=dest_base_id,
            speed_multiplier=speed_multiplier,
            extra_load_per_rescuer_kg=extra_load_kg,
        )

    def edge_evacuation_speed_factor(
        self,
        u: NodeId,
        v: NodeId,
        base_team_speed_factor: float,
        plan: EvacuationPlan,
        routing_service: AbstractRoutingService,
    ) -> float:
        """
        Wylicza efektywny `speed_factor` przejścia pojedynczej krawędzi `u -> v` w fazie `EVACUATING`.
        Na stromych odcinkach (`|slope_ratio| > 0.27` ~ 15°) dla transportu noszowego stosuje
        redukcję `stretcher_steep_speed_ratio = 0.35` (Campbell et al. 2019 / Sullivan et al. 2020).
        """
        safe_base = max(0.05, float(base_team_speed_factor))
        if not plan.requires_evacuation:
            return safe_base

        if plan.mode == EvacuationMode.STRETCHER:
            graph = getattr(routing_service, "graph", None)
            if graph is not None and graph.has_edge(u, v):
                geom = extract_edge_geometry(graph, u, v)
                if abs(geom.slope_ratio) > self._kinematics.steep_slope_threshold:
                    return max(
                        0.05,
                        safe_base * min(float(plan.speed_multiplier), self._kinematics.stretcher_steep_speed_ratio),
                    )

        return max(0.05, safe_base * float(plan.speed_multiplier))
