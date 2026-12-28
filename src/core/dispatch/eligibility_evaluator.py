"""
Implementacja ewaluatora kwalifikowalności patroli dla `Dispatcher` (`DispatchEligibilityEvaluator`).

Źródła literaturowe:
- Wu & Wang (2002), Ergonomics, 45(4), 280-289 — rezerwa energetyczna ratownika przed podjęciem kolejnej akcji.
- Jentjens & Jeukendrup (2003), Sports Medicine, 33(2), 117-144 — zasób glikogenu mięśniowego (8370 kJ).
- Campbell, Sullivan et al. (2021), Wilderness & Environmental Medicine — tempo ewakuacji noszowej 0.47x.
- Wytyczne ERC / GOPR — wczesna defibrylacja AED i rola patrolu pierwszego kontaktu (`FIRST_RESPONDER`)
  przy zysku czasu dotarcia >= 5.0 min względem zespołu ze sprzętem z bazy.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Sequence

from src.core.dispatch.eligibility_interface import (
    AbstractDispatchEligibilityEvaluator,
    CandidateDispatchDecision,
    DispatchEligibilityConfig,
    EligibilityVerdict,
    MissionRole,
)
from src.core.energy.energy_interface import AbstractMissionEnergyEstimator, RescuerActivityMode
from src.core.energy.mission_energy_estimator import MissionEnergyEstimator
from src.core.equipment.equipment_interface import AbstractEquipmentRequirementPolicy, EquipmentItem
from src.core.equipment.equipment_policy import GOPREquipmentRequirementPolicy
from src.core.evacuation.evacuation_interface import EvacuationKinematicsConfig
from src.core.incident import Priority
from src.core.mobility.quad_interface import QuadGaragePolicyConfig
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions

if TYPE_CHECKING:
    from src.core.incident import Incident
    from src.core.rescuer import Rescuer


class DispatchEligibilityEvaluator(AbstractDispatchEligibilityEvaluator):
    """
    Komponuje `AbstractEquipmentRequirementPolicy` oraz `AbstractMissionEnergyEstimator` (bez własnego
    duplikowania liczenia ETA — przyjmuje autorytatywne `unit_eta_min` z `Rescuer` / `PatrolGroup`).
    """

    def __init__(
        self,
        config: Optional[DispatchEligibilityConfig] = None,
        equipment_policy: Optional[AbstractEquipmentRequirementPolicy] = None,
        energy_estimator: Optional[AbstractMissionEnergyEstimator] = None,
        evacuation_kinematics: Optional[EvacuationKinematicsConfig] = None,
    ) -> None:
        self.config = config or DispatchEligibilityConfig()
        self.equipment_policy: AbstractEquipmentRequirementPolicy = (
            equipment_policy or GOPREquipmentRequirementPolicy()
        )
        self.energy_estimator: AbstractMissionEnergyEstimator = (
            energy_estimator or MissionEnergyEstimator()
        )
        self._evacuation_kinematics: EvacuationKinematicsConfig = (
            evacuation_kinematics or EvacuationKinematicsConfig()
        )

    def fleet_manages_equipment(self, fleet: Sequence["Rescuer"]) -> bool:
        """
        Sprawdza, czy w puli ratowników funkcjonują magazyny sprzętowe `RescueBase`.
        Dla trybu abstrakcyjnego (`all(r.base is None)`) zwraca `False`, co zachowuje kompatybilność
        z testami jednostkowymi bez magazynów bazy i zapobiega zakleszczeniu na `equipment_ready_event`.
        """
        return any(getattr(r, "base", None) is not None for r in fleet)

    def _evaluate_unit_energy_budgets(
        self,
        unit: Sequence["Rescuer"],
        incident: "Incident",
        routing_service: AbstractRoutingService,
        now_min: float,
        weather: Optional[WeatherConditions] = None,
    ) -> tuple[bool, bool, float]:
        """
        Weryfikuje budżet energetyczny wszystkich członków zespołu przy pomocy `energy_estimator`
        (Pandolf 1977 / Santee 2001 / Baubin 1996 / Campbell-Sullivan 2021 / Wu & Wang 2002).

        Zwraca krotkę `(all_full_mission_ok, all_base_departure_ok, max_est_kj)`.
        """
        from src.core.rescuer import RescuerState

        if not unit:
            return False, False, 0.0

        req_eq = self.equipment_policy.required_equipment(incident)
        load_spec = self.equipment_policy.load_spec
        team_size = max(1, len(unit))
        inc_type = str(incident.incident_type).upper()
        is_cardiac = inc_type == "CRITICAL_CARDIAC" or incident.priority >= Priority.CRITICAL
        is_major = inc_type == "MAJOR_TRAUMA" or incident.priority == Priority.HIGH
        requires_stretcher_evac = is_cardiac or is_major

        on_scene_mode = (
            (
                RescuerActivityMode.ON_SCENE_CPR_SOLO
                if team_size == 1
                else RescuerActivityMode.ON_SCENE_CPR_TEAM
            )
            if is_cardiac
            else RescuerActivityMode.ON_SCENE_TRAUMA_CARE
        )

        all_ok = True
        all_base_ok = True
        max_est_kj = 0.0
        profile_kj_cache: dict[tuple[object, ...], float] = {}
        outbound_scene_cache: dict[tuple[object, ...], tuple[float, float]] = {}

        for rescuer in unit:
            tracker = getattr(rescuer, "energy_tracker", None)
            if tracker is None:
                continue

            at_home_base = (
                rescuer.state in (RescuerState.IDLE, RescuerState.RETURNING)
                and rescuer.current_incident is None
                and rescuer.current_node == rescuer.base_node
                and rescuer._mid_edge is None
                and rescuer.base is not None
            )
            will_carry_aed = bool(
                rescuer.has_aed
                or (at_home_base and EquipmentItem.AED in req_eq and rescuer.base.available_aed > 0)
            )
            will_carry_stretcher = bool(
                rescuer.has_stretcher
                or (
                    at_home_base
                    and EquipmentItem.STRETCHER in req_eq
                    and rescuer.base.available_stretchers > 0
                )
            )

            outbound_load_kg = load_spec.base_pack_kg + self.equipment_policy.compute_extra_load_per_rescuer_kg(
                has_aed=will_carry_aed,
                has_empty_stretcher=will_carry_stretcher,
                is_evacuating_stretcher=False,
                team_size=team_size,
            )

            fatigue_mod = tracker.speed_fatigue_modifier(now_min)
            base_foot_speed = float(getattr(rescuer, "foot_speed_factor", rescuer.speed_factor))
            eff_foot_speed = max(0.1, base_foot_speed * fatigue_mod)

            if requires_stretcher_evac:
                handoff_base_node = rescuer.base_node
                evac_team = max(team_size, int(incident.required_rescuers))
                evacuation_load_kg = (
                    load_spec.base_pack_kg
                    + self.equipment_policy.compute_extra_load_per_rescuer_kg(
                        has_aed=will_carry_aed,
                        has_empty_stretcher=False,
                        is_evacuating_stretcher=True,
                        team_size=evac_team,
                    )
                )
                evacuation_speed_factor = max(
                    0.1, eff_foot_speed * self._evacuation_kinematics.stretcher_flat_speed_ratio
                )
            else:
                handoff_base_node = None
                evacuation_load_kg = None
                evacuation_speed_factor = None

            qc = getattr(rescuer, "active_quad_controller", None)
            quads_disabled = bool(getattr(rescuer, "disable_quads", False))
            same_base_unit = len({id(getattr(r, "base", None)) for r in unit}) == 1
            needed_quads = (
                qc.required_quads_for_group(team_size)
                if qc is not None
                else int(math.ceil(team_size / max(1, QuadGaragePolicyConfig().quad_capacity)))
            )
            can_checkout_base_quad = (
                at_home_base
                and same_base_unit
                and not quads_disabled
                and rescuer.base.available_quads >= needed_quads
            )
            is_mounted = bool(
                not quads_disabled
                and (getattr(rescuer, "is_using_quad", False) or can_checkout_base_quad)
            )
            parked_node = qc.parked_at_node if qc is not None else None

            quad_speed = float(getattr(rescuer, "quad_speed_factor", 2.6))
            profile_key = (
                rescuer.current_node,
                rescuer.base_node,
                round(eff_foot_speed, 6),
                round(outbound_load_kg, 4),
                handoff_base_node,
                round(evacuation_load_kg, 4) if evacuation_load_kg is not None else None,
                round(evacuation_speed_factor, 6) if evacuation_speed_factor is not None else None,
                is_mounted,
                round(quad_speed, 4),
                parked_node,
            )
            cached_est = profile_kj_cache.get(profile_key)
            if cached_est is not None:
                est_kj = cached_est
            else:
                est_kj = self.energy_estimator.estimate_full_mission_kj(
                    start_node=rescuer.current_node,
                    target_node=incident.target_node,
                    home_base_node=rescuer.base_node,
                    routing_service=routing_service,
                    rescue_duration_min=float(incident.rescue_duration),
                    foot_speed_factor=eff_foot_speed,
                    outbound_load_kg=outbound_load_kg,
                    on_scene_mode=on_scene_mode,
                    handoff_base_node=handoff_base_node,
                    evacuation_load_kg=evacuation_load_kg,
                    evacuation_speed_factor=evacuation_speed_factor,
                    weather=weather,
                    is_quad_mounted=is_mounted,
                    quad_speed_factor=quad_speed,
                    parked_quad_node=parked_node,
                )
                profile_kj_cache[profile_key] = est_kj
            max_est_kj = max(max_est_kj, est_kj)

            member_can_afford = tracker.can_afford_kj(now_min, est_kj)
            if not member_can_afford:
                all_ok = False

            # Dwupoziomowa bramka dla patrolu startującego z macierzystej bazy (unikamy 0-krokowego
            # ping-ponga SEARCH przy 30.01% oraz wiecznej blokady odległych węzłów DEM przy 100%).
            e_ratio = tracker.energy_ratio(now_min)
            if e_ratio < 0.85:
                avail_kj = tracker.current_energy_kj(now_min)
                e_max = tracker.physiology.max_glycogen_kj
                reserve_kj = max(0.0, tracker.physiology.min_mission_reserve_ratio) * e_max
                if hasattr(self.energy_estimator, "estimate_outbound_and_scene_kj"):
                    out_key = (
                        rescuer.current_node,
                        round(eff_foot_speed, 6),
                        round(outbound_load_kg, 4),
                        is_mounted,
                        round(quad_speed, 4),
                    )
                    out_scene = outbound_scene_cache.get(out_key)
                    if out_scene is None:
                        out_scene = self.energy_estimator.estimate_outbound_and_scene_kj(
                            start_node=rescuer.current_node,
                            target_node=incident.target_node,
                            routing_service=routing_service,
                            rescue_duration_min=float(incident.rescue_duration),
                            foot_speed_factor=eff_foot_speed,
                            outbound_load_kg=outbound_load_kg,
                            on_scene_mode=on_scene_mode,
                            weather=weather,
                            is_quad_mounted=is_mounted,
                            quad_speed_factor=quad_speed,
                        )
                        outbound_scene_cache[out_key] = out_scene
                    e_outbound_kj, e_scene_kj = out_scene
                    if is_cardiac:
                        # NZK ma pierwszeństwo przed 15% rezerwą powrotną — wystarczy energia na dojście.
                        member_base_ok = avail_kj > (e_outbound_kj + 1e-9)
                    elif inc_type == "SEARCH":
                        # Po dotarciu na LKP musi zostać >= 25% (> 20% progu fresh_first_step).
                        member_base_ok = (avail_kj - e_outbound_kj) >= (0.25 * e_max - 1e-9)
                    else:
                        member_base_ok = member_can_afford or (
                            (avail_kj - (e_outbound_kj + e_scene_kj)) >= (reserve_kj - 1e-9)
                        )
                else:
                    member_base_ok = member_can_afford
                if not member_base_ok:
                    all_base_ok = False

        return all_ok, all_base_ok, max_est_kj

    def _verify_unit_energy_budget(
        self,
        unit: Sequence["Rescuer"],
        incident: "Incident",
        routing_service: AbstractRoutingService,
        now_min: float,
        weather: Optional[WeatherConditions] = None,
    ) -> tuple[bool, float]:
        """Zachowuje dotychczasowy kontrakt `(wszyscy_spełniają_rezerwę_pełnej_misji, max_est_kj)`."""
        all_ok, _, max_est_kj = self._evaluate_unit_energy_budgets(
            unit=unit,
            incident=incident,
            routing_service=routing_service,
            now_min=now_min,
            weather=weather,
        )
        return all_ok, max_est_kj

    def evaluate_candidate_unit(
        self,
        unit: Sequence["Rescuer"],
        unit_eta_min: float,
        incident: "Incident",
        fleet: Sequence["Rescuer"],
        routing_service: AbstractRoutingService,
        now_min: float,
        best_equipped_base_eta_min: Optional[float] = None,
        weather: Optional[WeatherConditions] = None,
    ) -> EligibilityVerdict:
        """
        Ocenia kandydujący patrol pod kątem budżetu energetycznego i dostępności sprzętu (AED/nosze),
        zwracając `EligibilityVerdict`:
        1. Patrol ze szlaku nieposiadający bezpiecznej rezerwy energii (Wu & Wang 2002) zostaje odrzucony
           (`REJECT_INSUFFICIENT_ENERGY`), aby mógł bezpiecznie wrócić do bazy na regenerację.
        2. Jeśli flota nie posiada baz (`all(r.base is None)`) lub sprawdzanie sprzętu jest wyłączone ->
           `DISPATCH_FULL`.
        3. Patrol spełniający zapotrzebowanie na brakujący jeszcze sprzęt -> `DISPATCH_FULL`.
        4. Patrol bez wymaganego sprzętu, ale szybszy o >= `first_responder_min_eta_gain_min` (dom. 5.0 min)
           względem najszybszego zespołu ze sprzętem z bazy -> `DISPATCH_AS_FIRST_RESPONDER`.
        5. W przeciwnym razie -> `SKIP_KEEP_RETURNING_NO_EQUIPMENT`.
        """
        from src.core.rescuer import RescuerState

        eta = float(unit_eta_min)
        if not unit:
            return EligibilityVerdict(
                decision=CandidateDispatchDecision.SKIP_KEEP_RETURNING_NO_EQUIPMENT,
                assigned_role=None,
                estimated_eta_min=float("inf"),
                estimated_energy_kj=0.0,
            )

        is_on_trail = any(
            r.current_node != r.base_node
            or r._mid_edge is not None
            or r.state not in (RescuerState.IDLE, RescuerState.RETURNING)
            for r in unit
        )

        can_afford, base_departure_ok, est_kj = self._evaluate_unit_energy_budgets(
            unit=unit,
            incident=incident,
            routing_service=routing_service,
            now_min=now_min,
            weather=weather,
        )

        is_recovering_exhausted = any(
            getattr(r, "energy_tracker", None) is not None
            and r.energy_tracker.energy_ratio(now_min) < r.energy_tracker.physiology.fatigue_threshold_ratio
            for r in unit
        )
        if self.config.enforce_energy_threshold:
            if (is_on_trail or is_recovering_exhausted) and not can_afford:
                return EligibilityVerdict(
                    decision=CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY,
                    assigned_role=None,
                    estimated_eta_min=eta,
                    estimated_energy_kj=est_kj,
                )
            if not is_on_trail and not is_recovering_exhausted and not base_departure_ok:
                return EligibilityVerdict(
                    decision=CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY,
                    assigned_role=None,
                    estimated_eta_min=eta,
                    estimated_energy_kj=est_kj,
                )

        if not self.config.enforce_equipment_check or not self.fleet_manages_equipment(fleet):
            return EligibilityVerdict(
                decision=CandidateDispatchDecision.DISPATCH_FULL,
                assigned_role=MissionRole.FULL_ASSIGNMENT,
                estimated_eta_min=eta,
                estimated_energy_kj=est_kj,
            )

        assigned_rescuers = [r for r in fleet if r.agent_id in incident.assigned_rescuers]
        still_needed = self.equipment_policy.missing_equipment_on_incident(incident, assigned_rescuers)
        accessible = self.equipment_policy.equipment_accessible_to_unit(unit)
        missing = still_needed - accessible

        if not missing:
            return EligibilityVerdict(
                decision=CandidateDispatchDecision.DISPATCH_FULL,
                assigned_role=MissionRole.FULL_ASSIGNMENT,
                estimated_eta_min=eta,
                estimated_energy_kj=est_kj,
            )

        if (
            best_equipped_base_eta_min is not None
            and (float(best_equipped_base_eta_min) - eta) >= self.config.first_responder_min_eta_gain_min
        ):
            return EligibilityVerdict(
                decision=CandidateDispatchDecision.DISPATCH_AS_FIRST_RESPONDER,
                assigned_role=MissionRole.FIRST_RESPONDER,
                estimated_eta_min=eta,
                estimated_energy_kj=est_kj,
                missing_equipment=frozenset(missing),
            )

        return EligibilityVerdict(
            decision=CandidateDispatchDecision.SKIP_KEEP_RETURNING_NO_EQUIPMENT,
            assigned_role=None,
            estimated_eta_min=eta,
            estimated_energy_kj=est_kj,
            missing_equipment=frozenset(missing),
        )
