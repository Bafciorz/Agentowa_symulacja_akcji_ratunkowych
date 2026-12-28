from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import simpy

from src.core.dispatch.eligibility_evaluator import DispatchEligibilityEvaluator
from src.core.dispatch.eligibility_interface import (
    AbstractDispatchEligibilityEvaluator,
    CandidateDispatchDecision,
    EligibilityVerdict,
    MissionRole,
)
from src.core.incident import Incident, Priority
from src.core.mobility.quad_controller import QuadMobilityController
from src.core.mobility.quad_interface import QuadGaragePolicyConfig
from src.core.patrol import PatrolGroup, PatrolPolicy
from src.core.rescuer import DEFAULT_VOLUNTEER_MOBILIZATION_MIN, Rescuer, RescuerState
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions

if TYPE_CHECKING:
    from src.core.base import RescueBase
    from src.visualization.recorder import AbstractSimulationRecorder


class Dispatcher:
    def __init__(
        self,
        env: simpy.Environment,
        rescuers: List[Rescuer],
        routing_service: AbstractRoutingService,
        patrol_policy: Optional[PatrolPolicy] = None,
        min_group_size: Optional[int] = None,
        verbose: bool = True,
        eligibility_evaluator: Optional["AbstractDispatchEligibilityEvaluator"] = None,
        recorder: Optional["AbstractSimulationRecorder"] = None,
    ):
        self.env = env
        self.rescuers = rescuers
        self.routing_service = routing_service
        self.verbose: bool = bool(verbose)
        self.recorder: Optional["AbstractSimulationRecorder"] = recorder
        self.eligibility_evaluator: AbstractDispatchEligibilityEvaluator = (
            eligibility_evaluator or DispatchEligibilityEvaluator()
        )
        self._weather_override: Optional[WeatherConditions] = None

        if patrol_policy is not None:
            self.patrol_policy = patrol_policy
        elif min_group_size is not None:
            self.patrol_policy = PatrolPolicy.gopr_pairs(
                min_patrol_size=int(min_group_size),
                disable_quads=False,
            )
        else:
            self.patrol_policy = PatrolPolicy.solo_legacy()

        self.pending_incidents: List[Incident] = []
        self._group_counter: int = 0

        for r in self.rescuers:
            r.dispatcher = self
            if self.patrol_policy.disable_quads:
                r.disable_quads = True
            if not self.verbose:
                r.verbose = False
            if self.recorder is not None:
                if getattr(r, "recorder", None) is None:
                    r.recorder = self.recorder
                self.recorder.register_rescuer(r)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    @property
    def weather(self) -> Optional[WeatherConditions]:
        """Dynamicznie odczytuje bieżącą pogodę z `routing_service` (lub jawnego nadpisania)."""
        if self._weather_override is not None:
            return self._weather_override
        return getattr(self.routing_service, "weather", None)

    @weather.setter
    def weather(self, value: Optional[WeatherConditions]) -> None:
        self._weather_override = value

    def _next_group_id(self) -> str:
        self._group_counter += 1
        return f"PATROL_{self._group_counter:03d}"

    def _location_key(self, rescuer: Rescuer) -> Tuple[Any, ...]:
        """
        Klucz bieżącego położenia rozdzielający stacje bazowe (`RescueBase`) od patroli terenowych:
        - ratownicy w bazie macierzystej (bez `_mid_edge` i bez zaparkowanego quada w terenie)
          grupują się per `(base_node, id(base))`, więc dwie bazy w tym samym węźle (np. Stare Wierchy i CSR Rabka)
          oraz przechodzące patrole nie mieszają się w jednym klastrze,
        - ratownicy w terenie grupują się per `(current_node, _mid_edge, group_id)`.
        """
        qc = getattr(rescuer, "active_quad_controller", None)
        has_parked_quad = qc is not None and qc.parked_at_node is not None
        if (
            rescuer.current_node == rescuer.base_node
            and rescuer._mid_edge is None
            and not has_parked_quad
        ):
            return ("BASE", rescuer.current_node, id(rescuer.base))
        grp_id = rescuer.patrol_group.group_id if rescuer.patrol_group is not None else None
        return ("FIELD", rescuer.current_node, rescuer._mid_edge, grp_id)

    def _estimate_rescuer_eta(
        self,
        rescuer: Rescuer,
        target_node: Any,
        speed_override: Optional[float] = None,
        extra_mob_delay: float = 0.0,
    ) -> float:
        if hasattr(rescuer, "estimate_eta"):
            return rescuer.estimate_eta(
                target_node,
                speed_override=speed_override,
                extra_mob_delay=extra_mob_delay,
            )
        return self.routing_service.get_travel_time(rescuer.current_node, target_node, rescuer.speed_factor)

    def _compute_group_mobilization(self, members: List[Rescuer]) -> float:
        """Wylicza czas wspólnej zbiórki patrolu w bazie (`DEFAULT_VOLUNTEER_MOBILIZATION_MIN` dla ochotnika)."""
        delays = []
        for r in members:
            if r.state == RescuerState.MOBILIZING:
                delays.append(r._remaining_mobilization)
            elif r.is_volunteer and r.state == RescuerState.IDLE and r.current_node == r.base_node and r._mid_edge is None:
                delays.append(DEFAULT_VOLUNTEER_MOBILIZATION_MIN)
            else:
                delays.append(0.0)
        return max(delays, default=0.0)

    def _form_and_dispatch_group(
        self,
        members: List[Rescuer],
        incident: Incident,
        role: Optional[MissionRole] = MissionRole.FULL_ASSIGNMENT,
    ) -> PatrolGroup:
        """Tworzy zwarty obiekt PatrolGroup (ze współdzielonym `QuadMobilityController`) i jednocześnie wysyła cały zespół."""
        inherited_qc = None
        old_groups = {id(r.patrol_group): r.patrol_group for r in members if r.patrol_group is not None}
        if len(old_groups) == 1:
            sole_old_group = next(iter(old_groups.values()))
            if (
                sole_old_group.quad_controller is not None
                and set(sole_old_group.members).issubset(set(members))
                and (
                    sole_old_group.quad_controller.checked_out_quads > 0
                    or sole_old_group.quad_controller.parked_at_node is not None
                )
            ):
                inherited_qc = sole_old_group.quad_controller
                sole_old_group.quad_controller = None

        for r in members:
            if r.patrol_group is not None:
                r.patrol_group.remove_member(r)

        if inherited_qc is None:
            if (
                len(members) == 1
                and members[0]._solo_quad_controller is not None
                and (
                    members[0]._solo_quad_controller.checked_out_quads > 0
                    or members[0]._solo_quad_controller.parked_at_node is not None
                )
            ):
                inherited_qc = members[0]._solo_quad_controller
            else:
                quad_cap = max(1, QuadGaragePolicyConfig().quad_capacity)
                perm_quads = sum(1 for r in members if r.has_permanent_quad)
                inherited_qc = QuadMobilityController(
                    has_permanent_quad=bool(members) and (perm_quads * quad_cap >= len(members))
                )

        group = PatrolGroup(
            group_id=self._next_group_id(),
            members=list(members),
            incident_id=incident.incident_id,
            origin_base_node=members[0].current_node if members else None,
            sync_speed=self.patrol_policy.sync_group_speed,
            quad_controller=inherited_qc,
        )
        group.attach_to_members()

        if role is not None:
            for r in members:
                incident.rescuer_roles[r.agent_id] = role

        all_at_same_base = (
            len(members) > 1
            and len({r.base_node for r in members}) == 1
            and all(
                r.state == RescuerState.IDLE and r.current_node == r.base_node and r._mid_edge is None
                for r in members
            )
        )
        mob_delay = (
            self._compute_group_mobilization(members)
            if (self.patrol_policy.sync_group_departure and all_at_same_base)
            else None
        )

        if len(members) > 1:
            self._log(
                f"[{self.env.now:.1f} min] [DYSPOZYTOR] Formuje patrol {group.group_id} "
                f"({len(members)} os.: {', '.join(group.member_ids)}, tempo={group.group_speed_factor:.2f}x) "
                f"-> {incident.incident_id}."
            )

        for rescuer in members:
            self._dispatch_rescuer(rescuer, incident, mobilization_delay=mob_delay)

        if self.recorder is not None:
            role_str = str(getattr(role, "value", role)) if role is not None else None
            self.recorder.record_patrol_dispatched(
                float(self.env.now),
                members,
                incident,
                group_id=group.group_id,
                role_name=role_str,
            )

        return group

    def _is_unit_at_home_base(self, unit: Sequence[Rescuer]) -> bool:
        """
        Sprawdza, czy wszyscy członkowie kandydującego zespołu stoją fizycznie w swojej macierzystej bazie
        (bez incydentu, bez `_mid_edge` oraz bez zaparkowanego quada pozostałego jeszcze w terenie).
        """
        return bool(unit) and all(
            r.state in (RescuerState.IDLE, RescuerState.RETURNING)
            and r.current_incident is None
            and r.current_node == r.base_node
            and r._mid_edge is None
            and (
                getattr(r, "active_quad_controller", None) is None
                or r.active_quad_controller.parked_at_node is None
            )
            for r in unit
        )

    def _must_stay_atomic(self, unit: Sequence[Rescuer]) -> bool:
        """
        Sprawdza, czy patrol znajdujący się poza bazą macierzystą musi zostać przekierowany atomowo
        jako całość (aktywny/zaparkowany quad, trwająca faza `SEARCHING` albo niesiony sprzęt specjalistyczny).
        """
        if not unit or self._is_unit_at_home_base(unit):
            return False
        for r in unit:
            if r.state == RescuerState.SEARCHING or r.has_stretcher or r.has_aed:
                return True
            qc = getattr(r, "active_quad_controller", None)
            if qc is not None and (qc.checked_out_quads > 0 or qc.parked_at_node is not None):
                return True
        return False

    def _select_safe_take_count(self, cluster: Sequence[Rescuer], desired: int, min_unit: int) -> int:
        """
        Wyznacza bezpieczną liczbę ratowników do pobrania z klastra:
        - w bazie macierzystej pozwala zostawić dowolną liczbę dyżurnych (`IDLE`),
        - w terenie nie rozbija patrolu z quadem/sprzętem/`SEARCHING` oraz przy `allow_solo_departure=False`
          nie pozostawia samotnej reszty `0 < len(cluster) - take < min_unit` w górach.
        """
        n = len(cluster)
        take = min(n, max(1, int(desired)))
        if take >= n or self._is_unit_at_home_base(cluster):
            return take
        if self._must_stay_atomic(cluster):
            return n
        if not self.patrol_policy.allow_solo_departure and (n - take) < min_unit:
            return n
        return take

    def _estimate_cluster_eta(self, members: List[Rescuer], target_node: Any) -> float:
        """
        Autorytatywne wyznaczanie ETA [min] klastra/patrolu z uwzględnieniem wolnych quadów w garażu,
        wariantu Park & Hike, stanu `quad_controller` oraz zmęczenia `K_fatigue` poprzez `PatrolGroup.estimate_eta`.
        """
        if not members:
            return float("inf")
        if len(members) == 1:
            return self._estimate_rescuer_eta(members[0], target_node)

        existing_qc = None
        old_groups = {id(r.patrol_group): r.patrol_group for r in members if r.patrol_group is not None}
        if len(old_groups) == 1:
            sole_group = next(iter(old_groups.values()))
            if sole_group.quad_controller is not None:
                existing_qc = sole_group.quad_controller

        if existing_qc is None:
            quad_cap = max(1, QuadGaragePolicyConfig().quad_capacity)
            perm_quads = sum(1 for r in members if r.has_permanent_quad)
            existing_qc = QuadMobilityController(
                has_permanent_quad=(perm_quads * quad_cap >= len(members))
            )

        probe_group = PatrolGroup(
            group_id="_ETA_PROBE",
            members=list(members),
            sync_speed=self.patrol_policy.sync_group_speed,
            quad_controller=existing_qc,
        )
        return probe_group.estimate_eta(
            target_node,
            sync_departure=self.patrol_policy.sync_group_departure,
        )

    def _find_best_equipped_base_unit(
        self,
        candidate_units: Sequence[List[Rescuer]],
        incident: Incident,
        min_size: int = 1,
        precomputed_etas: Optional[Sequence[float]] = None,
    ) -> Tuple[Optional[float], Optional[List[Rescuer]]]:
        """
        Wyznacza najszybszy zespół stojący w macierzystej bazie (`IDLE`), który posiada rozmiar `>= min_size`
        i pokrywa całość brakującego jeszcze sprzętu dla incydentu (punkt odniesienia dla reguły `FIRST_RESPONDER`).
        """
        equipment_policy = getattr(self.eligibility_evaluator, "equipment_policy", None)
        assigned_objs = [r for r in self.rescuers if r.agent_id in incident.assigned_rescuers]
        still_needed = (
            equipment_policy.missing_equipment_on_incident(incident, assigned_objs)
            if (equipment_policy is not None and self.eligibility_evaluator.fleet_manages_equipment(self.rescuers))
            else set()
        )

        best_eta: Optional[float] = None
        best_unit: Optional[List[Rescuer]] = None

        for idx, unit in enumerate(candidate_units):
            if len(unit) < min_size or not self._is_unit_at_home_base(unit):
                continue
            if still_needed and equipment_policy is not None:
                accessible = equipment_policy.equipment_accessible_to_unit(unit)
                if not still_needed.issubset(accessible):
                    continue

            eta = (
                float(precomputed_etas[idx])
                if (precomputed_etas is not None and idx < len(precomputed_etas))
                else self._estimate_cluster_eta(unit, incident.target_node)
            )
            if best_eta is None or eta < best_eta:
                best_eta = eta
                best_unit = list(unit)

        return best_eta, best_unit

    def _ensure_idle_recovery_watchers(self) -> None:
        """Budzi/uruchamia procesy regeneracji dla uśpionych ratowników w bazach, gdy czeka kolejka."""
        for r in self.rescuers:
            if hasattr(r, "ensure_idle_recovery_watcher"):
                r.ensure_idle_recovery_watcher()

    def _compute_regenerating_reserved_bases(
        self,
        available: Sequence[Rescuer],
        high_incidents: Sequence[Incident],
    ) -> Dict[Tuple[Any, ...], Priority]:
        """
        Rezerwuje bazy z regenerującymi się ratownikami (< 85% glikogenu) pod oczekujące
        zgłoszenia HIGH/CRITICAL, dla których te bazy dysponują wymaganym sprzętem (AED/nosze).
        Zapobiega inwersji priorytetów (podkradaniu regenerującej się bazy przez LOW/MEDIUM).
        """
        enforce_energy = bool(
            getattr(getattr(self.eligibility_evaluator, "config", None), "enforce_energy_threshold", False)
        )
        if not enforce_energy or not available or not high_incidents:
            return {}

        now_min = float(self.env.now)
        min_unit = 1 if self.patrol_policy.allow_solo_departure else self.patrol_policy.min_patrol_size
        enforce_eq = bool(
            getattr(getattr(self.eligibility_evaluator, "config", None), "enforce_equipment_check", False)
        ) and self.eligibility_evaluator.fleet_manages_equipment(self.rescuers)
        equipment_policy = getattr(self.eligibility_evaluator, "equipment_policy", None)

        clusters_map: Dict[Tuple[Any, ...], List[Rescuer]] = defaultdict(list)
        for r in available:
            clusters_map[self._location_key(r)].append(r)

        reserved: Dict[Tuple[Any, ...], Priority] = {}
        for inc in high_incidents:
            if inc.is_resolved or inc.priority < Priority.HIGH:
                continue
            if len(inc.assigned_rescuers) >= inc.required_rescuers:
                continue

            still_needed = set()
            if enforce_eq and equipment_policy is not None:
                assigned_objs = [r for r in self.rescuers if r.agent_id in inc.assigned_rescuers]
                still_needed = equipment_policy.missing_equipment_on_incident(inc, assigned_objs)

            for loc_key, cluster in clusters_map.items():
                if not loc_key or loc_key[0] != "BASE" or not self._is_unit_at_home_base(cluster):
                    continue
                cluster_elig = [r for r in cluster if r.agent_id not in inc.assigned_rescuers]
                if len(cluster_elig) < min_unit:
                    continue

                rested_85 = sum(
                    1
                    for r in cluster_elig
                    if getattr(r, "energy_tracker", None) is None
                    or r.energy_tracker.energy_ratio(now_min) >= 0.85
                )
                has_regen = any(
                    getattr(r, "energy_tracker", None) is not None
                    and r.energy_tracker.energy_ratio(now_min) < 0.85
                    for r in cluster_elig
                )
                if not has_regen or rested_85 >= min_unit:
                    continue

                if still_needed and equipment_policy is not None:
                    accessible = equipment_policy.equipment_accessible_to_unit(cluster_elig)
                    if not still_needed.issubset(accessible):
                        continue

                prev_prio = reserved.get(loc_key)
                if prev_prio is None or inc.priority > prev_prio:
                    reserved[loc_key] = inc.priority

        return reserved

    def _sort_pending_incidents(self) -> None:
        """Sortuje kolejkę malejąco po priorytecie, dając pierwszeństwo akcjom z częściową obsadą."""
        self.pending_incidents.sort(
            key=lambda inc: (int(inc.priority), len(inc.assigned_rescuers) > 0),
            reverse=True,
        )

    def _has_open_partial_non_search(self, exclude_incident: Optional[Incident] = None) -> bool:
        """Sprawdza, czy w kolejce czeka już inne nierozwiązane zgłoszenie nie-SEARCH z częściową obsadą."""
        return any(
            other is not exclude_incident
            and not other.is_resolved
            and str(other.incident_type).upper() != "SEARCH"
            and 0 < len(other.assigned_rescuers) < other.required_rescuers
            for other in self.pending_incidents
        )

    def _collect_preemption_candidates(self, critical_incident: Incident) -> List[Rescuer]:
        """Zbiera kandydatów do wywłaszczenia (dla CRITICAL także oczekujących na barierze AllOf w ON_SCENE)."""
        preemptible_states = {RescuerState.EN_ROUTE, RescuerState.MOBILIZING, RescuerState.SEARCHING}
        candidates = [
            r
            for r in self.rescuers
            if (
                r.state in preemptible_states
                or (
                    critical_incident.priority == Priority.CRITICAL
                    and r.state == RescuerState.ON_SCENE
                    and bool(getattr(r, "_waiting_for_team_assembly", False))
                )
            )
            and r.current_incident is not None
            and r.current_incident != critical_incident
            and r.current_incident.priority < critical_incident.priority
            and r.agent_id not in critical_incident.assigned_rescuers
        ]
        if not self.patrol_policy.allow_solo_departure and self.patrol_policy.min_patrol_size > 1:
            candidate_ids = {id(r) for r in candidates}
            # Nie rozrywamy grupy czekającej na barierze AllOf w ON_SCENE.
            filtered: List[Rescuer] = []
            for r in candidates:
                if (
                    r.state == RescuerState.ON_SCENE
                    and r.patrol_group is not None
                    and any(id(m) not in candidate_ids for m in r.patrol_group.members)
                ):
                    continue
                filtered.append(r)
            return filtered
        return candidates

    def _estimate_preemptible_complement(self, incident: Incident) -> int:
        """Bez mutacji stanu szacuje liczbę ratowników możliwych do dobrania przez wywłaszczenie."""
        if incident.priority < Priority.HIGH:
            return 0
        candidates = self._collect_preemption_candidates(incident)
        if not candidates:
            return 0
        now_min = float(self.env.now)
        if not self.patrol_policy.allow_solo_departure and self.patrol_policy.min_patrol_size > 1:
            min_size = self.patrol_policy.min_patrol_size
            grouped_units: Dict[Any, List[Rescuer]] = {}
            for r in candidates:
                unit_key = r.patrol_group.group_id if r.patrol_group is not None else f"SOLO_{r.agent_id}"
                grouped_units.setdefault(unit_key, []).append(r)
            total = 0
            for u in grouped_units.values():
                if len(u) < min_size:
                    continue
                verdict = self.eligibility_evaluator.evaluate_candidate_unit(
                    unit=u,
                    unit_eta_min=self._estimate_cluster_eta(u, incident.target_node),
                    incident=incident,
                    fleet=self.rescuers,
                    routing_service=self.routing_service,
                    now_min=now_min,
                    best_equipped_base_eta_min=None,
                    weather=self.weather,
                )
                if verdict.decision != CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY:
                    total += len(u)
            return total
        return sum(
            1
            for r in candidates
            if self.eligibility_evaluator.evaluate_candidate_unit(
                unit=[r],
                unit_eta_min=self._estimate_rescuer_eta(r, incident.target_node),
                incident=incident,
                fleet=self.rescuers,
                routing_service=self.routing_service,
                now_min=now_min,
                best_equipped_base_eta_min=None,
                weather=self.weather,
            ).decision
            != CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY
        )

    def _dispatch_available_to_incident(
        self,
        available: List[Rescuer],
        incident: Incident,
        needed: int,
        preemptible_complement_count: int = 0,
    ) -> int:
        """
        Przydziela dostępnych ratowników do incydentu z poszanowaniem polityki grup (`PatrolPolicy`),
        budżetu energetycznego oraz dostępności sprzętu (`DispatchEligibilityEvaluator` + `FIRST_RESPONDER`).
        Zwraca liczbę nowo zadysponowanych ratowników.
        """
        if not available or needed <= 0:
            return 0

        # Tryb klasyczny (1-osobowy, pełna kompatybilność wsteczna + kwalifikacja energii/sprzętu)
        if not self.patrol_policy.is_group_mode:
            remaining = list(available)
            dispatched_total = 0

            while needed > 0 and remaining:
                best_base_eta, best_base_unit = self._find_best_equipped_base_unit(
                    [[r] for r in remaining], incident, min_size=1
                )
                evaluated_solo: List[Tuple[Rescuer, EligibilityVerdict]] = []
                for r in remaining:
                    r_eta = self._estimate_rescuer_eta(r, incident.target_node)
                    verdict = self.eligibility_evaluator.evaluate_candidate_unit(
                        unit=[r],
                        unit_eta_min=r_eta,
                        incident=incident,
                        fleet=self.rescuers,
                        routing_service=self.routing_service,
                        now_min=float(self.env.now),
                        best_equipped_base_eta_min=best_base_eta,
                        weather=self.weather,
                    )
                    evaluated_solo.append((r, verdict))

                evaluated_solo.sort(key=lambda item: item[1].estimated_eta_min)
                full_solo = [
                    (r, v)
                    for r, v in evaluated_solo
                    if v.decision == CandidateDispatchDecision.DISPATCH_FULL
                ]
                fr_solo = [
                    (r, v)
                    for r, v in evaluated_solo
                    if v.decision == CandidateDispatchDecision.DISPATCH_AS_FIRST_RESPONDER
                ]

                if (
                    fr_solo
                    and best_base_unit is not None
                    and best_base_unit[0] in [r for r, _ in full_solo]
                    and (not full_solo or fr_solo[0][1].estimated_eta_min < full_solo[0][1].estimated_eta_min)
                ):
                    fr_rescuer = fr_solo[0][0]
                    eq_rescuer = best_base_unit[0]
                    count = self._dispatch_first_responder_and_equipment_team(
                        [fr_rescuer], [eq_rescuer], incident
                    )
                    remaining = [r for r in remaining if r not in (fr_rescuer, eq_rescuer)]
                    dispatched_total += count
                    needed = max(0, incident.required_rescuers - len(incident.assigned_rescuers))
                    continue

                if not full_solo:
                    break

                chosen = full_solo[0][0]
                incident.rescuer_roles[chosen.agent_id] = MissionRole.FULL_ASSIGNMENT
                self._dispatch_rescuer(chosen, incident)
                if self.recorder is not None:
                    self.recorder.record_patrol_dispatched(
                        float(self.env.now),
                        [chosen],
                        incident,
                        group_id=None,
                        role_name=MissionRole.FULL_ASSIGNMENT.value,
                    )
                remaining.remove(chosen)
                dispatched_total += 1
                needed = max(0, incident.required_rescuers - len(incident.assigned_rescuers))

            return dispatched_total

        min_unit = 1 if self.patrol_policy.allow_solo_departure else self.patrol_policy.min_patrol_size
        remaining_pool = list(available)
        dispatched_total = 0

        # 1. Formowanie spójnych grup z tych samych baz / punktów w terenie z oceną kwalifikowalności
        is_search_incident = str(incident.incident_type).upper() == "SEARCH"
        while needed > 0 and remaining_pool:
            # Przy zakazie wyjść solo (min_unit > 1), dla akcji wymagających zbiórki AllOf (poza SEARCH),
            # gdy brakuje < min_unit osób (np. 1 do 4-os. noszy), wysyłamy bezpieczną parę wsparcia (min_unit).
            effective_needed = (
                needed
                if self.patrol_policy.allow_solo_departure
                else max(needed, min_unit)
            )
            evaluated_clusters = self._evaluate_candidate_clusters(remaining_pool, incident)
            full_clusters = [
                (cluster, verdict)
                for cluster, verdict in evaluated_clusters
                if verdict.decision == CandidateDispatchDecision.DISPATCH_FULL
            ]
            fr_clusters = [
                (cluster, verdict)
                for cluster, verdict in evaluated_clusters
                if verdict.decision == CandidateDispatchDecision.DISPATCH_AS_FIRST_RESPONDER
                and len(cluster) >= min_unit
            ]

            # 0. Tryb FIRST_RESPONDER (szybki patrol ze szlaku bez sprzętu) + EQUIPMENT_SUPPORT (zespół z bazy)
            equipped_base_clusters = [
                (cluster, verdict)
                for cluster, verdict in full_clusters
                if len(cluster) >= min_unit and self._is_unit_at_home_base(cluster)
            ]
            fastest_full_eligible_eta = min(
                (v.estimated_eta_min for c, v in full_clusters if len(c) >= min_unit),
                default=float("inf"),
            )
            if (
                fr_clusters
                and equipped_base_clusters
                and fr_clusters[0][1].estimated_eta_min < fastest_full_eligible_eta
            ):
                fr_cluster = fr_clusters[0][0]
                base_cluster = equipped_base_clusters[0][0]
                desired_trail = (
                    max(min_unit, effective_needed - min_unit)
                    if effective_needed > min_unit
                    else min_unit
                )
                trail_take = self._select_safe_take_count(fr_cluster, desired=desired_trail, min_unit=min_unit)
                base_take = min(len(base_cluster), max(min_unit, effective_needed - trail_take))
                trail_unit = fr_cluster[:trail_take]
                base_unit = base_cluster[:base_take]
                count = self._dispatch_first_responder_and_equipment_team(trail_unit, base_unit, incident)
                for r in trail_unit + base_unit:
                    if r in remaining_pool:
                        remaining_pool.remove(r)
                dispatched_total += count
                needed = max(0, incident.required_rescuers - len(incident.assigned_rescuers))
                continue

            # A. Szukamy jednej lokalizacji mogącej wystawić pełny wymagany zespół (effective_needed)
            full_candidates: List[Tuple[float, List[Rescuer]]] = []
            for cluster, verdict in full_clusters:
                if len(cluster) >= effective_needed and effective_needed >= min_unit:
                    take = self._select_safe_take_count(cluster, desired=effective_needed, min_unit=min_unit)
                    chosen = cluster[:take]
                    cand_eta = (
                        verdict.estimated_eta_min
                        if take == len(cluster)
                        else self._estimate_cluster_eta(chosen, incident.target_node)
                    )
                    full_candidates.append((cand_eta, chosen))

            if full_candidates:
                full_candidates.sort(key=lambda item: item[0])
                best_group = full_candidates[0][1]
                self._form_and_dispatch_group(best_group, incident, role=MissionRole.FULL_ASSIGNMENT)
                for r in best_group:
                    remaining_pool.remove(r)
                dispatched_total += len(best_group)
                needed = max(0, incident.required_rescuers - len(incident.assigned_rescuers))
                break

            # Reguła 2.1: utrzymujemy maksymalnie 1 otwartą połówkę dla akcji AllOf (nie-SEARCH).
            if (
                self.patrol_policy.is_group_mode
                and not self.patrol_policy.allow_solo_departure
                and not is_search_incident
                and len(incident.assigned_rescuers) == 0
                and self._has_open_partial_non_search(exclude_incident=incident)
            ):
                dispatchable_now = sum(len(c) for c, _ in full_clusters if len(c) >= min_unit)
                if dispatchable_now + preemptible_complement_count < needed:
                    break

            # B. Szukamy bezpiecznych podgrup o rozmiarze >= min_unit z pojedynczych baz (np. 2+2 dla noszy 4-os.)
            sub_candidates: List[Tuple[float, List[Rescuer]]] = []
            for cluster, verdict in full_clusters:
                c = len(cluster)
                if c < min_unit:
                    continue
                if c >= effective_needed:
                    raw_take = effective_needed
                elif (effective_needed - c) >= min_unit:
                    raw_take = c
                elif (effective_needed - min_unit) >= min_unit:
                    raw_take = min(c, effective_needed - min_unit)
                else:
                    raw_take = c

                take = self._select_safe_take_count(cluster, desired=raw_take, min_unit=min_unit)
                if take < min_unit:
                    continue

                chosen = cluster[:take]
                cand_eta = (
                    verdict.estimated_eta_min
                    if take == len(cluster)
                    else self._estimate_cluster_eta(chosen, incident.target_node)
                )
                sub_candidates.append((cand_eta, chosen))

            if sub_candidates:
                sub_candidates.sort(key=lambda item: item[0])
                best_sub = sub_candidates[0][1]
                self._form_and_dispatch_group(best_sub, incident, role=MissionRole.FULL_ASSIGNMENT)
                for r in best_sub:
                    remaining_pool.remove(r)
                dispatched_total += len(best_sub)
                needed = max(0, incident.required_rescuers - len(incident.assigned_rescuers))
                continue

            # C. Brak jednej bazy z >= min_unit ratownikami
            if self.patrol_policy.allow_solo_departure:
                eligible_members = [r for cluster, _ in full_clusters for r in cluster]
                eligible_members.sort(key=lambda r: self._estimate_rescuer_eta(r, incident.target_node))
                fallback = eligible_members[:needed]
                for rescuer in fallback:
                    incident.rescuer_roles[rescuer.agent_id] = MissionRole.FULL_ASSIGNMENT
                    self._dispatch_rescuer(rescuer, incident)
                    if self.recorder is not None:
                        self.recorder.record_patrol_dispatched(
                            float(self.env.now),
                            [rescuer],
                            incident,
                            group_id=None,
                            role_name=MissionRole.FULL_ASSIGNMENT.value,
                        )
                dispatched_total += len(fallback)
                needed = max(0, incident.required_rescuers - len(incident.assigned_rescuers))
            # Przy zakazie wyjść solo (allow_solo_departure=False) NIE wysyłamy samotnego ratownika!
            break

        return dispatched_total

    def handle_incident(self, incident: Incident) -> None:
        """Główna metoda wywoływana, gdy wpływa nowe zgłoszenie."""
        eff_required = self.patrol_policy.effective_required_rescuers(incident)
        if eff_required > incident.required_rescuers:
            incident.required_rescuers = eff_required

        incident.init_events(self.env)
        if self.recorder is not None:
            self.recorder.record_incident_created(float(self.env.now), incident)

        # 1. Sprawdzamy ilu ratowników jeszcze potrzeba do tego wypadku
        needed = incident.required_rescuers - len(incident.assigned_rescuers)
        if needed <= 0:
            return

        self._log(
            f"[{self.env.now:.1f} min] [DYSPOZYTOR] Zgłoszenie: {incident.incident_id} w węźle {incident.target_node} "
            f"({incident.priority.name}, wymaganych: {incident.required_rescuers})."
        )

        # 2. Szukamy dostępnych ratowników (w bazie IDLE lub powracających RETURNING bez przydzielonej akcji)
        available = [
            r for r in self.rescuers
            if r.state in [RescuerState.IDLE, RescuerState.RETURNING]
            and r.current_incident is None
            and r.agent_id not in incident.assigned_rescuers
        ]

        # Reguła 2.1: przed otwarciem nowej połówki priorytetowo domykamy czekające akcje z częściową obsadą
        if available and self.pending_incidents:
            self.pending_incidents = [inc for inc in self.pending_incidents if not inc.is_resolved]
            self._sort_pending_incidents()
            for pending_inc in list(self.pending_incidents):
                if (
                    pending_inc is incident
                    or pending_inc.priority < incident.priority
                    or not (0 < len(pending_inc.assigned_rescuers) < pending_inc.required_rescuers)
                ):
                    continue
                avail_for_p = [
                    r
                    for r in self.rescuers
                    if r.state in (RescuerState.IDLE, RescuerState.RETURNING)
                    and r.current_incident is None
                    and r.agent_id not in pending_inc.assigned_rescuers
                ]
                if not avail_for_p:
                    break
                p_needed = pending_inc.required_rescuers - len(pending_inc.assigned_rescuers)
                if p_needed > 0:
                    self._dispatch_available_to_incident(avail_for_p, pending_inc, p_needed)
                if len(pending_inc.assigned_rescuers) >= pending_inc.required_rescuers and pending_inc in self.pending_incidents:
                    self.pending_incidents.remove(pending_inc)
            available = [
                r for r in self.rescuers
                if r.state in [RescuerState.IDLE, RescuerState.RETURNING]
                and r.current_incident is None
                and r.agent_id not in incident.assigned_rescuers
            ]

        if available:
            higher_pending = [
                p
                for p in self.pending_incidents
                if p is not incident
                and not p.is_resolved
                and p.priority >= Priority.HIGH
                and p.priority > incident.priority
                and len(p.assigned_rescuers) < p.required_rescuers
            ]
            for pending_hi in higher_pending:
                avail_for_p = [
                    r
                    for r in self.rescuers
                    if r.state in (RescuerState.IDLE, RescuerState.RETURNING)
                    and r.current_incident is None
                    and r.agent_id not in pending_hi.assigned_rescuers
                ]
                if not avail_for_p:
                    break
                p_needed = pending_hi.required_rescuers - len(pending_hi.assigned_rescuers)
                if p_needed > 0:
                    self._dispatch_available_to_incident(avail_for_p, pending_hi, p_needed)
                if (
                    len(pending_hi.assigned_rescuers) >= pending_hi.required_rescuers
                    and pending_hi in self.pending_incidents
                ):
                    self.pending_incidents.remove(pending_hi)

            available = [
                r for r in self.rescuers
                if r.state in [RescuerState.IDLE, RescuerState.RETURNING]
                and r.current_incident is None
                and r.agent_id not in incident.assigned_rescuers
            ]
            still_higher = [
                p
                for p in higher_pending
                if not p.is_resolved and len(p.assigned_rescuers) < p.required_rescuers
            ]
            if still_higher and available:
                reserved = self._compute_regenerating_reserved_bases(available, still_higher)
                if reserved:
                    available = [
                        r
                        for r in available
                        if reserved.get(self._location_key(r), 0) <= incident.priority
                    ]

        if available:
            preempt_comp = (
                self._estimate_preemptible_complement(incident)
                if incident.priority >= Priority.HIGH
                else 0
            )
            self._dispatch_available_to_incident(
                available,
                incident,
                needed,
                preemptible_complement_count=preempt_comp,
            )
            needed = incident.required_rescuers - len(incident.assigned_rescuers)

        # 3. Jeśli nadal brakuje ratowników, a priorytet jest wysoki -> triage / wywłaszczenie w pętli
        if needed > 0 and incident.priority >= Priority.HIGH:
            while needed > 0:
                preempted_count = self._try_preemption(incident, needed=needed)
                if preempted_count <= 0:
                    break
                needed = incident.required_rescuers - len(incident.assigned_rescuers)

        # 4. Jeśli nadal brakuje ratowników -> zgłoszenie trafia do kolejki oczekujących
        if needed > 0:
            if incident not in self.pending_incidents:
                self._log(
                    f"[{self.env.now:.1f} min] [DYSPOZYTOR] Zgłoszenie {incident.incident_id} "
                    f"wymaga jeszcze {needed}/{incident.required_rescuers} ratowników. Trafia do kolejki."
                )
                self.pending_incidents.append(incident)
                self._sort_pending_incidents()
                if self.recorder is not None:
                    self.recorder.record_incident_status(float(self.env.now), incident, "QUEUED")
            self._ensure_idle_recovery_watchers()
        else:
            if incident in self.pending_incidents:
                self.pending_incidents.remove(incident)

    def _dispatch_rescuer(
        self,
        rescuer: Rescuer,
        incident: Incident,
        mobilization_delay: Optional[float] = None,
    ):
        if (
            rescuer.state in (RescuerState.RETURNING, RescuerState.IDLE)
            and rescuer.process
            and rescuer.process.is_alive
            and rescuer.process is not self.env.active_process
        ):
            rescuer.process.interrupt(f"Przekierowanie do {incident.incident_id}")
            rescuer.assign_incident(incident, mobilization_delay=mobilization_delay)
        else:
            rescuer.assign_incident(incident, mobilization_delay=mobilization_delay)

    def _try_preemption(self, critical_incident: Incident, needed: int = 1) -> int:
        """
        Wywłaszcza ratowników z akcji o niższym priorytecie (Triage).
        W trybie grupowym (allow_solo_departure=False) przekierowuje całe spójne patrole
        (lub bezpieczne podgrupy >= min_patrol_size), nigdy nie zostawiając pojedynczego ratownika samego w górach.
        Zwraca liczbę przekierowanych ratowników (0 jeśli brak kandydatów).
        """
        candidates = self._collect_preemption_candidates(critical_incident)
        if not candidates:
            return 0

        # Tryb grupowy z zakazem rozrywania par BHP (oraz z ochroną EVACUATING / ON_SCENE i kontrolą energii)
        if not self.patrol_policy.allow_solo_departure and self.patrol_policy.min_patrol_size > 1:
            min_size = self.patrol_policy.min_patrol_size
            grouped_units: Dict[Any, List[Rescuer]] = {}
            for r in candidates:
                unit_key = r.patrol_group.group_id if r.patrol_group is not None else f"SOLO_{r.agent_id}"
                grouped_units.setdefault(unit_key, []).append(r)

            valid_units = [
                u
                for u in grouped_units.values()
                if len(u) >= min_size
                and self.eligibility_evaluator.evaluate_candidate_unit(
                    unit=u,
                    unit_eta_min=self._estimate_cluster_eta(u, critical_incident.target_node),
                    incident=critical_incident,
                    fleet=self.rescuers,
                    routing_service=self.routing_service,
                    now_min=float(self.env.now),
                    best_equipped_base_eta_min=None,
                    weather=self.weather,
                ).decision
                != CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY
            ]
            if not valid_units:
                return 0

            # Wybieramy najpierw patrole w drodze (0) zamiast czekających w ON_SCENE (1), następnie najniższy priorytet i najkrótsze ETA
            victim_unit = min(
                valid_units,
                key=lambda unit: (
                    int(any(r.state == RescuerState.ON_SCENE for r in unit)),
                    int(unit[0].current_incident.priority),
                    self._estimate_cluster_eta(unit, critical_incident.target_node),
                ),
            )

            # Jeśli grupa w terenie nie niesie sprzętu/quada i nie jest w SEARCHING, a po odłączeniu
            # zostaje pełna bezpieczna podgrupa (>= min_size), można ją podzielić; w przeciwnym razie
            # przekierowujemy całą grupę atomowo (ochrona BHP, quadów i lidera GroupStepCoordinator).
            if (
                not self._must_stay_atomic(victim_unit)
                and needed >= min_size
                and (len(victim_unit) - needed) >= min_size
            ):
                to_redirect = victim_unit[:needed]
            else:
                to_redirect = list(victim_unit)

            old_incident = to_redirect[0].current_incident
            old_group = to_redirect[0].patrol_group
            old_group_id = old_group.group_id if old_group is not None else None
            inherited_qc = None
            if (
                old_group is not None
                and old_group.quad_controller is not None
                and len(to_redirect) == len(old_group.members)
            ):
                inherited_qc = old_group.quad_controller
                old_group.quad_controller = None

            self._log(
                f"[{self.env.now:.1f} min] [TRIAGE PREEMPTION] Wywłaszczenie patrolu "
                f"({', '.join(r.agent_id for r in to_redirect)})! "
                f"Porzuca {old_incident.incident_id} ({old_incident.priority.name}) "
                f"-> Przekierowany do {critical_incident.incident_id} ({critical_incident.priority.name})!"
            )
            if self.recorder is not None:
                self.recorder.record_triage_preemption(
                    float(self.env.now),
                    to_redirect,
                    old_incident,
                    critical_incident,
                )

            for r in to_redirect:
                if r.patrol_group is not None:
                    r.patrol_group.remove_member(r)
                old_incident.release_preempted_rescuer(r.agent_id)

            if old_group is not None and old_group.size == 0:
                if old_group.step_coordinator is not None:
                    old_group.step_coordinator.cancel_pending(f"Triage: {critical_incident.incident_id}")
                if old_incident.search_context is not None and old_group_id is not None:
                    old_incident.search_context.release_group_claim(old_group_id)

            if old_incident not in self.pending_incidents and not old_incident.is_resolved:
                self.pending_incidents.append(old_incident)
                self._sort_pending_incidents()

            quad_cap = max(1, QuadGaragePolicyConfig().quad_capacity)
            perm_quads = sum(1 for r in to_redirect if r.has_permanent_quad)
            new_group = PatrolGroup(
                group_id=self._next_group_id(),
                members=list(to_redirect),
                incident_id=critical_incident.incident_id,
                origin_base_node=to_redirect[0].current_node,
                sync_speed=self.patrol_policy.sync_group_speed,
                quad_controller=inherited_qc
                or QuadMobilityController(
                    has_permanent_quad=(perm_quads * quad_cap >= len(to_redirect))
                ),
            )
            new_group.attach_to_members()

            redirected = 0
            for r in to_redirect:
                if r.process and r.process.is_alive:
                    critical_incident.rescuer_roles[r.agent_id] = MissionRole.FULL_ASSIGNMENT
                    r.process.interrupt(f"Triage: {critical_incident.incident_id}")
                    r.assign_incident(critical_incident)
                    redirected += 1
            return redirected

        # Tryb jednoosobowy (legacy / allow_solo_departure=True)
        energy_ok_candidates = [
            r
            for r in candidates
            if self.eligibility_evaluator.evaluate_candidate_unit(
                unit=[r],
                unit_eta_min=self._estimate_rescuer_eta(r, critical_incident.target_node),
                incident=critical_incident,
                fleet=self.rescuers,
                routing_service=self.routing_service,
                now_min=float(self.env.now),
                best_equipped_base_eta_min=None,
                weather=self.weather,
            ).decision
            != CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY
        ]
        if not energy_ok_candidates:
            return 0

        victim_rescuer = min(
            energy_ok_candidates,
            key=lambda r: (
                int(r.state == RescuerState.ON_SCENE),
                int(r.current_incident.priority),
                self._estimate_rescuer_eta(r, critical_incident.target_node),
            ),
        )
        old_incident = victim_rescuer.current_incident
        old_group = victim_rescuer.patrol_group
        old_claim_key = old_group.group_id if old_group is not None else victim_rescuer.agent_id
        self._log(
            f"[{self.env.now:.1f} min] [TRIAGE PREEMPTION] Wywłaszczenie {victim_rescuer.agent_id}! "
            f"Porzuca {old_incident.incident_id} ({old_incident.priority.name}) "
            f"-> Przekierowany do {critical_incident.incident_id} ({critical_incident.priority.name})!"
        )
        if self.recorder is not None:
            self.recorder.record_triage_preemption(
                float(self.env.now),
                [victim_rescuer],
                old_incident,
                critical_incident,
            )

        if old_group is not None:
            old_group.remove_member(victim_rescuer)
            if old_group.step_coordinator is not None and old_group.size == 0:
                old_group.step_coordinator.cancel_pending(f"Triage: {critical_incident.incident_id}")
        old_incident.release_preempted_rescuer(victim_rescuer.agent_id)
        if old_incident.search_context is not None:
            old_incident.search_context.release_group_claim(old_claim_key)

        if old_incident not in self.pending_incidents and not old_incident.is_resolved:
            self.pending_incidents.append(old_incident)
            self._sort_pending_incidents()
        if victim_rescuer.process and victim_rescuer.process.is_alive:
            critical_incident.rescuer_roles[victim_rescuer.agent_id] = MissionRole.FULL_ASSIGNMENT
            victim_rescuer.process.interrupt(f"Triage: {critical_incident.incident_id}")
            victim_rescuer.assign_incident(critical_incident)
            return 1
        return 0

    def notify_rescuer_available(self, rescuer: Rescuer) -> bool:
        """
        Wywoływane automatycznie przez ratownika, gdy skończył akcję lub wrócił do bazy.
        Jeśli w kolejce czeka wypadek, przydziela nowe zadanie (w trybie grupowym — jako zwarty patrol).
        """
        # Czyścimy z kolejki wypadki już rozwiązane
        self.pending_incidents = [inc for inc in self.pending_incidents if not inc.is_resolved]
        if not self.pending_incidents:
            return False

        # Sortujemy kolejkę po priorytecie (najważniejsze pierwsze, rozpoczęte przed nierozpoczętymi)
        self._sort_pending_incidents()

        if not self.patrol_policy.is_group_mode:
            now_min = float(self.env.now)
            reserved_prio: Optional[Priority] = None
            is_solo_regen_in_base = (
                rescuer.current_node == rescuer.base_node
                and rescuer._mid_edge is None
                and getattr(rescuer, "energy_tracker", None) is not None
                and rescuer.energy_tracker.energy_ratio(now_min) < 0.85
            )
            enforce_eq = bool(
                getattr(getattr(self.eligibility_evaluator, "config", None), "enforce_equipment_check", False)
            ) and self.eligibility_evaluator.fleet_manages_equipment(self.rescuers)
            equipment_policy = getattr(self.eligibility_evaluator, "equipment_policy", None)

            for incident in list(self.pending_incidents):
                if rescuer.agent_id in incident.assigned_rescuers:
                    continue
                if reserved_prio is not None and incident.priority < reserved_prio:
                    continue

                needed = incident.required_rescuers - len(incident.assigned_rescuers)
                if needed > 0:
                    verdict = self.eligibility_evaluator.evaluate_candidate_unit(
                        unit=[rescuer],
                        unit_eta_min=self._estimate_rescuer_eta(rescuer, incident.target_node),
                        incident=incident,
                        fleet=self.rescuers,
                        routing_service=self.routing_service,
                        now_min=now_min,
                        best_equipped_base_eta_min=None,
                        weather=self.weather,
                    )
                    if not verdict.is_eligible:
                        if (
                            is_solo_regen_in_base
                            and incident.priority >= Priority.HIGH
                            and verdict.decision == CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY
                        ):
                            has_eq = True
                            if enforce_eq and equipment_policy is not None:
                                assigned_objs = [r for r in self.rescuers if r.agent_id in incident.assigned_rescuers]
                                still_needed = equipment_policy.missing_equipment_on_incident(incident, assigned_objs)
                                accessible = equipment_policy.equipment_accessible_to_unit([rescuer])
                                has_eq = still_needed.issubset(accessible)
                            if has_eq and (reserved_prio is None or incident.priority > reserved_prio):
                                reserved_prio = incident.priority
                        continue

                    self._log(
                        f"[{self.env.now:.1f} min] [DYSPOZYTOR] Ratownik {rescuer.agent_id} pobiera z kolejki "
                        f"zgłoszenie {incident.incident_id} ({incident.priority.name}) "
                        f"[{len(incident.assigned_rescuers) + 1}/{incident.required_rescuers} ratowników]!"
                    )
                    assigned_role = verdict.assigned_role or MissionRole.FULL_ASSIGNMENT
                    incident.rescuer_roles[rescuer.agent_id] = assigned_role
                    self._dispatch_rescuer(rescuer, incident)
                    if self.recorder is not None:
                        self.recorder.record_patrol_dispatched(
                            float(self.env.now),
                            [rescuer],
                            incident,
                            group_id=None,
                            role_name=assigned_role.value,
                        )

                    if len(incident.assigned_rescuers) >= incident.required_rescuers:
                        self.pending_incidents.remove(incident)
                    return True
            return False

        # Tryb grupowy: kompletujemy pełne grupy ze wszystkich dostępnych teraz ratowników
        base_available = [
            r
            for r in self.rescuers
            if (
                r is rescuer
                or (r.state in (RescuerState.IDLE, RescuerState.RETURNING) and r.current_incident is None)
            )
            and r.current_incident is None
        ]
        if not self._has_dispatchable_group_unit(base_available):
            return False

        reserved_base_prio: Dict[Tuple[Any, ...], Priority] = {}
        for incident in list(self.pending_incidents):
            needed = incident.required_rescuers - len(incident.assigned_rescuers)
            if needed <= 0:
                if incident in self.pending_incidents:
                    self.pending_incidents.remove(incident)
                continue

            available = [
                r
                for r in base_available
                if r.agent_id not in incident.assigned_rescuers
                and reserved_base_prio.get(self._location_key(r), 0) <= incident.priority
            ]
            if not self._has_dispatchable_group_unit(available):
                if incident.priority >= Priority.HIGH:
                    new_res = self._compute_regenerating_reserved_bases(base_available, [incident])
                    for lk, pr in new_res.items():
                        if lk not in reserved_base_prio or pr > reserved_base_prio[lk]:
                            reserved_base_prio[lk] = pr
                continue

            dispatched = self._dispatch_available_to_incident(available, incident, needed)
            if dispatched > 0:
                if len(incident.assigned_rescuers) >= incident.required_rescuers and incident in self.pending_incidents:
                    self.pending_incidents.remove(incident)
                base_available = [
                    r
                    for r in self.rescuers
                    if r.state in (RescuerState.IDLE, RescuerState.RETURNING)
                    and r.current_incident is None
                ]

            if (
                incident.priority >= Priority.HIGH
                and len(incident.assigned_rescuers) < incident.required_rescuers
                and base_available
            ):
                new_res = self._compute_regenerating_reserved_bases(base_available, [incident])
                for lk, pr in new_res.items():
                    if lk not in reserved_base_prio or pr > reserved_base_prio[lk]:
                        reserved_base_prio[lk] = pr

            if not self._has_dispatchable_group_unit(base_available):
                break

        return rescuer.current_incident is not None

    def _has_dispatchable_group_unit(self, available: Sequence[Rescuer]) -> bool:
        """
        Szybki filtr O(|R|) sprawdzający przed pętlą po `pending_incidents`, czy wśród wolnych
        ratowników istnieje choć jeden klaster mogący wystawić minimalny patrol (`>= min_unit`)
        posiadający niezerową rezerwę powyżej progu bezpieczeństwa `min_mission_reserve_ratio`.
        """
        if not available:
            return False
        if not self.patrol_policy.is_group_mode or self.patrol_policy.allow_solo_departure:
            return True

        min_unit = self.patrol_policy.min_patrol_size
        if len(available) < min_unit:
            return False

        enforce_energy = bool(
            getattr(getattr(self.eligibility_evaluator, "config", None), "enforce_energy_threshold", False)
        )
        now_min = float(self.env.now)
        clusters_map: Dict[Tuple[Any, ...], List[Rescuer]] = defaultdict(list)
        for r in available:
            clusters_map[self._location_key(r)].append(r)

        for cluster in clusters_map.values():
            if len(cluster) < min_unit:
                continue
            if not enforce_energy:
                return True

            if self._is_unit_at_home_base(cluster):
                viable_count = 0
                for r in cluster:
                    tr = getattr(r, "energy_tracker", None)
                    if tr is None:
                        viable_count += 1
                    elif tr.energy_ratio(now_min) >= tr.physiology.fatigue_threshold_ratio:
                        viable_count += 1
                    elif tr.can_afford_kj(now_min, 0.0):
                        viable_count += 1
                if viable_count >= min_unit:
                    return True
            else:
                if all(
                    getattr(r, "energy_tracker", None) is None
                    or r.energy_tracker.can_afford_kj(now_min, 0.0)
                    for r in cluster
                ):
                    return True

        return False

    # ------------------------------------------------------------------
    # Metody walidacji energii, sprzętu, baz aktywnych i rotacji zmian (Fazy 3–5)
    # ------------------------------------------------------------------

    def get_operating_bases(self) -> List["RescueBase"]:
        """
        Zwraca unikalną listę **działających (`base.is_active == True`)** obiektów `RescueBase`
        w bieżącym scenariuszu (wykorzystywana m.in. przez `EvacuationPolicy.build_evacuation_plan`).
        """
        seen_ids: set[int] = set()
        operating: List["RescueBase"] = []
        for rescuer in self.rescuers:
            base = getattr(rescuer, "base", None)
            if base is None or not base.is_active:
                continue
            key = id(base)
            if key not in seen_ids:
                seen_ids.add(key)
                operating.append(base)
        return operating

    def _evaluate_candidate_clusters(
        self,
        available: List[Rescuer],
        incident: Incident,
    ) -> List[Tuple[List[Rescuer], EligibilityVerdict]]:
        """
        Grupuje wolnych ratowników wg lokalizacji (`_location_key`), wyznacza najszybszy zespół bazowy
        posiadający brakujący sprzęt (`best_equipped_base_eta_min`), a następnie ocenia każdy klaster
        poprzez `DispatchEligibilityEvaluator.evaluate_candidate_unit`.
        """
        clusters_map: Dict[Tuple[Any, Any], List[Rescuer]] = defaultdict(list)
        for rescuer in available:
            clusters_map[self._location_key(rescuer)].append(rescuer)

        now_min = float(self.env.now)
        min_unit = 1 if self.patrol_policy.allow_solo_departure else self.patrol_policy.min_patrol_size

        ordered_clusters: List[List[Rescuer]] = []
        for cluster in clusters_map.values():
            if not self.patrol_policy.allow_solo_departure and len(cluster) < min_unit:
                continue
            # W bazie macierzystej jeden zmęczony ratownik (< 30% glikogenu) nie może „zatruwać”
            # wypoczętej części załogi — odfiltrowujemy regenerujących się, jeśli zostają wypoczęci ratownicy.
            if self._is_unit_at_home_base(cluster):
                rested = [
                    r
                    for r in cluster
                    if getattr(r, "energy_tracker", None) is None
                    or r.energy_tracker.energy_ratio(now_min) >= r.energy_tracker.physiology.fatigue_threshold_ratio
                ]
                if len(rested) >= min_unit:
                    cluster = rested

            rescuer_eta_cache: Dict[Tuple[Any, ...], float] = {}

            def _cached_rescuer_eta(r: Rescuer) -> float:
                sig = (
                    r.current_node,
                    r._mid_edge,
                    r.state,
                    r.is_volunteer,
                    round(float(r.effective_speed_factor), 6),
                    r.is_using_quad,
                    id(r.base),
                )
                val = rescuer_eta_cache.get(sig)
                if val is None:
                    val = self._estimate_rescuer_eta(r, incident.target_node)
                    rescuer_eta_cache[sig] = val
                return val

            ordered_clusters.append(
                sorted(
                    cluster,
                    key=lambda r: (
                        _cached_rescuer_eta(r),
                        -(
                            r.energy_tracker.energy_ratio(now_min)
                            if getattr(r, "energy_tracker", None) is not None
                            else 1.0
                        ),
                    ),
                )
            )

        if not ordered_clusters:
            return []

        cluster_etas: List[float] = [
            self._estimate_cluster_eta(cluster, incident.target_node)
            for cluster in ordered_clusters
        ]

        best_base_eta, _ = self._find_best_equipped_base_unit(
            ordered_clusters,
            incident,
            min_size=min_unit,
            precomputed_etas=cluster_etas,
        )

        evaluated: List[Tuple[List[Rescuer], EligibilityVerdict]] = []
        for cluster, unit_eta in zip(ordered_clusters, cluster_etas):
            verdict = self.eligibility_evaluator.evaluate_candidate_unit(
                unit=cluster,
                unit_eta_min=unit_eta,
                incident=incident,
                fleet=self.rescuers,
                routing_service=self.routing_service,
                now_min=now_min,
                best_equipped_base_eta_min=best_base_eta,
                weather=self.weather,
            )
            if (
                verdict.decision == CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY
                and self._is_unit_at_home_base(cluster)
                and len(cluster) > min_unit
            ):
                passing = [
                    r
                    for r in cluster
                    if self.eligibility_evaluator.evaluate_candidate_unit(
                        unit=[r],
                        unit_eta_min=self._estimate_rescuer_eta(r, incident.target_node),
                        incident=incident,
                        fleet=self.rescuers,
                        routing_service=self.routing_service,
                        now_min=now_min,
                        best_equipped_base_eta_min=best_base_eta,
                        weather=self.weather,
                    ).decision
                    != CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY
                ]
                if len(passing) >= min_unit:
                    passing.sort(
                        key=lambda r: (
                            self._estimate_rescuer_eta(r, incident.target_node),
                            -(
                                r.energy_tracker.energy_ratio(now_min)
                                if getattr(r, "energy_tracker", None) is not None
                                else 1.0
                            ),
                        )
                    )
                    sub_eta = self._estimate_cluster_eta(passing, incident.target_node)
                    sub_verdict = self.eligibility_evaluator.evaluate_candidate_unit(
                        unit=passing,
                        unit_eta_min=sub_eta,
                        incident=incident,
                        fleet=self.rescuers,
                        routing_service=self.routing_service,
                        now_min=now_min,
                        best_equipped_base_eta_min=best_base_eta,
                        weather=self.weather,
                    )
                    if sub_verdict.decision != CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY:
                        evaluated.append((passing, sub_verdict))
                        continue
            evaluated.append((cluster, verdict))

        evaluated.sort(key=lambda item: item[1].estimated_eta_min)
        return evaluated

    def _dispatch_first_responder_and_equipment_team(
        self,
        trail_unit: List[Rescuer],
        equipped_base_unit: List[Rescuer],
        incident: Incident,
    ) -> int:
        """
        Wysyła równolegle szybki patrol ze szlaku jako `FIRST_RESPONDER` (wczesna stabilizacja/RKO)
        oraz zespół ze stacji posiadającej brakujące AED/nosze jako `EQUIPMENT_SUPPORT`.
        Inicjalizuje barierę sprzętową `incident.equipment_ready_event`, na której `FIRST_RESPONDER`
        prowadzi podtrzymanie funkcji życiowych do momentu przybycia sprzętu.
        """
        incident.ensure_equipment_ready_event(self.env, already_satisfied=False)

        self._log(
            f"[{self.env.now:.1f} min] [DYSPOZYTOR] Tryb FIRST_RESPONDER + EQUIPMENT_SUPPORT dla {incident.incident_id}: "
            f"szlak=({', '.join(r.agent_id for r in trail_unit)}) + "
            f"baza=({', '.join(r.agent_id for r in equipped_base_unit)})."
        )

        if self.patrol_policy.is_group_mode or len(trail_unit) > 1:
            self._form_and_dispatch_group(trail_unit, incident, role=MissionRole.FIRST_RESPONDER)
        else:
            for r in trail_unit:
                incident.rescuer_roles[r.agent_id] = MissionRole.FIRST_RESPONDER
                self._dispatch_rescuer(r, incident)
                if self.recorder is not None:
                    self.recorder.record_patrol_dispatched(
                        float(self.env.now),
                        [r],
                        incident,
                        group_id=None,
                        role_name=MissionRole.FIRST_RESPONDER.value,
                    )

        if self.patrol_policy.is_group_mode or len(equipped_base_unit) > 1:
            self._form_and_dispatch_group(equipped_base_unit, incident, role=MissionRole.EQUIPMENT_SUPPORT)
        else:
            for r in equipped_base_unit:
                incident.rescuer_roles[r.agent_id] = MissionRole.EQUIPMENT_SUPPORT
                self._dispatch_rescuer(r, incident)
                if self.recorder is not None:
                    self.recorder.record_patrol_dispatched(
                        float(self.env.now),
                        [r],
                        incident,
                        group_id=None,
                        role_name=MissionRole.EQUIPMENT_SUPPORT.value,
                    )

        # Rozszerzamy barierę arrival_events do pełnego składu obu zespołów (brak przedwczesnego startu AllOf)
        incident.init_events(self.env)
        if self.recorder is not None:
            self.recorder.record_incident_created(float(self.env.now), incident)
        while len(incident.arrival_events) < len(incident.assigned_rescuers):
            incident.arrival_events.append(self.env.event())

        return len(trail_unit) + len(equipped_base_unit)

    def request_search_shift_handover(
        self,
        incident: Incident,
        departing_group: PatrolGroup,
    ) -> None:
        """
        Obsługuje zgłoszenie podmiany zmiany (*shift handover*), gdy patrol w `SEARCHING`
        osiąga granicę bezpiecznej rezerwy energetycznej na powrót do bazy.
        Zachowuje tablicę `incident.search_context` (odwiedzone węzły i rozkład `BayesianPOAModel`),
        odpina schodzący patrol i natychmiast próbuje zadysponować świeżą zmianę z dostępnych baz.
        """
        departing_members = list(departing_group.members)
        for r in departing_members:
            incident.release_preempted_rescuer(r.agent_id)

        if incident.search_context is not None:
            incident.search_context.release_group_claim(departing_group.group_id)
        if departing_group.step_coordinator is not None:
            departing_group.step_coordinator.cancel_pending("shift_handover")

        if incident.is_resolved:
            return

        self._log(
            f"[{self.env.now:.1f} min] [SHIFT HANDOVER] Patrol {departing_group.group_id} "
            f"schodzi z poszukiwań {incident.incident_id} z powodu rezerwy energii — dysponowanie świeżej zmiany."
        )
        if self.recorder is not None:
            self.recorder.record_shift_handover(float(self.env.now), incident, departing_group)

        if incident not in self.pending_incidents:
            self.pending_incidents.append(incident)
            self._sort_pending_incidents()

        needed = max(0, incident.required_rescuers - len(incident.assigned_rescuers))
        if needed <= 0:
            return

        available = [
            r
            for r in self.rescuers
            if r not in departing_members
            and r.state in (RescuerState.IDLE, RescuerState.RETURNING)
            and r.current_incident is None
            and r.agent_id not in incident.assigned_rescuers
        ]
        if available:
            self._dispatch_available_to_incident(available, incident, needed)
            if len(incident.assigned_rescuers) >= incident.required_rescuers and incident in self.pending_incidents:
                self.pending_incidents.remove(incident)
        if len(incident.assigned_rescuers) < incident.required_rescuers:
            self._ensure_idle_recovery_watchers()

