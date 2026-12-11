from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import simpy

from src.core.incident import Incident, Priority
from src.core.patrol import PatrolGroup, PatrolPolicy
from src.core.rescuer import Rescuer, RescuerState
from src.routing.routing_interface import AbstractRoutingService

if TYPE_CHECKING:
    from src.core.base import RescueBase
    from src.core.dispatch.eligibility_interface import (
        AbstractDispatchEligibilityEvaluator,
        EligibilityVerdict,
    )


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
    ):
        self.env = env
        self.rescuers = rescuers
        self.routing_service = routing_service
        self.verbose: bool = bool(verbose)
        self.eligibility_evaluator: Optional["AbstractDispatchEligibilityEvaluator"] = eligibility_evaluator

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

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _next_group_id(self) -> str:
        self._group_counter += 1
        return f"PATROL_{self._group_counter:03d}"

    def _location_key(self, rescuer: Rescuer) -> Tuple[Any, Any]:
        """Klucz bieżącego położenia pozwalający parować ratowników stojących w tej samej bazie/miejscu."""
        return (rescuer.current_node, rescuer._mid_edge)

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

    def _estimate_group_eta(self, members: List[Rescuer], target_node: Any) -> float:
        """Szacuje rzeczywisty czas dotarcia zwartej grupy (wspólne tempo + wspólna zbiórka w bazie)."""
        if not members:
            return float("inf")

        group_speed = (
            min(float(r.speed_factor) for r in members)
            if self.patrol_policy.sync_group_speed
            else None
        )
        group_mob = self._compute_group_mobilization(members) if self.patrol_policy.sync_group_departure else 0.0
        return max(
            self._estimate_rescuer_eta(
                r,
                target_node,
                speed_override=group_speed,
                extra_mob_delay=group_mob,
            )
            for r in members
        )

    def _compute_group_mobilization(self, members: List[Rescuer]) -> float:
        """Wylicza czas wspólnej zbiórki patrolu w bazie (5 min jeśli w grupie jest wolny ochotnik w bazie)."""
        delays = []
        for r in members:
            if r.state == RescuerState.MOBILIZING:
                delays.append(r._remaining_mobilization)
            elif r.is_volunteer and r.state == RescuerState.IDLE and r.current_node == r.base_node and r._mid_edge is None:
                delays.append(5.0)
            else:
                delays.append(0.0)
        return max(delays, default=0.0)

    def _form_and_dispatch_group(self, members: List[Rescuer], incident: Incident) -> PatrolGroup:
        """Tworzy zwarty obiekt PatrolGroup i jednocześnie wysyła cały zespół do incydentu."""
        for r in members:
            if r.patrol_group is not None:
                r.patrol_group.remove_member(r)

        group = PatrolGroup(
            group_id=self._next_group_id(),
            members=list(members),
            incident_id=incident.incident_id,
            origin_base_node=members[0].current_node if members else None,
            sync_speed=self.patrol_policy.sync_group_speed,
        )
        group.attach_to_members()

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

        return group

    def _dispatch_available_to_incident(
        self,
        available: List[Rescuer],
        incident: Incident,
        needed: int,
    ) -> int:
        """
        Przydziela dostępnych ratowników do incydentu z poszanowaniem polityki grup (PatrolPolicy).
        Zwraca liczbę nowo zadysponowanych ratowników.
        """
        if not available or needed <= 0:
            return 0

        # Tryb klasyczny (1-osobowy, pełna kompatybilność wsteczna)
        if not self.patrol_policy.is_group_mode:
            available.sort(key=lambda r: self._estimate_rescuer_eta(r, incident.target_node))
            to_dispatch = available[:needed]
            for rescuer in to_dispatch:
                self._dispatch_rescuer(rescuer, incident)
            return len(to_dispatch)

        min_unit = 1 if self.patrol_policy.allow_solo_departure else self.patrol_policy.min_patrol_size
        remaining_pool = list(available)
        dispatched_total = 0

        # 1. Formowanie spójnych grup z tych samych baz / punktów w terenie
        while needed > 0 and remaining_pool:
            clusters: Dict[Tuple[Any, Any], List[Rescuer]] = defaultdict(list)
            for r in remaining_pool:
                clusters[self._location_key(r)].append(r)

            # A. Szukamy jednej lokalizacji mogącej wystawić pełny wymagany zespół (needed)
            full_candidates: List[Tuple[float, List[Rescuer]]] = []
            for cluster in clusters.values():
                if len(cluster) >= needed and needed >= min_unit:
                    ordered = sorted(cluster, key=lambda r: self._estimate_rescuer_eta(r, incident.target_node))
                    chosen = ordered[:needed]
                    full_candidates.append((self._estimate_group_eta(chosen, incident.target_node), chosen))

            if full_candidates:
                full_candidates.sort(key=lambda item: item[0])
                best_group = full_candidates[0][1]
                self._form_and_dispatch_group(best_group, incident)
                for r in best_group:
                    remaining_pool.remove(r)
                dispatched_total += len(best_group)
                needed -= len(best_group)
                break

            # B. Szukamy bezpiecznych podgrup o rozmiarze >= min_unit z pojedynczych baz (np. 2+2 dla noszy 4-os.)
            sub_candidates: List[Tuple[float, List[Rescuer]]] = []
            for cluster in clusters.values():
                c = len(cluster)
                if c < min_unit:
                    continue
                if c >= needed:
                    take = needed
                elif (needed - c) >= min_unit:
                    take = c
                elif (needed - min_unit) >= min_unit:
                    take = min(c, needed - min_unit)
                else:
                    take = c

                if take < min_unit:
                    continue

                ordered = sorted(cluster, key=lambda r: self._estimate_rescuer_eta(r, incident.target_node))
                chosen = ordered[:take]
                sub_candidates.append((self._estimate_group_eta(chosen, incident.target_node), chosen))

            if sub_candidates:
                sub_candidates.sort(key=lambda item: item[0])
                best_sub = sub_candidates[0][1]
                self._form_and_dispatch_group(best_sub, incident)
                for r in best_sub:
                    remaining_pool.remove(r)
                dispatched_total += len(best_sub)
                needed -= len(best_sub)
                continue

            # C. Brak jednej bazy z >= min_unit ratownikami
            if self.patrol_policy.allow_solo_departure:
                remaining_pool.sort(key=lambda r: self._estimate_rescuer_eta(r, incident.target_node))
                fallback = remaining_pool[:needed]
                for rescuer in fallback:
                    self._dispatch_rescuer(rescuer, incident)
                dispatched_total += len(fallback)
                needed -= len(fallback)
            # Przy zakazie wyjść solo (allow_solo_departure=False) NIE wysyłamy samotnego ratownika!
            break

        return dispatched_total

    def handle_incident(self, incident: Incident) -> None:
        """Główna metoda wywoływana, gdy wpływa nowe zgłoszenie."""
        eff_required = self.patrol_policy.effective_required_rescuers(incident)
        if eff_required > incident.required_rescuers:
            incident.required_rescuers = eff_required

        incident.init_events(self.env)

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

        if available:
            self._dispatch_available_to_incident(available, incident, needed)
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
                self.pending_incidents.sort(key=lambda inc: int(inc.priority), reverse=True)
        else:
            if incident in self.pending_incidents:
                self.pending_incidents.remove(incident)

    def _find_fastest_rescuer(self, candidates: List[Rescuer], target_node) -> Rescuer:
        return min(
            candidates,
            key=lambda r: self._estimate_rescuer_eta(r, target_node)
        )

    def _dispatch_rescuer(
        self,
        rescuer: Rescuer,
        incident: Incident,
        mobilization_delay: Optional[float] = None,
    ):
        if rescuer.state == RescuerState.RETURNING and rescuer.process and rescuer.process.is_alive:
            rescuer.process.interrupt(f"Przekierowanie z powrotu do {incident.incident_id}")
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
        preemptible_states = {RescuerState.EN_ROUTE, RescuerState.MOBILIZING, RescuerState.SEARCHING}
        candidates = [
            r for r in self.rescuers
            if r.state in preemptible_states
            and r.current_incident is not None
            and r.current_incident != critical_incident
            and r.current_incident.priority < critical_incident.priority
            and r.agent_id not in critical_incident.assigned_rescuers
        ]
        if not candidates:
            return 0

        # Tryb grupowy z zakazem rozrywania par BHP
        if not self.patrol_policy.allow_solo_departure and self.patrol_policy.min_patrol_size > 1:
            min_size = self.patrol_policy.min_patrol_size
            grouped_units: Dict[Any, List[Rescuer]] = {}
            for r in candidates:
                unit_key = r.patrol_group.group_id if r.patrol_group is not None else f"SOLO_{r.agent_id}"
                grouped_units.setdefault(unit_key, []).append(r)

            valid_units = [u for u in grouped_units.values() if len(u) >= min_size]
            if not valid_units:
                return 0

            # Wybieramy najniższy priorytet porzucanej akcji, a w razie remisu najkrótsze ETA grupy
            victim_unit = min(
                valid_units,
                key=lambda unit: (
                    int(unit[0].current_incident.priority),
                    self._estimate_group_eta(unit, critical_incident.target_node),
                ),
            )

            # Jeśli grupa jest wystarczająco duża (np. 4-osobowa, potrzeba 2), odłączamy bezpieczną podgrupę;
            # w przeciwnym razie przekierowujemy całą grupę atomowo, aby nikt nie został sam!
            if needed >= min_size and (len(victim_unit) - needed) >= min_size:
                to_redirect = victim_unit[:needed]
            else:
                to_redirect = list(victim_unit)

            old_incident = to_redirect[0].current_incident
            self._log(
                f"[{self.env.now:.1f} min] [TRIAGE PREEMPTION] Wywłaszczenie patrolu "
                f"({', '.join(r.agent_id for r in to_redirect)})! "
                f"Porzuca {old_incident.incident_id} ({old_incident.priority.name}) "
                f"-> Przekierowany do {critical_incident.incident_id} ({critical_incident.priority.name})!"
            )

            for r in to_redirect:
                if r.patrol_group is not None:
                    r.patrol_group.remove_member(r)
                if r.agent_id in old_incident.assigned_rescuers:
                    old_incident.assigned_rescuers.remove(r.agent_id)
                if old_incident.stretcher_holder == r.agent_id:
                    old_incident.stretcher_holder = None
                if old_incident.aed_holder == r.agent_id:
                    old_incident.aed_holder = None

            if old_incident not in self.pending_incidents and not old_incident.is_resolved:
                self.pending_incidents.append(old_incident)
                self.pending_incidents.sort(key=lambda inc: int(inc.priority), reverse=True)

            new_group = PatrolGroup(
                group_id=self._next_group_id(),
                members=list(to_redirect),
                incident_id=critical_incident.incident_id,
                origin_base_node=to_redirect[0].current_node,
                sync_speed=self.patrol_policy.sync_group_speed,
            )
            new_group.attach_to_members()

            redirected = 0
            for r in to_redirect:
                if r.process and r.process.is_alive:
                    r.process.interrupt(f"Triage: {critical_incident.incident_id}")
                    r.assign_incident(critical_incident)
                    redirected += 1
            return redirected

        # Tryb jednoosobowy (legacy / allow_solo_departure=True)
        victim_rescuer = min(
            candidates,
            key=lambda r: (
                int(r.current_incident.priority),
                self._estimate_rescuer_eta(r, critical_incident.target_node),
            ),
        )
        old_incident = victim_rescuer.current_incident
        self._log(
            f"[{self.env.now:.1f} min] [TRIAGE PREEMPTION] Wywłaszczenie {victim_rescuer.agent_id}! "
            f"Porzuca {old_incident.incident_id} ({old_incident.priority.name}) "
            f"-> Przekierowany do {critical_incident.incident_id} ({critical_incident.priority.name})!"
        )

        if victim_rescuer.patrol_group is not None:
            victim_rescuer.patrol_group.remove_member(victim_rescuer)
        if victim_rescuer.agent_id in old_incident.assigned_rescuers:
            old_incident.assigned_rescuers.remove(victim_rescuer.agent_id)
        if old_incident.stretcher_holder == victim_rescuer.agent_id:
            old_incident.stretcher_holder = None
        if old_incident.aed_holder == victim_rescuer.agent_id:
            old_incident.aed_holder = None

        if old_incident not in self.pending_incidents and not old_incident.is_resolved:
            self.pending_incidents.append(old_incident)
            self.pending_incidents.sort(key=lambda inc: int(inc.priority), reverse=True)
        if victim_rescuer.process and victim_rescuer.process.is_alive:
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

        # Sortujemy kolejkę po priorytecie (najważniejsze pierwsze)
        self.pending_incidents.sort(key=lambda inc: int(inc.priority), reverse=True)

        if not self.patrol_policy.is_group_mode:
            for incident in list(self.pending_incidents):
                if rescuer.agent_id in incident.assigned_rescuers:
                    continue

                needed = incident.required_rescuers - len(incident.assigned_rescuers)
                if needed > 0:
                    self._log(
                        f"[{self.env.now:.1f} min] [DYSPOZYTOR] Ratownik {rescuer.agent_id} pobiera z kolejki "
                        f"zgłoszenie {incident.incident_id} ({incident.priority.name}) "
                        f"[{len(incident.assigned_rescuers) + 1}/{incident.required_rescuers} ratowników]!"
                    )
                    self._dispatch_rescuer(rescuer, incident)

                    if len(incident.assigned_rescuers) >= incident.required_rescuers:
                        self.pending_incidents.remove(incident)
                    return True
            return False

        # Tryb grupowy: kompletujemy pełne grupy ze wszystkich dostępnych teraz ratowników
        for incident in list(self.pending_incidents):
            needed = incident.required_rescuers - len(incident.assigned_rescuers)
            if needed <= 0:
                if incident in self.pending_incidents:
                    self.pending_incidents.remove(incident)
                continue

            available = [
                r for r in self.rescuers
                if (
                    r is rescuer
                    or (r.state in (RescuerState.IDLE, RescuerState.RETURNING) and r.current_incident is None)
                )
                and r.agent_id not in incident.assigned_rescuers
            ]

            dispatched = self._dispatch_available_to_incident(available, incident, needed)
            if dispatched > 0:
                if len(incident.assigned_rescuers) >= incident.required_rescuers and incident in self.pending_incidents:
                    self.pending_incidents.remove(incident)
                if rescuer.current_incident is not None:
                    return True

        return rescuer.current_incident is not None

    # ------------------------------------------------------------------
    # Szablony metod walidacji energii, sprzętu i rotacji zmian (Fazy 3–5)
    # ------------------------------------------------------------------

    def get_operating_bases(self) -> List["RescueBase"]:
        """
        Zwraca unikalną listę **działających (`base.is_active == True`)** obiektów `RescueBase`
        w bieżącym scenariuszu (wykorzystywana m.in. przez `EvacuationPolicy.build_evacuation_plan`).
        """
        raise NotImplementedError("Szablon metody get_operating_bases do implementacji w Fazie 3/4.")

    def _evaluate_candidate_clusters(
        self,
        available: List[Rescuer],
        incident: Incident,
    ) -> List[Tuple[List[Rescuer], "EligibilityVerdict"]]:
        """Grupuje wolnych ratowników wg lokalizacji i ocenia każdy zespół przez `DispatchEligibilityEvaluator`."""
        raise NotImplementedError("Szablon metody _evaluate_candidate_clusters do implementacji w Fazie 3.")

    def _dispatch_first_responder_and_equipment_team(
        self,
        trail_unit: List[Rescuer],
        equipped_base_unit: List[Rescuer],
        incident: Incident,
    ) -> int:
        """
        Wysyła równolegle szybki patrol ze szlaku jako `FIRST_RESPONDER` (stabilizacja/RKO)
        oraz zespół ze stacji posiadającej brakujące AED/nosze jako `EQUIPMENT_SUPPORT`.
        """
        raise NotImplementedError("Szablon metody _dispatch_first_responder_and_equipment_team do implementacji w Fazie 3.")

    def request_search_shift_handover(
        self,
        incident: Incident,
        departing_group: PatrolGroup,
    ) -> None:
        """
        Obsługuje zgłoszenie podmiany zmiany (*shift handover*), gdy patrol w `SEARCHING`
        osiąga granicę bezpiecznej rezerwy energetycznej na powrót do bazy.
        """
        raise NotImplementedError("Szablon metody request_search_shift_handover do implementacji w Fazie 5.")

