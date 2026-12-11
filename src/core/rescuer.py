import enum
from typing import TYPE_CHECKING, Union, Any, Generator, Optional

import simpy
from simpy import Timeout

from src.core.incident import Incident, Priority
from src.routing.routing_interface import AbstractRoutingService

if TYPE_CHECKING:
    from src.core.base import RescueBase
    from src.core.energy.energy_interface import AbstractRescuerEnergyTracker
    from src.core.evacuation.evacuation_interface import AbstractEvacuationPolicy
    from src.core.mobility.quad_interface import AbstractQuadMobilityController
    from src.core.patrol import PatrolGroup


class RescuerState(enum.Enum):
    IDLE = "IDLE" #czeka w bazie na wezwanie
    MOBILIZING = "MOBILIZING" #ubieranie sie itd
    EN_ROUTE = "EN_ROUTE" #idzie szlakiem do wypadku
    ON_SCENE = "ON_SCENE" #udziela pomocy
    EVACUATING = "EVACUATING" #transportuje poszkodowanego do bazy przekazania PRM
    RETURNING = "RETURNING" #wraca z akcji bez poszkodowanego
    SEARCHING = "SEARCHING" #jest w trakcie poszukiwan WiSAR

class Rescuer:
    def __init__(
        self,
        env: simpy.Environment,
        agent_id: str,
        base_node: Optional[Union[int, str]] = None,
        routing_service: Optional[AbstractRoutingService] = None,
        speed_factor: float = 1.0,
        is_volunteer: bool = False,
        base: Optional["RescueBase"] = None,
        quad_speed_factor: float = 2.6,
        verbose: bool = True,
        foot_speed_factor: Optional[float] = None,
        has_permanent_quad: bool = False,
        energy_tracker: Optional["AbstractRescuerEnergyTracker"] = None,
        quad_controller: Optional["AbstractQuadMobilityController"] = None,
        evacuation_policy: Optional["AbstractEvacuationPolicy"] = None,
    ):
        if routing_service is None:
            raise ValueError("Wymagane jest przekazanie routing_service do obiektu Rescuer.")
        resolved_base_node = base_node if base_node is not None else (
            base.node_id if (base is not None and base.node_id is not None) else (base.base_id if base is not None else None)
        )
        if resolved_base_node is None:
            raise ValueError("Wymagane jest podanie base_node lub obiektu RescueBase.")

        self.env = env
        self.agent_id = agent_id
        self.base: Optional["RescueBase"] = base
        self.base_node = resolved_base_node
        self.current_node = resolved_base_node
        self.routing_service = routing_service
        self.speed_factor = speed_factor
        self.foot_speed_factor: float = (
            float(foot_speed_factor) if foot_speed_factor is not None else float(speed_factor)
        )
        self.quad_speed_factor = quad_speed_factor
        self.has_permanent_quad: bool = bool(has_permanent_quad)
        self.is_volunteer = is_volunteer
        self.disable_quads: bool = False
        self._using_base_quad: bool = False
        self._carrying_stretcher: bool = False
        self._carrying_aed: bool = False
        self.energy_tracker: Optional["AbstractRescuerEnergyTracker"] = energy_tracker
        self._solo_quad_controller: Optional["AbstractQuadMobilityController"] = quad_controller
        self.evacuation_policy: Optional["AbstractEvacuationPolicy"] = evacuation_policy

        self.state: RescuerState = RescuerState.IDLE
        self.current_incident: Incident | None = None
        self.patrol_group: Optional["PatrolGroup"] = None
        self.process: simpy.Process | None = None
        # Pozycja pośrednia na krawędzi (u, v, ułamek_postępu_od_u_do_v) po przerwaniu marszu
        self._mid_edge: tuple[Any, Any, float] | None = None
        self._remaining_mobilization: float = 0.0
        self._forced_mobilization_delay: Optional[float] = None
        self._needs_mobilization: bool = False

        self.dispatcher: Any = None
        self.verbose: bool = bool(verbose)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    @property
    def active_quad_controller(self) -> Optional["AbstractQuadMobilityController"]:
        """
        Jedno źródło prawdy o stanie quada: zwraca współdzielony kontroler `patrol_group.quad_controller`,
        gdy ratownik działa w grupie, lub jego indywidualny kontroler `_solo_quad_controller` w trybie solo.
        """
        if self.patrol_group is not None and self.patrol_group.quad_controller is not None:
            return self.patrol_group.quad_controller
        return self._solo_quad_controller

    @property
    def is_using_quad(self) -> bool:
        """
        Czy ratownik porusza się obecnie na quadzie (jedno źródło prawdy: współdzielony
        `active_quad_controller.is_mounted`, z fallbackiem dla trybu bez wstrzykniętego kontrolera).
        """
        if self.disable_quads:
            return False
        controller = self.active_quad_controller
        if controller is not None:
            return controller.is_mounted
        return self._using_base_quad or self.has_permanent_quad or (self.speed_factor >= self.quad_speed_factor - 1e-6)

    @property
    def has_stretcher(self) -> bool:
        """Czy ratownik pobrał z bazy nosze alpejskie na bieżący wyjazd."""
        return self._carrying_stretcher

    @property
    def has_aed(self) -> bool:
        """Czy ratownik pobrał z bazy defibrylator AED na bieżący wyjazd."""
        return self._carrying_aed

    @property
    def effective_speed_factor(self) -> float:
        """
        Bieżący mnożnik prędkości uwzględniający:
        - ewentualną jazdę na quadzie (gdy quady nie są wyłączone),
        - zsynchronizowane tempo marszu zwartej grupy ratowniczej (`PatrolGroup`),
        - prędkość pieszą `foot_speed_factor` po zsiadaniu z quada.
        """
        if not self.disable_quads and self.is_using_quad:
            return max(self.foot_speed_factor, self.quad_speed_factor)
        if self.patrol_group is not None and self.patrol_group.sync_speed:
            return self.patrol_group.group_speed_factor
        return self.foot_speed_factor

    def _checkout_base_equipment(self, incident: Incident) -> None:
        """
        Pobiera sprzęt z garażu i magazynu bazy przy wyruszeniu ratownika do zdarzenia:
        - quada (jeśli dostępny i cel osiągalny po krawędziach quad_accessible),
        - nosze alpejskie (dla wypadków wieloratowniczych / HIGH),
        - defibrylator AED (dla stanów krytycznych CRITICAL).
        """
        if (
            self.base is None
            or self.current_node != self.base_node
            or self._mid_edge is not None
        ):
            return

        if (
            not self.disable_quads
            and not self.is_using_quad
            and incident.target_node != self.current_node
            and self.routing_service.is_quad_accessible(self.current_node, incident.target_node)
            and self.base.checkout_quad()
        ):
            self._using_base_quad = True
            self._log(
                f"[{self.env.now:.1f} min] {self.agent_id}: Pobiera quada z garażu bazy {self.base.name} "
                f"(pozostało: {self.base.available_quads})."
            )

        needs_stretcher = incident.required_rescuers >= 2 or incident.priority == Priority.HIGH
        if (
            needs_stretcher
            and not self._carrying_stretcher
            and incident.stretcher_holder is None
            and self.base.checkout_stretcher()
        ):
            self._carrying_stretcher = True
            incident.stretcher_holder = self.agent_id
            self._log(
                f"[{self.env.now:.1f} min] {self.agent_id}: Pobiera nosze alpejskie z magazynu bazy {self.base.name} "
                f"(pozostało: {self.base.available_stretchers})."
            )

        needs_aed = incident.priority == Priority.CRITICAL
        if (
            needs_aed
            and not self._carrying_aed
            and incident.aed_holder is None
            and self.base.checkout_aed()
        ):
            self._carrying_aed = True
            incident.aed_holder = self.agent_id
            self._log(
                f"[{self.env.now:.1f} min] {self.agent_id}: Pobiera defibrylator AED z magazynu bazy {self.base.name} "
                f"(pozostało: {self.base.available_aed})."
            )

    def _return_base_equipment(self) -> None:
        """Zwraca pobrany sprzęt (quad, nosze, AED) do garażu/magazynu bazy macierzystej."""
        if self.base is None:
            return
        if self._using_base_quad:
            self.base.return_quad()
            self._using_base_quad = False
        if self._carrying_stretcher:
            self.base.return_stretcher()
            self._carrying_stretcher = False
        if self._carrying_aed:
            self.base.return_aed()
            self._carrying_aed = False

    def _safe_reverse_edge_time(self, u: Any, v: Any, forward_time: float, speed: Optional[float] = None) -> float:
        """Zwraca czas przejścia krawędzi powrotnej (v -> u) lub przybliżenie czasem przednim."""
        eff_speed = self.effective_speed_factor if speed is None else speed
        try:
            return self.routing_service.get_edge_travel_time(
                v, u, speed_factor=eff_speed, is_quad=self.is_using_quad
            )
        except (KeyError, ValueError):
            return forward_time

    def estimate_eta(
        self,
        destination: Any,
        speed_override: Optional[float] = None,
        extra_mob_delay: float = 0.0,
    ) -> float:
        """
        Szacuje rzeczywisty czas dotarcia (ETA) ratownika do zadanego węzła z uwzględnieniem:
        - ewentualnego położenia pomiędzy węzłami (po wcześniejszym przerwaniu marszu),
        - czasu mobilizacji ochotnika (lub zbiórki grupy w bazie),
        - dostępnego wolnego quada w garażu bazy macierzystej (jeśli quady są włączone).
        """
        mob_delay = float(extra_mob_delay)
        if self.state == RescuerState.MOBILIZING:
            mob_delay = max(mob_delay, self._remaining_mobilization)
        elif self.is_volunteer and self.state == RescuerState.IDLE and self.current_node == self.base_node:
            mob_delay = max(mob_delay, 5.0)

        can_take_garage_quad = (
            not self.disable_quads
            and speed_override is None
            and self.state == RescuerState.IDLE
            and self.current_node == self.base_node
            and self._mid_edge is None
            and self.base is not None
            and self.base.available_quads > 0
            and destination != self.current_node
            and self.routing_service.is_quad_accessible(self.current_node, destination)
        )
        if speed_override is not None:
            est_speed = float(speed_override)
            est_quad = False
        else:
            est_speed = (
                max(self.speed_factor, self.quad_speed_factor)
                if can_take_garage_quad
                else self.effective_speed_factor
            )
            est_quad = can_take_garage_quad or self.is_using_quad

        if self._mid_edge is None:
            return mob_delay + self.routing_service.get_travel_time(
                self.current_node, destination, speed_factor=est_speed, is_quad=est_quad
            )

        u, v, frac = self._mid_edge
        t_uv = self.routing_service.get_edge_travel_time(u, v, speed_factor=est_speed, is_quad=est_quad)
        t_vu = self._safe_reverse_edge_time(u, v, t_uv, speed=est_speed)

        via_v = (1.0 - frac) * t_uv + self.routing_service.get_travel_time(
            v, destination, speed_factor=est_speed, is_quad=est_quad
        )
        via_u = frac * t_vu + self.routing_service.get_travel_time(
            u, destination, speed_factor=est_speed, is_quad=est_quad
        )
        return mob_delay + min(via_v, via_u)

    def assign_incident(
        self,
        incident: Incident,
        mobilization_delay: Optional[float] = None,
    ) -> simpy.Process:
        """
        Przypisanie incydentu ratownikowi (opcjonalnie ze zsynchronizowanym czasem zbiórki grupy w bazie).
        """
        self.current_incident = incident
        if self.agent_id not in incident.assigned_rescuers:
            incident.assigned_rescuers.append(self.agent_id)

        if self.state == RescuerState.IDLE and self.current_node == self.base_node and self._mid_edge is None:
            self._needs_mobilization = True
            if mobilization_delay is not None:
                self._forced_mobilization_delay = float(mobilization_delay)

        if self.process is None or not self.process.is_alive:
            self.process = self.env.process(self._mission_lifecycle())
        return self.process

    def _resolve_mid_edge(self, destination: Any) -> Generator[Timeout, Any, bool]:
        """
        Dokończenie lub zawrócenie z częściowo pokonanej krawędzi (brak teleportacji przy Interrupt).
        """
        if self._mid_edge is None:
            return True

        u, v, frac = self._mid_edge
        eff_speed = self.effective_speed_factor
        quad_flag = self.is_using_quad
        t_uv = self.routing_service.get_edge_travel_time(u, v, speed_factor=eff_speed, is_quad=quad_flag)
        t_vu = self._safe_reverse_edge_time(u, v, t_uv, speed=eff_speed)

        via_v = (1.0 - frac) * t_uv + self.routing_service.get_travel_time(
            v, destination, speed_factor=eff_speed, is_quad=quad_flag
        )
        via_u = frac * t_vu + self.routing_service.get_travel_time(
            u, destination, speed_factor=eff_speed, is_quad=quad_flag
        )

        if via_v <= via_u:
            rem_time = max(0.0, (1.0 - frac) * t_uv)
            t0 = self.env.now
            try:
                if rem_time > 0.0:
                    yield self.env.timeout(rem_time)
                self.current_node = v
                self._mid_edge = None
                return True
            except simpy.Interrupt as inter:
                dt = self.env.now - t0
                new_frac = min(1.0, frac + (dt / t_uv if t_uv > 0 else 1.0))
                if new_frac >= 1.0 - 1e-9:
                    self.current_node = v
                    self._mid_edge = None
                else:
                    self._mid_edge = (u, v, new_frac)
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
                return False
        else:
            rem_time = max(0.0, frac * t_vu)
            t0 = self.env.now
            try:
                if rem_time > 0.0:
                    yield self.env.timeout(rem_time)
                self.current_node = u
                self._mid_edge = None
                return True
            except simpy.Interrupt as inter:
                dt = self.env.now - t0
                new_frac = max(0.0, frac - (dt / t_vu if t_vu > 0 else 1.0))
                if new_frac <= 1e-9:
                    self.current_node = u
                    self._mid_edge = None
                else:
                    self._mid_edge = (u, v, new_frac)
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
                return False

    def _travel_to(self, destination) -> Generator[Timeout, Any, bool]:
        """
        Pokonuje trasę do węzła docelowego z dokładnym zachowaniem pozycji na krawędziach
        w przypadku przerwania (simpy.Interrupt).
        """
        if self._mid_edge is not None:
            resolved = yield from self._resolve_mid_edge(destination)
            if not resolved:
                return False

        eff_speed = self.effective_speed_factor
        quad_flag = self.is_using_quad
        path = self.routing_service.get_path(
            self.current_node, destination, speed_factor=eff_speed, is_quad=quad_flag
        )
        if len(path) <= 1:
            return True
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            t_edge = self.routing_service.get_edge_travel_time(
                u, v, speed_factor=eff_speed, is_quad=quad_flag
            )
            t0 = self.env.now
            try:
                yield self.env.timeout(t_edge)
                self.current_node = v
                self._mid_edge = None
            except simpy.Interrupt as inter:
                dt = self.env.now - t0
                frac = min(1.0, max(0.0, dt / t_edge)) if t_edge > 0 else 1.0
                if frac >= 1.0 - 1e-9:
                    self.current_node = v
                    self._mid_edge = None
                elif frac <= 1e-9:
                    self.current_node = u
                    self._mid_edge = None
                else:
                    self.current_node = u
                    self._mid_edge = (u, v, frac)
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
                return False
        return True

    def _mission_lifecycle(self):
        """
        Cykl życia pojedynczej misji ratunkowej w czasie SimPy.
        """
        # 1. Pętla wyjść i powrotów do bazy
        while True:
            # Mobilizacja ochotnika lub wspólna zbiórka patrolu w bazie (odporna na przerwania Triage)
            if (
                self.current_incident is not None
                and self._needs_mobilization
                and self.current_node == self.base_node
                and self._mid_edge is None
            ):
                self._needs_mobilization = False
                mob_delay = (
                    self._forced_mobilization_delay
                    if self._forced_mobilization_delay is not None
                    else (5.0 if self.is_volunteer else 0.0)
                )
                self._forced_mobilization_delay = None
                if mob_delay > 1e-9:
                    self.state = RescuerState.MOBILIZING
                    self._remaining_mobilization = mob_delay
                    if self.is_volunteer:
                        self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Wezwanie ochotnika. Mobilizacja ({mob_delay:.1f} min)...")
                    else:
                        self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Zbiórka zespołu w bazie ({mob_delay:.1f} min)...")
                    while self._remaining_mobilization > 1e-9:
                        t0 = self.env.now
                        try:
                            yield self.env.timeout(self._remaining_mobilization)
                            self._remaining_mobilization = 0.0
                        except simpy.Interrupt as inter:
                            elapsed = self.env.now - t0
                            self._remaining_mobilization = max(0.0, self._remaining_mobilization - elapsed)
                            self._log(
                                f"[{self.env.now:.1f} min] {self.agent_id}: Przekierowanie w trakcie mobilizacji! ({inter.cause})"
                            )
                            if self.current_incident is None:
                                break

            # Jeśli ratownik rusza z bazy -> pobiera wymagany sprzęt z garażu/magazynu stacji
            if self.current_incident is not None:
                self._checkout_base_equipment(self.current_incident)

            # Pętla obsługi incydentu (lub kolejnych incydentów z rzędu)
            while self.current_incident is not None:
                incident = self.current_incident
                # 2. EN_ROUTE: Marsz do poszkodowanego
                self.state = RescuerState.EN_ROUTE
                self._log(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Wyrusza do wypadku {incident.incident_id} (węzeł {incident.target_node})...")
                reached_target = yield from self._travel_to(incident.target_node)
                if not reached_target:
                    # Marsz przerwany przez dyspozytora (np. Triage) -> sprawdzamy nowy cel
                    continue
                # 3. ON_SCENE: Rejestracja dotarcia i zbiórka zespołu (simpy.AllOf)
                self.state = RescuerState.ON_SCENE
                incident.register_arrival(self.env, self.agent_id)
                arrived = len(incident._rescuer_arrival_map)
                self._log(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Dotarł na miejsce wypadku {incident.incident_id} [{arrived}/{incident.required_rescuers} ratowników].")
                # Czekamy na resztę zespołu (dla 1 ratownika przechodzi od razu):
                yield incident.get_team_assembly_condition(self.env)
                # Działania medyczne / pakowanie do noszy:
                self._log(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Rozpoczyna działania ratownicze ({incident.rescue_duration} min)...")
                yield self.env.timeout(incident.rescue_duration)
                incident.is_resolved = True
                if incident.resolved_time is None:
                    incident.resolved_time = self.env.now
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Zakończył akcję ratunkową {incident.incident_id}!")
                self.current_incident = None
                # Sprawdzamy, czy dyspozytor ma kolejne zgłoszenie w kolejce:
                if self.dispatcher and self.dispatcher.notify_rescuer_available(self):
                    continue  # Idzie od razu do nowego wypadku!
            # 4. RETURNING: Brak zadań w kolejce -> powrót do bazy
            if self.current_node != self.base_node or self._mid_edge is not None:
                self.state = RescuerState.RETURNING
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Wraca do bazy {self.base_node}...")
                reached_base = yield from self._travel_to(self.base_node)
                if not reached_base:
                    # Jeśli dotarł do bazy dokładnie w chwili przerwania, oddaje stary sprzęt przed nowym wyjazdem
                    if self.current_node == self.base_node and self._mid_edge is None:
                        self._return_base_equipment()
                    # Jeśli w drodze powrotnej dostał wezwanie -> wraca do pętli wypadku
                    if self.current_incident is not None:
                        continue
            # 5. IDLE: Ratownik z powrotem w bazie (zwrot sprzętu i rozwiązanie patrolu)
            self._return_base_equipment()
            if self.patrol_group is not None:
                self.patrol_group.remove_member(self)
            self.state = RescuerState.IDLE
            self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Jest w bazie. Status: IDLE (gotowy do kolejnych wezwań).")
            # Jeśli coś wpadło do kolejki w ostatniej chwili:
            if self.dispatcher and self.dispatcher.notify_rescuer_available(self):
                continue
            # Jeśli baza osiągnięta i brak zadań -> proces kończy bieg
            break

    # ------------------------------------------------------------------
    # Szablony metod fazowych docelowego cyklu życia (Fazy 2–5 wg SOLID)
    # ------------------------------------------------------------------

    def _execute_on_scene_phase(self, incident: Incident) -> Generator[simpy.Event, Any, bool]:
        """
        Realizuje działania medyczne Trybu A na miejscu wypadku (`ON_SCENE`): oczekiwanie na sprzęt
        (`equipment_ready_event` dla `FIRST_RESPONDER`), zbiórkę zespołu, wydatek energii pracy i oznaczenie `is_resolved`.
        """
        raise NotImplementedError("Szablon metody _execute_on_scene_phase do implementacji w Fazie 3/4.")

    def _execute_search_phase(self, incident: Incident) -> Generator[simpy.Event, Any, bool]:
        """
        Realizuje fazę `RescuerState.SEARCHING` (Tryb B WiSAR) po dotarciu do LKP:
        koordynacja Lider–Skrzydłowi, dobór taktyki pod kategorię `LostPerson`, detekcja i *shift handover*.
        """
        raise NotImplementedError("Szablon metody _execute_search_phase do implementacji w Fazie 5.")

    def _execute_evacuation_phase(self, incident: Incident) -> Generator[Timeout, Any, bool]:
        """
        Realizuje nieprzerywalną fazę `RescuerState.EVACUATING` (`STRETCHER` lub `ASSISTED_WALK`)
        do najbliższej działającej bazy z dojazdem karetki (`has_ambulance_access == True`).
        """
        raise NotImplementedError("Szablon metody _execute_evacuation_phase do implementacji w Fazie 4.")

    def _execute_return_phase(self) -> Generator[Timeout, Any, bool]:
        """
        Realizuje fazę powrotu `RescuerState.RETURNING` do macierzystej stacji `base_node`
        (wraz z odbiorem ewentualnego zaparkowanego quada z `parked_at_node`).
        """
        raise NotImplementedError("Szablon metody _execute_return_phase do implementacji w Fazie 2/4.")
