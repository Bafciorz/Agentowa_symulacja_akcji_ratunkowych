import enum
from typing import Union, Any, Generator

import simpy
from simpy import Timeout

from src.core.incident import Incident
from src.routing.routing_interface import AbstractRoutingService


class RescuerState(enum.Enum):
    IDLE = "IDLE" #czeka w bazie na wezwanie
    MOBILIZING = "MOBILIZING" #ubieranie sie itd
    EN_ROUTE = "EN_ROUTE" #idzie szlakiem do wypadku
    ON_SCENE = "ON_SCENE" #udziela pomocy
    RETURNING = "RETURNING" #wraca z akcji
    SEARCHING = "SEARCHING" #jest w trakcie poszukiwan

class Rescuer:
    def __init__(
        self,
        env: simpy.Environment,
        agent_id: str,
        base_node: Union[int, str],
        routing_service: AbstractRoutingService,
        speed_factor: float = 1.0,
        is_volunteer: bool = False
    ):
        self.env = env
        self.agent_id = agent_id
        self.base_node = base_node
        self.current_node = base_node
        self.routing_service = routing_service
        self.speed_factor = speed_factor
        self.is_volunteer = is_volunteer

        self.state: RescuerState = RescuerState.IDLE
        self.current_incident: Incident | None = None
        self.process: simpy.Process | None = None
        # Pozycja pośrednia na krawędzi (u, v, ułamek_postępu_od_u_do_v) po przerwaniu marszu
        self._mid_edge: tuple[Any, Any, float] | None = None
        self._remaining_mobilization: float = 0.0

        self.dispatcher: Any = None

    def _safe_reverse_edge_time(self, u: Any, v: Any, forward_time: float) -> float:
        """Zwraca czas przejścia krawędzi powrotnej (v -> u) lub przybliżenie czasem przednim."""
        try:
            return self.routing_service.get_edge_travel_time(v, u, speed_factor=self.speed_factor)
        except (KeyError, ValueError):
            return forward_time

    def estimate_eta(self, destination: Any) -> float:
        """
        Szacuje rzeczywisty czas dotarcia (ETA) ratownika do zadanego węzła z uwzględnieniem:
        - ewentualnego położenia pomiędzy węzłami (po wcześniejszym przerwaniu marszu),
        - czasu mobilizacji ochotnika.
        """
        mob_delay = 0.0
        if self.state == RescuerState.MOBILIZING:
            mob_delay = self._remaining_mobilization
        elif self.is_volunteer and self.state == RescuerState.IDLE and self.current_node == self.base_node:
            mob_delay = 5.0

        if self._mid_edge is None:
            return mob_delay + self.routing_service.get_travel_time(
                self.current_node, destination, speed_factor=self.speed_factor
            )

        u, v, frac = self._mid_edge
        t_uv = self.routing_service.get_edge_travel_time(u, v, speed_factor=self.speed_factor)
        t_vu = self._safe_reverse_edge_time(u, v, t_uv)

        via_v = (1.0 - frac) * t_uv + self.routing_service.get_travel_time(
            v, destination, speed_factor=self.speed_factor
        )
        via_u = frac * t_vu + self.routing_service.get_travel_time(
            u, destination, speed_factor=self.speed_factor
        )
        return mob_delay + min(via_v, via_u)

    def assign_incident (self, incident: Incident) -> simpy.Process:
        """
        przypisanie incydentu
        :param incident:
        :return: simpy.Process
        """
        self.current_incident = incident
        if self.agent_id not in incident.assigned_rescuers:
            incident.assigned_rescuers.append(self.agent_id)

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
        t_uv = self.routing_service.get_edge_travel_time(u, v, speed_factor=self.speed_factor)
        t_vu = self._safe_reverse_edge_time(u, v, t_uv)

        via_v = (1.0 - frac) * t_uv + self.routing_service.get_travel_time(
            v, destination, speed_factor=self.speed_factor
        )
        via_u = frac * t_vu + self.routing_service.get_travel_time(
            u, destination, speed_factor=self.speed_factor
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
                print(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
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
                print(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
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

        path = self.routing_service.get_path(self.current_node, destination, speed_factor=self.speed_factor)
        if len(path) <= 1:
            return True
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            t_edge = self.routing_service.get_edge_travel_time(u, v, speed_factor=self.speed_factor)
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
                print(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
                return False
        return True

    def _mission_lifecycle(self):
        """
        Cykl życia pojedynczej misji ratunkowej w czasie SimPy.
        """
        # 1. MOBILIZACJA: jeśli to ochotnik wzywany z bazy/domu (odporna na przerwania Triage)
        if self.is_volunteer and self.current_node == self.base_node and self._mid_edge is None:
            self.state = RescuerState.MOBILIZING
            self._remaining_mobilization = 5.0
            print(f"[{self.env.now:.1f} min] {self.agent_id}: Wezwanie ochotnika. Mobilizacja (5 min)...")
            while self._remaining_mobilization > 1e-9:
                t0 = self.env.now
                try:
                    yield self.env.timeout(self._remaining_mobilization)
                    self._remaining_mobilization = 0.0
                except simpy.Interrupt as inter:
                    elapsed = self.env.now - t0
                    self._remaining_mobilization = max(0.0, self._remaining_mobilization - elapsed)
                    print(
                        f"[{self.env.now:.1f} min] {self.agent_id}: Przekierowanie w trakcie mobilizacji! ({inter.cause})"
                    )
                    if self.current_incident is None:
                        break

        # 2. EN_ROUTE: Marsz do poszkodowanego
        while True:
            # Pętla obsługi incydentu (lub kolejnych incydentów z rzędu)
            while self.current_incident is not None:
                incident = self.current_incident
                # 2. EN_ROUTE: Marsz do poszkodowanego
                self.state = RescuerState.EN_ROUTE
                print(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Wyrusza do wypadku {incident.incident_id} (węzeł {incident.target_node})...")
                reached_target = yield from self._travel_to(incident.target_node)
                if not reached_target:
                    # Marsz przerwany przez dyspozytora (np. Triage) -> sprawdzamy nowy cel
                    continue
                # 3. ON_SCENE: Rejestracja dotarcia i zbiórka zespołu (simpy.AllOf)
                self.state = RescuerState.ON_SCENE
                incident.register_arrival(self.env, self.agent_id)
                arrived = len(incident._rescuer_arrival_map)
                print(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Dotarł na miejsce wypadku {incident.incident_id} [{arrived}/{incident.required_rescuers} ratowników].")
                # Czekamy na resztę zespołu (dla 1 ratownika przechodzi od razu):
                yield incident.get_team_assembly_condition(self.env)
                # Działania medyczne / pakowanie do noszy:
                print(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Rozpoczyna działania ratownicze ({incident.rescue_duration} min)...")
                yield self.env.timeout(incident.rescue_duration)
                incident.is_resolved = True
                if incident.resolved_time is None:
                    incident.resolved_time = self.env.now
                print(f"[{self.env.now:.1f} min] {self.agent_id}: Zakończył akcję ratunkową {incident.incident_id}!")
                self.current_incident = None
                # Sprawdzamy, czy dyspozytor ma kolejne zgłoszenie w kolejce:
                if self.dispatcher and self.dispatcher.notify_rescuer_available(self):
                    continue  # Idzie od razu do nowego wypadku!
            # 4. RETURNING: Brak zadań w kolejce -> powrót do bazy
            if self.current_node != self.base_node:
                self.state = RescuerState.RETURNING
                print(f"[{self.env.now:.1f} min] {self.agent_id}: Wraca do bazy {self.base_node}...")
                reached_base = yield from self._travel_to(self.base_node)
                if not reached_base:
                    # Jeśli w drodze powrotnej dostał wezwanie -> wraca do pętli wypadku
                    if self.current_incident is not None:
                        continue
            # 5. IDLE: Ratownik z powrotem w bazie
            self.state = RescuerState.IDLE
            print(f"[{self.env.now:.1f} min] {self.agent_id}: Jest w bazie. Status: IDLE (gotowy do kolejnych wezwań).")
            # Jeśli coś wpadło do kolejki w ostatniej chwili:
            if self.dispatcher and self.dispatcher.notify_rescuer_available(self):
                continue
            # Jeśli baza osiągnięta i brak zadań -> proces kończy bieg
            break