import enum
from typing import Any, Union, List, Dict, Optional
import simpy
from dataclasses import dataclass, field


class Priority (enum.IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class Incident:
    incident_id : str
    target_node : Union[int, str]
    priority: Priority
    required_rescuers: int = 1
    rescue_duration: float  = 30.0 # czas akcji ratowniczej na miejscu
    created_at: float = 0.0# moment zglsozenia (czas SimPy)
    is_resolved: bool = False
    assigned_rescuers: List[str] = field(default_factory = list)
    incident_type: str = "TRAUMA"
    description: str = ""
    first_arrival_time: Optional[float] = None
    resolved_time: Optional[float] = None
    lost_person: Optional[Any] = None
    report_delay_min: float = 0.0
    stretcher_holder: Optional[str] = None
    aed_holder: Optional[str] = None
    lkp_arrival_time: Optional[float] = None
    is_evacuated: bool = False
    evacuation_completed_time: Optional[float] = None
    lost_person_spec: Optional[Any] = None
    search_context: Optional[Any] = None
    rescuer_roles: Dict[str, Any] = field(default_factory=dict)
    equipment_ready_event: Optional[simpy.Event] = None

    arrival_events: List[simpy.Event] = field(default_factory=list)
    _rescuer_arrival_map: Dict[str, simpy.Event] = field(default_factory=dict)

    @property
    def response_time(self) -> Optional[float]:
        """Czas reakcji: od zgłoszenia do dotarcia pierwszego ratownika na miejsce."""
        if self.first_arrival_time is not None:
            return round(self.first_arrival_time - self.created_at, 2)
        return None

    def init_events(self, env: simpy.Environment) -> None:
        """Inicjalizuje zdarzenia dotarcia dla wymaganej liczby ratowników."""
        if not self.arrival_events:
            self.arrival_events = [env.event() for _ in range(self.required_rescuers)]
            self._rescuer_arrival_map = {}

    def register_arrival(self, env: simpy.Environment, rescuer_id: str) -> simpy.Event:
        """
        Rejestruje dotarcie danego ratownika i odpala jego zdarzenie przybycia
        :param env:
        :param rescuer_id:
        :return:
        """

        self.init_events(env)

        if self.first_arrival_time is None:
            self.first_arrival_time = env.now

        if rescuer_id not in self._rescuer_arrival_map:
            assigned_idx = len(self._rescuer_arrival_map)
            if assigned_idx < len(self.arrival_events):
                event = self.arrival_events[assigned_idx]
            else:
                event = env.event()
                self.arrival_events.append(event)

            self._rescuer_arrival_map[rescuer_id] = event
            if not event.triggered:
                event.succeed()
            return event
        return self._rescuer_arrival_map[rescuer_id]

    def get_team_assembly_condition(self, env: simpy.Environment) -> simpy.AllOf:
        """
        Zwraca warunek simpy.AllOf, który odblokuje się w SimPy dokładnie w chwili,
        gdy WSZYSCY wymagani ratownicy (required_rescuers) zameldują się na miejscu.
        """
        self.init_events(env)
        return simpy.AllOf(env, self.arrival_events)

    def register_victim_found(self, now_min: float) -> None:
        """Ustawia właściwy `first_arrival_time` dla zgłoszenia `SEARCH` dokładnie w chwili fizycznego odnalezienia zaginionego."""
        raise NotImplementedError("Szablon metody register_victim_found do implementacji w Fazie 5.")

    def ensure_equipment_ready_event(self, env: simpy.Environment, already_satisfied: bool = False) -> simpy.Event:
        """Inicjalizuje i zwraca zdarzenie SimPy oczekujące na dostarczenie wymaganego AED/noszy na miejsce wypadku."""
        raise NotImplementedError("Szablon metody ensure_equipment_ready_event do implementacji w Fazie 3.")

    def mark_equipment_ready(self, env: simpy.Environment) -> None:
        """Odblokowuje `equipment_ready_event` po przybyciu zespołu posiadającego wymagany sprzęt."""
        raise NotImplementedError("Szablon metody mark_equipment_ready do implementacji w Fazie 3.")

    def release_preempted_rescuer(self, rescuer_id: str) -> None:
        """Bezpiecznie usuwa wywłaszczonego ratownika z przypisań, ról, uchwytów sprzętu i niezrealizowanych slotów przybycia."""
        raise NotImplementedError("Szablon metody release_preempted_rescuer do implementacji w Fazie 3.")
