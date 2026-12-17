import enum
from typing import Any, Union, List, Dict, Optional, Set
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
    evacuation_plan: Optional[Any] = None
    lost_person_spec: Optional[Any] = None
    search_context: Optional[Any] = None
    rescuer_roles: Dict[str, Any] = field(default_factory=dict)
    equipment_ready_event: Optional[simpy.Event] = None

    arrival_events: List[simpy.Event] = field(default_factory=list)
    _rescuer_arrival_map: Dict[str, simpy.Event] = field(default_factory=dict)
    _evacuated_rescuers: Set[str] = field(default_factory=set)
    medical_required_rescuers: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.medical_required_rescuers = int(self.required_rescuers)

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
        Rejestruje dotarcie danego ratownika i odpala jego zdarzenie przybycia.
        Dla zgłoszeń `SEARCH` moment zameldowania w LKP zapisywany jest w `lkp_arrival_time`,
        natomiast właściwe `first_arrival_time` wyznacza dopiero `register_victim_found()`
        w chwili fizycznego odnalezienia zaginionego.
        """

        self.init_events(env)

        if str(self.incident_type).upper() == "SEARCH":
            if self.lkp_arrival_time is None:
                self.lkp_arrival_time = env.now
        else:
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
        """
        Ustawia właściwy `first_arrival_time` dla zgłoszenia `SEARCH` dokładnie w chwili
        fizycznego odnalezienia zaginionego (zgodnie z definicją czasu reakcji WiSAR).
        """
        if self.first_arrival_time is None:
            self.first_arrival_time = float(now_min)

    def ensure_equipment_ready_event(self, env: simpy.Environment, already_satisfied: bool = False) -> simpy.Event:
        """
        Inicjalizuje i zwraca zdarzenie SimPy oczekujące na dostarczenie wymaganego AED/noszy
        na miejsce wypadku (koordynacja `FIRST_RESPONDER` <-> `EQUIPMENT_SUPPORT`).
        """
        if self.equipment_ready_event is None:
            self.equipment_ready_event = env.event()
        if already_satisfied and not self.equipment_ready_event.triggered:
            self.equipment_ready_event.succeed()
        return self.equipment_ready_event

    def mark_equipment_ready(self, env: simpy.Environment) -> None:
        """Odblokowuje `equipment_ready_event` po przybyciu zespołu posiadającego wymagany sprzęt."""
        event = self.ensure_equipment_ready_event(env, already_satisfied=False)
        if not event.triggered:
            event.succeed()

    def register_evacuation_arrival(self, rescuer_id: str, now_min: float) -> bool:
        """
        Rejestruje dotarcie ratownika ewakuacyjnego do punktu przekazania PRM.
        Ustawia `is_evacuated = True` i `evacuation_completed_time` dopiero wtedy,
        gdy wszyscy ratownicy uczestniczący w fazie `ON_SCENE` ukończą ewakuację.
        """
        self._evacuated_rescuers.add(rescuer_id)
        expected = set(self._rescuer_arrival_map.keys()) or {rescuer_id}
        if expected.issubset(self._evacuated_rescuers):
            self.is_evacuated = True
            if self.evacuation_completed_time is None:
                self.evacuation_completed_time = float(now_min)
            return True
        return False

    def release_preempted_rescuer(self, rescuer_id: str) -> None:
        """
        Bezpiecznie usuwa wywłaszczonego lub rotowanego ratownika z przypisań, ról,
        uchwytów sprzętu oraz niezrealizowanych (lub zrealizowanych przed zakończeniem akcji)
        slotów przybycia w `arrival_events`.
        """
        if rescuer_id in self.assigned_rescuers:
            self.assigned_rescuers.remove(rescuer_id)
        self.rescuer_roles.pop(rescuer_id, None)
        if self.stretcher_holder == rescuer_id:
            self.stretcher_holder = None
        if self.aed_holder == rescuer_id:
            self.aed_holder = None

        target_slots = max(self.required_rescuers, len(self.assigned_rescuers))
        old_event = self._rescuer_arrival_map.pop(rescuer_id, None)
        if old_event is not None and old_event in self.arrival_events:
            idx = self.arrival_events.index(old_event)
            if not self.is_resolved and len(self.arrival_events) <= target_slots:
                self.arrival_events[idx] = old_event.env.event()
            else:
                self.arrival_events.pop(idx)

        # Gdy wywłaszczono dodatkowego ratownika (np. ponad required_rescuers z trybu FIRST_RESPONDER)
        # przed jego dotarciem, przycinamy nadmiarowe niewyzwolone sloty, aby AllOf się nie zakleszczył.
        if not self.is_resolved and len(self.arrival_events) > target_slots:
            excess = len(self.arrival_events) - target_slots
            for ev in [e for e in self.arrival_events if not e.triggered][:excess]:
                self.arrival_events.remove(ev)
