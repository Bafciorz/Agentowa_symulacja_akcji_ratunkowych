"""
Synchronizacja krokowa wewnątrz jednego zespołu poszukiwawczego (`GroupStepCoordinator`: Lider/Nawigator + Skrzydłowi).
Niezależna od warstwy `src.core` — operuje wyłącznie na środowisku SimPy i identyfikatorach węzłów.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Generator, Optional, Set, Union

import simpy

NodeId = Union[int, str]


@dataclass(frozen=True)
class PatrolStep:
    """
    Pojedynczy zsynchronizowany krok zespołu poszukiwawczego opublikowany przez lidera/nawigatora.

    :param step_index: Numer porządkowy kroku w bieżącej sesji `SEARCHING` danej grupy.
    :param from_node: Węzeł początkowy krawędzi.
    :param to_node: Wybrany przez taktykę węzeł docelowy (lub `None`, jeśli czesanie zakończono/przerwano).
    :param travel_time_min: Wspólny dla całej grupy czas pokonania krawędzi [min].
    :param is_quad_mounted: Czy grupa jedzie na tym odcinku quadem po `quad_accessible == True`.
    :param abort_for_shift_handover: Czy lider zarządził przerwanie tury z powodu rezerwy energii powrotnej.
    """

    step_index: int
    from_node: NodeId
    to_node: Optional[NodeId]
    travel_time_min: float = 0.0
    is_quad_mounted: bool = False
    abort_for_shift_handover: bool = False


class AbstractGroupStepCoordinator(ABC):
    """Abstrakcyjny kontrakt bariery krokowej synchronizującej procesy SimPy lidera i skrzydłowych."""

    @abstractmethod
    def publish_step(self, step: PatrolStep) -> None:
        """Publikuje decyzję lidera dla kroku `step.step_index`, odblokowując oczekujących skrzydłowych."""
        raise NotImplementedError

    @abstractmethod
    def wait_for_step(self, step_index: int) -> Generator[simpy.Event, Any, Optional[PatrolStep]]:
        """Generator SimPy dla skrzydłowego oczekującego na krok `step_index` (odporny na `simpy.Interrupt`)."""
        raise NotImplementedError

    @abstractmethod
    def wait_for_lkp_assembly(
        self,
        member_id: str,
        expected_members: int,
    ) -> Generator[simpy.Event, Any, bool]:
        """Bariera zbiórki patrolu w LKP przed opublikowaniem kroku 0 (odporna na `simpy.Interrupt`)."""
        raise NotImplementedError

    @abstractmethod
    def cancel_pending(self, reason: str = "interrupted") -> None:
        """Bezpiecznie zwalnia oczekujące bariery w chwili wywłaszczenia Triage lub odnalezienia zaginionego."""
        raise NotImplementedError


class GroupStepCoordinator(AbstractGroupStepCoordinator):
    """Domyślna implementacja bariery Lider–Skrzydłowi na zdarzeniach `simpy.Event`."""

    def __init__(
        self,
        env: simpy.Environment,
        group_id: str,
        incident_id: Optional[str] = None,
    ) -> None:
        self.env = env
        self.group_id = group_id
        self.incident_id: Optional[str] = incident_id
        self._step_events: Dict[int, simpy.Event] = {}
        self._lkp_arrived: Set[str] = set()
        self._lkp_ready_event: Optional[simpy.Event] = None
        self._cancelled: bool = False

    def wait_for_lkp_assembly(
        self,
        member_id: str,
        expected_members: int,
    ) -> Generator[simpy.Event, Any, bool]:
        """
        Synchronizuje przybycie wszystkich członków zespołu w LKP zanim lider opublikuje krok `0`,
        zapobiegając rozjechaniu faz czasowych po przekierowaniu ze środka krawędzi.
        """
        if self._cancelled:
            return False
        if expected_members <= 1:
            return True
        self._lkp_arrived.add(member_id)
        if self._lkp_ready_event is None:
            self._lkp_ready_event = self.env.event()
        if len(self._lkp_arrived) >= expected_members and not self._lkp_ready_event.triggered:
            self._lkp_ready_event.succeed(True)
        try:
            ready = yield self._lkp_ready_event
            return bool(ready) and not self._cancelled
        except simpy.Interrupt:
            return False

    def publish_step(self, step: PatrolStep) -> None:
        """Publikuje krok lidera dla wszystkich członków zespołu (idempotentnie per `step_index`)."""
        event = self._step_events.get(step.step_index)
        if event is None:
            event = self.env.event()
            self._step_events[step.step_index] = event
        if not event.triggered:
            event.succeed(step)

    def wait_for_step(self, step_index: int) -> Generator[simpy.Event, Any, Optional[PatrolStep]]:
        """Oczekuje na opublikowanie kroku `step_index` z pełną odpornością na `simpy.Interrupt` i `cancel_pending`."""
        event = self._step_events.get(step_index)
        if event is None:
            if self._cancelled:
                return None
            event = self.env.event()
            self._step_events[step_index] = event
        try:
            step: Optional[PatrolStep] = yield event
            return step
        except simpy.Interrupt:
            return None

    def cancel_pending(self, reason: str = "interrupted") -> None:
        """Zwalnia wszystkie nietriggerowane zdarzenia krokowe i barierę LKP, oznaczając sesję jako zakończoną."""
        self._cancelled = True
        if self._lkp_ready_event is not None and not self._lkp_ready_event.triggered:
            self._lkp_ready_event.succeed(False)
        for event in list(self._step_events.values()):
            if not event.triggered:
                event.succeed(None)
