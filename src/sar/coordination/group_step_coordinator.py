"""
Synchronizacja krokowa wewnątrz jednego zespołu poszukiwawczego (`GroupStepCoordinator`: Lider/Nawigator + Skrzydłowi).
Niezależna od warstwy `src.core` — operuje wyłącznie na środowisku SimPy i identyfikatorach węzłów.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Generator, Optional, Union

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
    def cancel_pending(self, reason: str = "interrupted") -> None:
        """Bezpiecznie zwalnia oczekujące bariery w chwili wywłaszczenia Triage lub odnalezienia zaginionego."""
        raise NotImplementedError


class GroupStepCoordinator(AbstractGroupStepCoordinator):
    """Domyślna implementacja bariery Lider–Skrzydłowi na zdarzeniach `simpy.Event`."""

    def __init__(self, env: simpy.Environment, group_id: str) -> None:
        self.env = env
        self.group_id = group_id
        self._step_events: Dict[int, simpy.Event] = {}

    def publish_step(self, step: PatrolStep) -> None:
        """Publikuje krok lidera dla wszystkich członków zespołu."""
        raise NotImplementedError("Szablon metody GroupStepCoordinator.publish_step do implementacji w Fazie 5.")

    def wait_for_step(self, step_index: int) -> Generator[simpy.Event, Any, Optional[PatrolStep]]:
        """Oczekuje na opublikowanie kroku `step_index` z pełną obsługą `simpy.Interrupt`."""
        raise NotImplementedError("Szablon metody GroupStepCoordinator.wait_for_step do implementacji w Fazie 5.")

    def cancel_pending(self, reason: str = "interrupted") -> None:
        """Czyści oczekujące zdarzenia krokowe po przerwaniu poszukiwań."""
        raise NotImplementedError("Szablon metody GroupStepCoordinator.cancel_pending do implementacji w Fazie 5.")
