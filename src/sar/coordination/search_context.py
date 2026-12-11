"""
Tablica koordynacyjna (Blackboard) wielozespołowej operacji poszukiwawczej (`SearchOperationContext`).
Całkowicie odseparowana od warstwy `src.core` (brak importu `Incident` — czysty kierunek zależności `src.core -> src.sar -> src.routing`),
a matematykę mapy prawdopodobieństwa `POA` deleguje do `AbstractPOAModel`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple, Union

import simpy

from src.routing.rescuee.lpb_simulator import AbstractLostPersonSimulator
from src.routing.rescuee.rescuee_state import RescueeState
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions
from src.sar.coordination.lost_person_spec import LostPersonSpec
from src.sar.lost_person import LostPerson
from src.sar.poa.poa_interface import AbstractPOAModel

NodeId = Union[int, str]


@dataclass
class SearchOperationContext:
    """
    Współdzielony kontekst przeszukiwania siatki terenu pomiędzy wszystkimi patrolami na jednej akcji WiSAR.
    Przechowuje wyłącznie stan domenowy poszukiwań (przeszukane węzły, rezerwacje celów, model POA, zdarzenie wykrycia).
    """

    lkp_node: NodeId
    spec: LostPersonSpec
    lost_person: Optional[LostPerson] = None
    poa_model: Optional[AbstractPOAModel] = None
    visited_nodes: Set[NodeId] = field(default_factory=set)
    edge_visit_counts: Dict[Tuple[NodeId, NodeId], int] = field(default_factory=dict)
    claimed_targets: Dict[str, NodeId] = field(default_factory=dict)
    found_event: Optional[simpy.Event] = None
    finder_group_id: Optional[str] = None
    found_at_node: Optional[NodeId] = None
    is_lpb_resolved: bool = False
    _patrol_ordinals: Dict[str, int] = field(default_factory=dict)

    def ensure_initialized(
        self,
        env: simpy.Environment,
        elapsed_since_report_min: float,
        routing_service: AbstractRoutingService,
        lpb_simulator: Optional[AbstractLostPersonSimulator] = None,
        weather: Optional[WeatherConditions] = None,
    ) -> LostPerson:
        """
        Jednorazowo wyznacza końcową pozycję zaginionego (*One-Shot LPB*) dla horyzontu
        `spec.report_delay_min + elapsed_since_report_min`, inicjalizuje `found_event` oraz `poa_model`.
        """
        raise NotImplementedError("Szablon metody SearchOperationContext.ensure_initialized do implementacji w Fazie 5.")

    def allocate_patrol_ordinal(self, group_id: str) -> int:
        """Zwraca (lub przydziela nowy) indeks porządkowy zespołu (`0, 1, 2, ...`) służący do doboru taktyki."""
        raise NotImplementedError("Szablon metody allocate_patrol_ordinal do implementacji w Fazie 5.")

    def try_claim_target(self, group_id: str, node_id: NodeId) -> bool:
        """
        Atomowo sprawdza, czy `node_id` nie jest zarezerwowany przez inny patrol, i rezerwuje go dla `group_id`.
        Zwraca `True`, jeśli rezerwacja się powiodła, lub `False`, gdy węzeł jest zajęty przez inną grupę.
        """
        raise NotImplementedError("Szablon metody try_claim_target do implementacji w Fazie 5.")

    def release_group_claim(self, group_id: str) -> None:
        """Zwalnia zarezerwowany cel grupy `group_id` (po kroku, wywłaszczeniu Triage lub *shift handover*)."""
        raise NotImplementedError("Szablon metody release_group_claim do implementacji w Fazie 5.")

    def record_searched_step(self, u: NodeId, v: NodeId, effective_pod: float) -> None:
        """Oznacza odcinek `u -> v` oraz węzeł `v` jako przeszukane i zleca `poa_model.apply_negative_observation`."""
        raise NotImplementedError("Szablon metody record_searched_step do implementacji w Fazie 5.")

    def mark_found(self, finder_group_id: str, found_node: NodeId) -> None:
        """
        Oznacza osobę w `lost_person` jako odnalezioną i wyzwala `found_event.succeed(finder_group_id)`
        (aktualizację zegarów encji `Incident` wykonuje po swojej stronie warstwa `src.core`).
        """
        raise NotImplementedError("Szablon metody mark_found do implementacji w Fazie 5.")

    @property
    def target_rescuee_state(self) -> Optional[RescueeState]:
        """Zwraca obiekt `RescueeState` poszukiwanej osoby (lub `None` przed inicjalizacją)."""
        return self.lost_person.state if self.lost_person is not None else None
