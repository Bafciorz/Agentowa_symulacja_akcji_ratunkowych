"""
Tablica koordynacyjna (Blackboard) wielozespołowej operacji poszukiwawczej (`SearchOperationContext`).
Całkowicie odseparowana od warstwy `src.core` (brak importu `Incident` — czysty kierunek zależności `src.core -> src.sar -> src.routing`),
a matematykę mapy prawdopodobieństwa `POA` deleguje do `AbstractPOAModel`.

Źródła literaturowe:
- Koester, R. J. (2008). *Lost Person Behavior* — koordynacja wielozespołowa i jednorazowy horyzont LPB.
- Koopman, B. O. (1980). *Search and Screening* — aktualizacja POA po przeszukaniu odcinka.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple, Union

import numpy as np
import simpy

from src.routing.rescuee.lpb_simulator import AbstractLostPersonSimulator, LPBLostPersonSimulator
from src.routing.rescuee.rescuee_state import RescueeState
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions
from src.sar.coordination.lost_person_spec import LostPersonSpec
from src.sar.lost_person import LostPerson
from src.sar.poa.bayesian_poa_model import BayesianPOAModel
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
        poa_num_samples: int = 48,
        poa_seed_offset: int = 10007,
    ) -> LostPerson:
        """
        Jednorazowo wyznacza końcową pozycję zaginionego (*One-Shot LPB*) dla horyzontu
        `spec.report_delay_min + elapsed_since_report_min`, inicjalizuje `found_event` oraz `poa_model`
        (Monte Carlo `poa_num_samples` próbek na deterministycznym RNG pochodnym od `spec.lpb_seed`).
        """
        if self.found_event is None:
            self.found_event = env.event()

        if self.is_lpb_resolved and self.lost_person is not None:
            return self.lost_person

        graph = getattr(routing_service, "graph", None)
        active_simulator: Optional[AbstractLostPersonSimulator] = lpb_simulator
        if active_simulator is None and graph is not None:
            active_simulator = LPBLostPersonSimulator(
                graph_or_path=graph,
                routing_service=routing_service,
            )

        if self.lost_person is None:
            self.lost_person = LostPerson(
                lkp_node=self.lkp_node,
                energy=self.spec.initial_energy_kj,
                lost_delay_min=self.spec.report_delay_min,
                category=self.spec.category,
                injury=self.spec.initial_injury,
                has_flashlight=self.spec.has_flashlight,
                graph=graph,
                routing_service=routing_service,
                lpb_simulator=active_simulator,
            )

        total_horizon_min = max(0.0, float(self.spec.report_delay_min) + max(0.0, float(elapsed_since_report_min)))
        lpb_rng = np.random.default_rng(int(self.spec.lpb_seed))

        if active_simulator is not None and graph is not None and self.lkp_node in graph:
            self.lost_person.resolve_final_location(
                time_until_patrol_min=total_horizon_min,
                weather=weather,
                rng=lpb_rng,
            )
            if self.poa_model is None:
                self.poa_model = BayesianPOAModel()
                poa_rng = np.random.default_rng(int(self.spec.lpb_seed) + int(poa_seed_offset))
                self.poa_model.initialize_from_lpb(
                    graph=graph,
                    lkp_node=self.lkp_node,
                    category=self.spec.category,
                    time_horizon_min=total_horizon_min,
                    lpb_simulator=active_simulator,
                    has_flashlight=self.spec.has_flashlight,
                    initial_energy_kj=self.spec.initial_energy_kj,
                    num_samples=max(1, int(poa_num_samples)),
                    weather=weather,
                    rng=poa_rng,
                )
        else:
            if self.poa_model is None:
                self.poa_model = BayesianPOAModel(initial_map={self.lkp_node: 1.0})

        self.is_lpb_resolved = True
        return self.lost_person

    def allocate_patrol_ordinal(self, group_id: str) -> int:
        """Zwraca (lub przydziela nowy) stały indeks porządkowy zespołu (`0, 1, 2, ...`) do doboru taktyki."""
        if group_id not in self._patrol_ordinals:
            self._patrol_ordinals[group_id] = len(self._patrol_ordinals)
        return self._patrol_ordinals[group_id]

    def try_claim_target(self, group_id: str, node_id: NodeId) -> bool:
        """
        Atomowo sprawdza, czy `node_id` nie jest zarezerwowany przez inny patrol, i rezerwuje go dla `group_id`.
        Zwraca `True`, jeśli rezerwacja się powiodła, lub `False`, gdy węzeł jest zajęty przez inną grupę.
        """
        for other_group, claimed_node in self.claimed_targets.items():
            if other_group != group_id and claimed_node == node_id:
                return False
        self.claimed_targets[group_id] = node_id
        return True

    def release_group_claim(self, group_id: str) -> None:
        """Zwalnia zarezerwowany cel grupy `group_id` (po kroku, wywłaszczeniu Triage lub *shift handover*)."""
        self.claimed_targets.pop(group_id, None)

    def record_searched_step(self, u: NodeId, v: NodeId, effective_pod: float) -> None:
        """Oznacza odcinek `u -> v` oraz węzeł `v` jako przeszukane i aktualizuje mapę Bayesa `POA`."""
        self.visited_nodes.add(v)
        self.edge_visit_counts[(u, v)] = self.edge_visit_counts.get((u, v), 0) + 1
        if self.poa_model is not None:
            self.poa_model.apply_negative_observation(v, effective_pod)

    def mark_found(self, finder_group_id: str, found_node: NodeId) -> None:
        """
        Oznacza osobę w `lost_person` jako odnalezioną i wyzwala `found_event.succeed(finder_group_id)`
        (aktualizację zegarów encji `Incident` wykonuje po swojej stronie warstwa `src.core`).
        """
        if self.lost_person is not None:
            self.lost_person.is_found = True
        if self.finder_group_id is None:
            self.finder_group_id = finder_group_id
        if self.found_at_node is None:
            self.found_at_node = found_node
        if self.found_event is not None and not self.found_event.triggered:
            self.found_event.succeed(finder_group_id)

    @property
    def target_rescuee_state(self) -> Optional[RescueeState]:
        """Zwraca obiekt `RescueeState` poszukiwanej osoby (lub `None` przed inicjalizacją)."""
        return self.lost_person.state if self.lost_person is not None else None
