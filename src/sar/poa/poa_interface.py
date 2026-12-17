"""
Kontrakt modelu gęstości prawdopodobieństwa obecności zaginionego (POA — Probability of Area).
Oddziela matematykę estymacji Monte Carlo i aktualizacji Bayesa od tablicy koordynacyjnej zespołów.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np

from src.routing.rescuee.lpb_simulator import AbstractLostPersonSimulator
from src.routing.rescuee.rescuee_state import LostPersonCategory
from src.routing.weather_conditions import WeatherConditions

NodeId = Union[int, str]


class AbstractPOAModel(ABC):
    """Abstrakcyjny interfejs mapy prawdopodobieństwa `POA` aktualizowanej w trakcie poszukiwań (Koopman / Koester)."""

    @abstractmethod
    def initialize_from_lpb(
        self,
        graph: nx.DiGraph,
        lkp_node: NodeId,
        category: LostPersonCategory,
        time_horizon_min: float,
        lpb_simulator: AbstractLostPersonSimulator,
        has_flashlight: bool = True,
        initial_energy_kj: float = 2500.0,
        num_samples: int = 64,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[NodeId, float]:
        """Buduje początkowy rozkład `POA` metodą próbek Monte Carlo symulatora zachowań LPB."""
        raise NotImplementedError

    @abstractmethod
    def apply_negative_observation(self, node_id: NodeId, effective_pod: float) -> float:
        """
        Aktualizuje mapę `POA` regułą Bayesa po pustym (bez wykrycia) przeszukaniu węzła `node_id`:
        `POA_new(node) = POA_old(node) * (1 - POD_eff)` wraz z renormalizacją całego rozkładu.
        Zwraca zaktualizowane `POA(node_id)`.
        """
        raise NotImplementedError

    @abstractmethod
    def get_node_poa(self, node_id: NodeId) -> float:
        """Zwraca aktualne prawdopodobieństwo obecności zaginionego w węźle `node_id`."""
        raise NotImplementedError

    @abstractmethod
    def top_candidate_nodes(self, limit: int = 10) -> List[Tuple[NodeId, float]]:
        """Zwraca listę par `(node_id, poa)` posortowaną malejąco wg aktualnego `POA`."""
        raise NotImplementedError
