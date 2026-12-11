"""
Bayesowski model mapy prawdopodobieństwa `POA` (Koopman, 1980; Koester, 2008; Koester et al., 2014).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np

from src.routing.rescuee.lpb_simulator import AbstractLostPersonSimulator
from src.routing.rescuee.rescuee_state import LostPersonCategory
from src.routing.weather_conditions import WeatherConditions
from src.sar.poa.poa_interface import AbstractPOAModel

NodeId = Union[int, str]


class BayesianPOAModel(AbstractPOAModel):
    """
    Domyślna implementacja znormalizowanej mapy gęstości `POA` inicjowanej symulacjami Monte Carlo LPB
    i aktualizowanej po każdym pustym przejściu patrolu poszukiwawczego.
    """

    def __init__(self, initial_map: Optional[Dict[NodeId, float]] = None) -> None:
        self._poa_map: Dict[NodeId, float] = dict(initial_map or {})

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
        """Buduje początkowy rozkład `POA` metodą próbek Monte Carlo symulatora LPB."""
        raise NotImplementedError("Szablon metody BayesianPOAModel.initialize_from_lpb do implementacji w Fazie 5.")

    def apply_negative_observation(self, node_id: NodeId, effective_pod: float) -> float:
        """Obniża `POA(node_id)` o czynnik `(1 - effective_pod)` i renormalizuje rozkład."""
        raise NotImplementedError("Szablon metody BayesianPOAModel.apply_negative_observation do implementacji w Fazie 5.")

    def get_node_poa(self, node_id: NodeId) -> float:
        """Zwraca aktualne `POA` dla wskazanego węzła."""
        raise NotImplementedError("Szablon metody BayesianPOAModel.get_node_poa do implementacji w Fazie 5.")

    def top_candidate_nodes(self, limit: int = 10) -> List[Tuple[NodeId, float]]:
        """Zwraca `limit` węzłów o najwyższym aktualnym `POA`."""
        raise NotImplementedError("Szablon metody BayesianPOAModel.top_candidate_nodes do implementacji w Fazie 5.")
