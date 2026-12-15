"""
Bayesowski model mapy prawdopodobieństwa `POA` (Koopman, 1980; Koester, 2008; Koester et al., 2014).

Źródła literaturowe:
- Koopman, B. O. (1980). *Search and Screening: General Principles with Historical Applications*.
  Pergamon Press — reguła aktualizacji Bayesa po pustym przeszukaniu sektora.
- Koester, R. J. (2008). *Lost Person Behavior*. dbS Productions — teoria poszukiwań WiSAR (POA, POD, POS).
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np

from src.routing.rescuee.lpb_simulator import AbstractLostPersonSimulator
from src.routing.rescuee.rescuee_state import LostPersonCategory
from src.routing.terrain_geometry import is_passable_foot_edge
from src.routing.weather_conditions import WeatherConditions
from src.sar.poa.poa_interface import AbstractPOAModel

NodeId = Union[int, str]


class BayesianPOAModel(AbstractPOAModel):
    """
    Domyślna implementacja znormalizowanej mapy gęstości `POA` inicjowanej symulacjami Monte Carlo LPB
    i aktualizowanej regułą Bayesa po każdym pustym przejściu patrolu poszukiwawczego.
    """

    def __init__(self, initial_map: Optional[Dict[NodeId, float]] = None) -> None:
        self._poa_map: Dict[NodeId, float] = {}
        if initial_map:
            total = sum(max(0.0, float(v)) for v in initial_map.values())
            if total > 0.0:
                self._poa_map = {k: max(0.0, float(v)) / total for k, v in initial_map.items()}
            else:
                self._poa_map = {k: 0.0 for k in initial_map}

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
        """
        Buduje początkowy rozkład `POA` metodą próbek Monte Carlo symulatora zachowań LPB
        z lekkim wygładzeniem 1-hop sąsiedztwa (zapewnia niezerowe wsparcie wokół wylosowanych ognisk).
        """
        if graph is None or lkp_node not in graph:
            self._poa_map = {lkp_node: 1.0}
            return dict(self._poa_map)

        local_rng = rng if rng is not None else np.random.default_rng()
        samples = max(1, int(num_samples))
        horizon = max(0.0, float(time_horizon_min))
        weights: Dict[NodeId, float] = {}

        for _ in range(samples):
            try:
                state = lpb_simulator.predict_final_location(
                    starting_node=lkp_node,
                    time_until_patrol_min=horizon,
                    initial_energy=float(initial_energy_kj),
                    category=category,
                    weather=weather,
                    has_flashlight=bool(has_flashlight),
                    rng=local_rng,
                )
                end_node = state.current_node if state is not None else lkp_node
            except Exception:
                end_node = lkp_node

            if end_node is None or end_node not in graph:
                end_node = lkp_node

            weights[end_node] = weights.get(end_node, 0.0) + 1.0
            neighbors = [
                nb for nb in graph.successors(end_node) if is_passable_foot_edge(graph, end_node, nb)
            ]
            if neighbors:
                share = 0.15 / len(neighbors)
                for nb in neighbors:
                    weights[nb] = weights.get(nb, 0.0) + share

        # Drobny priorytet rezerwowy w samym LKP (część zaginionych pozostaje w punkcie odniesienia)
        weights[lkp_node] = weights.get(lkp_node, 0.0) + 0.05

        total = sum(weights.values())
        if total <= 0.0:
            self._poa_map = {lkp_node: 1.0}
        else:
            self._poa_map = {node: val / total for node, val in weights.items()}

        return dict(self._poa_map)

    def apply_negative_observation(self, node_id: NodeId, effective_pod: float) -> float:
        """
        Aktualizuje mapę `POA` regułą Bayesa (Koopman, 1980; Koester, 2008) po pustym przeszukaniu:
        - `POA_new(v) = POA_old(v) * (1 - POD_eff) / (1 - POA_old(v) * POD_eff)`,
        - dla pozostałych węzłów `u != v`: `POA_new(u) = POA_old(u) / (1 - POA_old(v) * POD_eff)`.
        """
        pod = max(0.0, min(0.99, float(effective_pod)))
        old_poa = self._poa_map.get(node_id, 0.0)
        if old_poa <= 0.0 or pod <= 0.0:
            return old_poa

        denom = 1.0 - (old_poa * pod)
        if denom <= 1e-12:
            self._poa_map[node_id] = 0.0
            rem_total = sum(self._poa_map.values())
            if rem_total > 0.0:
                for k in list(self._poa_map.keys()):
                    self._poa_map[k] /= rem_total
            return 0.0

        inv_denom = 1.0 / denom
        for k, val in list(self._poa_map.items()):
            if k == node_id:
                self._poa_map[k] = (val * (1.0 - pod)) * inv_denom
            else:
                self._poa_map[k] = val * inv_denom

        return float(self._poa_map.get(node_id, 0.0))

    def get_node_poa(self, node_id: NodeId) -> float:
        """Zwraca aktualne `POA` dla wskazanego węzła (0.0 jeśli poza wsparciem rozkładu)."""
        return float(self._poa_map.get(node_id, 0.0))

    def top_candidate_nodes(self, limit: int = 10) -> List[Tuple[NodeId, float]]:
        """Zwraca `limit` węzłów o najwyższym aktualnym `POA` posortowanych malejąco."""
        if limit <= 0 or not self._poa_map:
            return []
        return heapq.nlargest(int(limit), self._poa_map.items(), key=lambda kv: kv[1])
