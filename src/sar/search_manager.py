"""
Sensor detekcji zaginionego na siatce terenu (`SearchConfig`, `SearchManager`).
Odpowiada wyłącznie za fizykę wykrycia (promień widoczności, latarka, responsywność kategorii,
szorstkość terenu i mnożnik szyku POD). Wybór kolejnych węzłów należy wyłącznie do strategii w `src.sar.tactics`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Union

import networkx as nx
import numpy as np

from src.routing.rescuee.rescuee_state import RescueeState
from src.routing.terrain_geometry import get_node_xy
from src.routing.weather_conditions import WeatherConditions


@dataclass(frozen=True)
class SearchConfig:
    """Parametry wykrywania zaginionego na siatce terenu (wg DECYZJE_ARCHITEKTONICZNE.md i Koester 2014)."""

    day_detection_radius_m: float = 250.0
    unresponsive_day_radius_m: float = 120.0
    fog_detection_radius_m: float = 100.0
    flashlight_night_radius_m: float = 180.0
    flashlight_pod_bonus: float = 0.15
    visibility_threshold_m: float = 50.0
    base_pod: float = 0.85


class SearchManager:
    """
    Sensor detekcji zaginionego na siatce terenu: oblicza dystans, promień wykrycia i efektywne `POD`.
    """

    def __init__(self, config: Optional[SearchConfig] = None):
        self.config = config or SearchConfig()

    def get_detection_radius_m(self, weather: Optional[WeatherConditions] = None) -> float:
        """Zwraca bazowy promień wykrycia w metrach zależny od widoczności (250 m dzień / 100 m mgła)."""
        active_weather = weather if weather is not None else WeatherConditions()
        if active_weather.visibility_m < self.config.visibility_threshold_m:
            return float(self.config.fog_detection_radius_m)
        return float(self.config.day_detection_radius_m)

    def calculate_distance_m(
        self,
        node_a: Union[int, str],
        node_b: Union[int, str],
        graph: nx.DiGraph,
    ) -> float:
        """Oblicza dystans euklidesowy [m] między dwoma węzłami na podstawie `x_metric`, `y_metric`."""
        if node_a not in graph:
            raise ValueError(f"Węzeł {node_a!r} nie istnieje w grafie.")
        if node_b not in graph:
            raise ValueError(f"Węzeł {node_b!r} nie istnieje w grafie.")
        if node_a == node_b:
            return 0.0

        xy_a = get_node_xy(graph, node_a)
        xy_b = get_node_xy(graph, node_b)
        if xy_a is not None and xy_b is not None:
            return math.hypot(xy_b[0] - xy_a[0], xy_b[1] - xy_a[1])

        edge_data = graph.get_edge_data(node_a, node_b) or graph.get_edge_data(node_b, node_a)
        if edge_data is not None:
            return float(edge_data.get("distance_2d", edge_data.get("distance_3d", math.inf)))
        return math.inf

    def compute_effective_detection_params(
        self,
        rescuee_state: RescueeState,
        graph: nx.DiGraph,
        weather: Optional[WeatherConditions] = None,
        pod_multiplier: float = 1.0,
        respect_responsiveness: bool = True,
    ) -> tuple[float, float]:
        """
        Jedno źródło obliczania pary `(effective_radius_m, effective_pod)` uwzględniającej
        bazowy promień z `get_detection_radius_m`, latarkę `has_flashlight` w nocy/mgle,
        responsywność głosową kategorii (`DEMENTIA`, `CHILD`, `IMMOBILIZED`) oraz mnożnik szyku STP.
        """
        raise NotImplementedError("Szablon metody compute_effective_detection_params do implementacji w Fazie 5.")

    def check_detection(
        self,
        rescuer_node: Union[int, str],
        rescuee_state: RescueeState,
        graph: nx.DiGraph,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
        pod_multiplier: float = 1.0,
        respect_responsiveness: bool = False,
    ) -> bool:
        """
        Sprawdza czy dystans <= R_eff oraz czy nastąpiło probabilistyczne wykrycie (POD).
        Docelowo w Fazie 5 deleguje wyliczanie `(R_eff, effective_pod)` bezpośrednio do `compute_effective_detection_params`.
        """
        if rescuee_state.current_node is None:
            return False

        radius_m = self.get_detection_radius_m(weather)
        dist_m = self.calculate_distance_m(rescuer_node, rescuee_state.current_node, graph)
        if dist_m > radius_m:
            return False

        base_pod = float(self.config.base_pod)
        if base_pod <= 0.0:
            return False
        if base_pod >= 1.0:
            return True

        active_weather = weather if weather is not None else WeatherConditions()
        vis_factor = 0.85 if active_weather.visibility_m < self.config.visibility_threshold_m else 1.0
        target_data = graph.nodes[rescuee_state.current_node]
        eta = max(1.0, float(target_data.get("eta_roughness", 1.0)))
        terrain_factor = 1.0 / math.sqrt(eta)

        effective_pod = max(0.05, min(0.99, base_pod * vis_factor * terrain_factor * max(pod_multiplier, 0.0)))
        local_rng = rng if rng is not None else np.random.default_rng()
        return bool(local_rng.random() < effective_pod)
