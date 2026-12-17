"""
Sensor detekcji zaginionego na siatce terenu (`SearchConfig`, `SearchManager`).
Odpowiada wyłącznie za fizykę wykrycia (promień widoczności, latarka, responsywność kategorii,
szorstkość terenu i mnożnik szyku POD). Wybór kolejnych węzłów należy wyłącznie do strategii w `src.sar.tactics`.

Źródła literaturowe:
- Koester, R. J. (2008). *Lost Person Behavior* — brak reakcji na nawoływanie (sound sweep) u osób z demencją,
  małych dzieci oraz osób z ciężkim urazem / głębokim wyczerpaniem; widoczność latarki w nocy.
- Koester, R. J., Chiacchia, K. B., Twardy, C. R., Cooper, D. C., Frost, J. R., & Robe, R. Q. (2014).
  *Use of the Visual Range of Detection to Estimate Effective Sweep Width for Land Search and Rescue Based on
  10 Detection Experiments in North America*, Wilderness & Environmental Medicine, 25(2), 132-142.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple, Union

import networkx as nx
import numpy as np

from src.routing.rescuee.lpb_simulator import LPBLostPersonSimulator
from src.routing.rescuee.rescuee_state import InjurySeverity, LostPersonCategory, RescueeState
from src.routing.routing_interface import AbstractRoutingService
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
    poa_num_samples: int = 48
    poa_seed_offset: int = 10007
    max_search_steps: int = 500


class SearchManager:
    """
    Sensor detekcji zaginionego na siatce terenu: oblicza dystans, promień wykrycia i efektywne `POD`.
    Zarządza także lekką pamięcią podręczną instancji `LPBLostPersonSimulator` dla współdzielonego grafu.
    """

    def __init__(self, config: Optional[SearchConfig] = None):
        self.config = config or SearchConfig()
        self._lpb_simulator_cache: Dict[Tuple[int, int], LPBLostPersonSimulator] = {}

    def get_or_create_lpb_simulator(
        self,
        routing_service: AbstractRoutingService,
    ) -> Optional[LPBLostPersonSimulator]:
        """Zwraca zcache'owaną instancję `LPBLostPersonSimulator` dla pary `(graph, routing_service)`."""
        graph = getattr(routing_service, "graph", None)
        if graph is None:
            return None
        cache_key = (id(graph), id(routing_service))
        sim = self._lpb_simulator_cache.get(cache_key)
        if sim is None:
            sim = LPBLostPersonSimulator(graph_or_path=graph, routing_service=routing_service)
            self._lpb_simulator_cache[cache_key] = sim
        return sim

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
        Jedno źródło obliczania pary `(effective_radius_m, effective_pod)` (Koester 2008 / 2014):
        - bazowy promień widoczności z `get_detection_radius_m` (250 m dzień / 100 m mgła/noc),
        - dla `respect_responsiveness=True`:
          * osoba nieresponsywna (`DEMENTIA`, `CHILD`, `SEVERE` lub wyczerpana `energy <= 0`):
            brak reakcji na nawoływanie -> promień zredukowany do `unresponsive_day_radius_m` (120 m w dzień)
            lub `0.8 * fog_detection_radius_m` (80 m w mgle/nocy), bez bonusu latarki,
          * osoba responsywna z latarką (`has_flashlight == True`) w słabej widoczności/nocy:
            promień zwiększony do `flashlight_night_radius_m` (180 m) oraz bonus `+flashlight_pod_bonus` (+0.15),
        - tłumienie przez gęstość/szorstkość terenu `1 / sqrt(eta_roughness)` oraz mnożnik szyku STP (`pod_multiplier`).
        """
        active_weather = weather if weather is not None else WeatherConditions()
        base_radius_m = self.get_detection_radius_m(active_weather)
        is_low_vis = active_weather.visibility_m < self.config.visibility_threshold_m

        radius_m = base_radius_m
        pod_bonus = 0.0

        if respect_responsiveness:
            is_unresponsive = (
                rescuee_state.category in (LostPersonCategory.DEMENTIA, LostPersonCategory.CHILD)
                or rescuee_state.injury == InjurySeverity.SEVERE
                or (rescuee_state.energy is not None and rescuee_state.energy <= 0.0)
            )
            if is_unresponsive:
                if is_low_vis:
                    radius_m = 0.8 * base_radius_m
                else:
                    radius_m = min(base_radius_m, float(self.config.unresponsive_day_radius_m))
            elif is_low_vis and rescuee_state.has_flashlight:
                radius_m = max(base_radius_m, float(self.config.flashlight_night_radius_m))
                pod_bonus = float(self.config.flashlight_pod_bonus)

        base_pod = float(self.config.base_pod)
        if base_pod <= 0.0:
            return radius_m, 0.0
        if base_pod >= 1.0:
            return radius_m, 1.0

        vis_factor = 0.85 if is_low_vis else 1.0
        target_node = rescuee_state.current_node
        target_data = graph.nodes[target_node] if (graph is not None and target_node in graph) else {}
        eta = max(1.0, float(target_data.get("eta_roughness", 1.0)))
        terrain_factor = 1.0 / math.sqrt(eta)

        raw_pod = base_pod * vis_factor * terrain_factor * max(float(pod_multiplier), 0.0) + pod_bonus
        effective_pod = max(0.05, min(0.99, raw_pod))
        return radius_m, effective_pod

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
        Sprawdza czy dystans <= R_eff oraz czy nastąpiło probabilistyczne wykrycie (POD),
        delegując wyliczenie `(R_eff, effective_pod)` do `compute_effective_detection_params`.
        """
        if rescuee_state.current_node is None:
            return False

        radius_m, effective_pod = self.compute_effective_detection_params(
            rescuee_state=rescuee_state,
            graph=graph,
            weather=weather,
            pod_multiplier=pod_multiplier,
            respect_responsiveness=respect_responsiveness,
        )
        dist_m = self.calculate_distance_m(rescuer_node, rescuee_state.current_node, graph)
        if dist_m > radius_m:
            return False

        if effective_pod <= 0.0:
            return False
        if effective_pod >= 1.0:
            return True

        local_rng = rng if rng is not None else np.random.default_rng()
        return bool(local_rng.random() < effective_pod)
