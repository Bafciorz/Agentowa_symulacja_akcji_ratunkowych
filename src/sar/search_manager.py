from dataclasses import dataclass
import math
from typing import Optional, Set, Union
import networkx as nx
import numpy as np

from src.routing.rescuee.movement_policy import get_node_xy
from src.routing.rescuee.rescuee_state import RescueeState
from src.routing.weather_conditions import WeatherConditions


@dataclass(frozen=True)
class SearchConfig:
    """Parametry wykrywania zaginionego na siatce terenu (wg DECYZJE_ARCHITEKTONICZNE.md)."""
    day_detection_radius_m: float = 250.0
    fog_detection_radius_m: float = 100.0
    visibility_threshold_m: float = 50.0
    base_pod: float = 0.85


class SearchManager:
    """
    Logika przeszukiwania terenu (RescuerState.SEARCHING) i wykrywania zaginionego
    na podstawie promienia widoczności, prawdopodobieństwa wykrycia (POD) i rzeźby dolin.
    """

    def __init__(self, config: Optional[SearchConfig] = None):
        self.config = config or SearchConfig()

    def get_detection_radius_m(self, weather: Optional[WeatherConditions] = None) -> float:
        """Zwraca promień wykrycia w metrach zależny od widoczności (250 m dzień / 100 m mgła)."""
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
        """Oblicza dystans euklidesowy [m] między dwoma węzłami na podstawie x_metric, y_metric."""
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

    def check_detection(
        self,
        rescuer_node: Union[int, str],
        rescuee_state: RescueeState,
        graph: nx.DiGraph,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> bool:
        """Sprawdza czy dystans <= R_detect(weather) oraz czy nastąpiło wykrycie (POD)."""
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

        effective_pod = max(0.05, min(0.99, base_pod * vis_factor * terrain_factor))
        local_rng = rng if rng is not None else np.random.default_rng()
        return bool(local_rng.random() < effective_pod)

    def choose_search_step(
        self,
        current_node: Union[int, str],
        lkp_node: Union[int, str],
        visited_nodes: Set[Union[int, str]],
        graph: nx.DiGraph,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[Union[int, str]]:
        """
        Wybiera kolejny węzeł przeszukiwania wokół LKP (preferując nieodwiedzone węzły w dół dolin).
        """
        if current_node not in graph:
            raise ValueError(f"Węzeł {current_node!r} nie istnieje w grafie.")

        neighbors = list(graph.successors(current_node))
        if not neighbors:
            return None

        unvisited = [nb for nb in neighbors if nb not in visited_nodes]
        candidates = unvisited if unvisited else neighbors

        curr_z = self._node_elevation(graph.nodes[current_node])
        scores = []
        for nb in candidates:
            edge_data = graph.get_edge_data(current_node, nb) or {}
            nb_data = graph.nodes[nb]

            delta_h = self._edge_delta_h(edge_data, curr_z, nb_data)
            valley_w = 2.2 if delta_h < -1.0 else (1.3 if abs(delta_h) <= 1.0 else 0.5)

            is_water = bool(
                edge_data.get("is_stream", False)
                or edge_data.get("near_water", False)
                or nb_data.get("is_stream", False)
                or nb_data.get("near_water", False)
            )
            water_w = 2.0 if is_water else 1.0

            dist_lkp = self.calculate_distance_m(nb, lkp_node, graph) if lkp_node in graph else 0.0
            lkp_w = 1.0 if not math.isfinite(dist_lkp) else 1.0 / (1.0 + dist_lkp / 500.0)

            revisit_w = 1.0 if nb not in visited_nodes else 0.1
            scores.append(max(1e-9, revisit_w * valley_w * water_w * lkp_w))

        if rng is None:
            best_idx = max(range(len(candidates)), key=lambda i: scores[i])
            return candidates[best_idx]

        total = sum(scores)
        probs = [s / total for s in scores]
        idx = int(rng.choice(len(candidates), p=probs))
        return candidates[idx]

    @staticmethod
    def _node_elevation(node_data: dict) -> float:
        return float(node_data.get("z", node_data.get("elevation", 0.0)))

    @classmethod
    def _edge_delta_h(cls, edge_data: dict, curr_z: float, nb_data: dict) -> float:
        if "elevation_change" in edge_data:
            return float(edge_data["elevation_change"])
        return cls._node_elevation(nb_data) - curr_z
