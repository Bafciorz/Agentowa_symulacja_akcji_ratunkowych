import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import networkx as nx

from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions


class TerrainRoutingService(AbstractRoutingService):
    """
    Serwis trasowania po grafie DEM / szlaków (Campbell & Sullivan).

    Stałe krawędzi u -> v (zapisywane przez precompute_edge_constant):
        - Geometria odcinka: distance_3d, slope_ratio.
        - Parametry nawierzchni z grafu: on_path, eta_roughness, steep_slope_factor.
        - Bazowa krzywa Lorentza (c, theta_0, w, d, e) i off_path_factor -> edge_time_constant_min.
    Zmienne dynamiczne (przekazywane w locie do get_edge_travel_time):
        - weather (WeatherConditions), speed_factor.
    """

    DEFAULT_C: float = 1.15
    DEFAULT_THETA_0: float = -2.6
    DEFAULT_W: float = 14.5
    DEFAULT_D: float = 0.22
    DEFAULT_E: float = -0.0018
    DEFAULT_OFF_PATH_FACTOR: float = 0.67
    DEFAULT_STEEP_SLOPE_FACTOR: float = 1.0

    EDGE_CONSTANT_ATTR: str = "edge_time_constant_min"

    def __init__(self, graph_or_path: Union[nx.DiGraph, str, Path]):
        if isinstance(graph_or_path, (str, Path)):
            from data.mappers.terrain_mapper import TerrainGraphMapper

            mapper = TerrainGraphMapper()
            self.graph: nx.DiGraph = mapper.load_graph(str(graph_or_path))
        elif isinstance(graph_or_path, nx.DiGraph):
            self.graph = graph_or_path
        else:
            raise TypeError("Oczekiwano nx.DiGraph lub ścieżki do pliku grafu GraphML.")

    def _validate_and_get_edge(self, u: Union[int, str], v: Union[int, str]) -> Dict[str, Any]:
        """Sprawdza istnienie węzłów u, v oraz krawędzi u -> v."""
        if u not in self.graph:
            raise KeyError(f"Węzeł startowy '{u}' nie istnieje w grafie terenu.")
        if v not in self.graph:
            raise KeyError(f"Węzeł docelowy '{v}' nie istnieje w grafie terenu.")
        if not self.graph.has_edge(u, v):
            raise ValueError(f"Węzły '{u}' oraz '{v}' nie leżą obok siebie (brak bezpośredniej krawędzi)!")
        return self.graph.get_edge_data(u, v)

    def _extract_geometry(
        self,
        u: Union[int, str],
        v: Union[int, str],
        edge_data: Dict[str, Any],
    ) -> Tuple[float, float, float, float]:
        """Zwraca (dist_2d_safe, delta_h, dist_3d, slope_s) dla krawędzi u -> v."""
        if "distance_2d" in edge_data and "elevation_change" in edge_data:
            dist_2d = float(edge_data["distance_2d"])
            delta_h = float(edge_data["elevation_change"])
        else:
            u_node = self.graph.nodes[u]
            v_node = self.graph.nodes[v]
            dx = float(v_node.get("x_metric", v_node.get("x", 0.0))) - float(u_node.get("x_metric", u_node.get("x", 0.0)))
            dy = float(v_node.get("y_metric", v_node.get("y", 0.0))) - float(u_node.get("y_metric", u_node.get("y", 0.0)))
            dist_2d = math.hypot(dx, dy)
            delta_h = float(v_node.get("z", 0.0)) - float(u_node.get("z", 0.0))

        dist_2d_safe = max(dist_2d, 1e-6)
        dist_3d = math.sqrt(dist_2d_safe**2 + delta_h**2)
        slope_s = delta_h / dist_2d_safe
        return dist_2d_safe, delta_h, dist_3d, slope_s

    @staticmethod
    def _lorentz_base_speed(
        theta_deg: float,
        c: float,
        theta_0: float,
        w: float,
        d: float,
        e: float,
    ) -> float:
        """Prędkość bazowa [m/s] z krzywej Lorentza."""
        v_base = (c / (1.0 + ((theta_deg - theta_0) / w) ** 2)) + d + e * theta_deg
        return max(v_base, 0.08)

    def precompute_edge_constant(
        self,
        u: Union[int, str],
        v: Union[int, str],
        on_path: bool = True,
        eta_roughness: float = 1.0,
        c: float = DEFAULT_C,
        theta_0: float = DEFAULT_THETA_0,
        w: float = DEFAULT_W,
        d: float = DEFAULT_D,
        e: float = DEFAULT_E,
        off_path_factor: float = DEFAULT_OFF_PATH_FACTOR,
        steep_slope_factor: float = DEFAULT_STEEP_SLOPE_FACTOR,
    ) -> float:
        """
        Wylicza stałą czasową krawędzi u -> v [min] z geometrii (dist_3d, slope_ratio),
        nawierzchni grafu (on_path, eta_roughness, steep_slope_factor) oraz krzywej Lorentza,
        i zapisuje ją na krawędzi pod kluczem EDGE_CONSTANT_ATTR.
        """
        edge_data = self._validate_and_get_edge(u, v)
        _, _, dist_3d, slope_s = self._extract_geometry(u, v, edge_data)

        actual_on_path = bool(edge_data.get("on_path", on_path))
        actual_roughness = max(1.0, float(edge_data.get("eta_roughness", eta_roughness)))
        edge_steep = float(edge_data.get("steep_slope_factor", steep_slope_factor))

        theta_deg = math.degrees(math.atan(slope_s))
        v_base = self._lorentz_base_speed(theta_deg, c, theta_0, w, d, e)
        k_terrain = 1.0 if actual_on_path else (off_path_factor / actual_roughness)
        k_steep = edge_steep if abs(slope_s) > 0.27 else 1.0

        v_edge_base = max(v_base * k_terrain * k_steep, 1e-9)
        edge_time_constant = (dist_3d / v_edge_base) / 60.0

        edge_data[self.EDGE_CONSTANT_ATTR] = edge_time_constant
        edge_data.setdefault("distance_3d", dist_3d)
        edge_data.setdefault("slope_ratio", slope_s)

        return edge_time_constant

    def precompute_all_edges(
        self,
        on_path: bool = True,
        eta_roughness: float = 1.0,
        c: float = DEFAULT_C,
        theta_0: float = DEFAULT_THETA_0,
        w: float = DEFAULT_W,
        d: float = DEFAULT_D,
        e: float = DEFAULT_E,
        off_path_factor: float = DEFAULT_OFF_PATH_FACTOR,
        steep_slope_factor: float = DEFAULT_STEEP_SLOPE_FACTOR,
    ) -> int:
        """Wylicza i zapisuje stałą czasową dla wszystkich krawędzi grafu. Zwraca ich liczbę."""
        count = 0
        for u, v in self.graph.edges():
            self.precompute_edge_constant(
                u,
                v,
                on_path=on_path,
                eta_roughness=eta_roughness,
                c=c,
                theta_0=theta_0,
                w=w,
                d=d,
                e=e,
                off_path_factor=off_path_factor,
                steep_slope_factor=steep_slope_factor,
            )
            count += 1
        return count

    def get_edge_travel_time(
        self,
        u: Union[int, str],
        v: Union[int, str],
        weather: Optional[WeatherConditions] = None,
        speed_factor: float = 1.0,
        edge_constant: Optional[float] = None,
        **kwargs
    ) -> float:
        """
        Zwraca czas przejścia u -> v [min] na podstawie stałej krawędzi (edge_time_constant_min)
        oraz zmiennych dynamicznych: weather i speed_factor.
        """
        edge_data = self._validate_and_get_edge(u, v)

        if edge_constant is None:
            edge_constant = edge_data.get(self.EDGE_CONSTANT_ATTR)
            if edge_constant is None:
                edge_constant = self.precompute_edge_constant(u, v)

        if "distance_3d" in edge_data:
            dist_3d = float(edge_data["distance_3d"])
        else:
            _, _, dist_3d, _ = self._extract_geometry(u, v, edge_data)

        k_env = weather.env_modifier if hasattr(weather, "env_modifier") else 1.0
        eff_speed_factor = max(speed_factor, 1e-6)

        total_modifier = k_env * eff_speed_factor
        max_time_min = dist_3d / 3.0  # limit 0.05 m/s (3.0 m/min)

        if total_modifier <= 0.0:
            return max_time_min

        return min(float(edge_constant) / total_modifier, max_time_min)

    def get_edge_travel_time_legacy(
        self,
        u: Union[int, str],
        v: Union[int, str],
        on_path: bool = True,
        eta_roughness: float = 1.0,
        weather: Optional[WeatherConditions] = None,
        speed_factor: float = 1.0,
        c: float = DEFAULT_C,
        theta_0: float = DEFAULT_THETA_0,
        w: float = DEFAULT_W,
        d: float = DEFAULT_D,
        e: float = DEFAULT_E,
        off_path_factor: float = DEFAULT_OFF_PATH_FACTOR,
        steep_slope_factor: float = DEFAULT_STEEP_SLOPE_FACTOR,
        **kwargs
    ) -> float:
        """Wersja legacy: wylicza czas przejścia u -> v [min] od zera bez stałej na krawędzi."""
        edge_data = self._validate_and_get_edge(u, v)
        _, _, dist_3d, slope_s = self._extract_geometry(u, v, edge_data)

        actual_on_path = bool(edge_data.get("on_path", on_path))
        actual_roughness = max(1.0, float(edge_data.get("eta_roughness", eta_roughness)))
        edge_steep = float(edge_data.get("steep_slope_factor", steep_slope_factor))

        theta_deg = math.degrees(math.atan(slope_s))
        v_base = self._lorentz_base_speed(theta_deg, c, theta_0, w, d, e)

        k_terrain = 1.0 if actual_on_path else (off_path_factor / actual_roughness)
        k_steep = edge_steep if abs(slope_s) > 0.27 else 1.0
        k_env = weather.env_modifier if hasattr(weather, "env_modifier") else 1.0

        eff_speed_factor = max(speed_factor, 1e-6)
        v_eff = max(v_base * k_terrain * k_steep * k_env * eff_speed_factor, 0.05)

        travel_time_sec = dist_3d / v_eff
        return travel_time_sec / 60.0

    def get_path(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        **kwargs
    ) -> List[Union[int, str]]:
        """Zwraca ścieżkę od origin do destination (do implementacji A*)."""
        pass

    def get_total_time(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        **kwargs
    ) -> float:
        """Zwraca łączny czas trasy na bazie get_path i get_edge_travel_time (do implementacji)."""
        pass

    # Alias dla zachowania zgodności
    get_travel_time = get_total_time
