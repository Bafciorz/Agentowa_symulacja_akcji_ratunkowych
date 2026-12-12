from functools import lru_cache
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
    QUAD_ACCESSIBLE_ATTR: str = "quad_accessible"
    MAX_BASE_SPEED_M_PER_MIN: float = 85.0
    MAX_OFF_PATH_QUAD_SLOPE_DEGREES: float = 15.0
    MAX_OFF_PATH_QUAD_FOREST_DENSITY: float = 0.35
    PATH_CACHE_MAXSIZE: int = 50000

    def __init__(
        self,
        graph_or_path: Union[nx.DiGraph, str, Path],
        max_quad_slope_deg: Optional[float] = None,
        default_weather: Optional[WeatherConditions] = None,
    ):
        if isinstance(graph_or_path, (str, Path)):
            from data.mappers.terrain_mapper import TerrainGraphMapper

            graph_path = Path(graph_or_path)
            if graph_path.suffix.lower() in (".pkl", ".pickle"):
                self.graph: nx.DiGraph = TerrainGraphMapper.load_pickle(graph_path)
            else:
                mapper = TerrainGraphMapper()
                self.graph = mapper.load_graph(str(graph_path))
        elif isinstance(graph_or_path, nx.DiGraph):
            self.graph = graph_or_path
        else:
            raise TypeError("Oczekiwano nx.DiGraph lub ścieżki do pliku grafu (.pkl / .graphml).")

        self.max_quad_slope_deg: float = (
            float(max_quad_slope_deg) if max_quad_slope_deg is not None else self.MAX_OFF_PATH_QUAD_SLOPE_DEGREES
        )
        self.weather: WeatherConditions = default_weather if default_weather is not None else WeatherConditions()
        self._find_path_cached = lru_cache(maxsize=self.PATH_CACHE_MAXSIZE)(self._compute_astar_path)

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

    def _compute_and_store_edge_constant(
        self,
        u: Union[int, str],
        v: Union[int, str],
        edge_data: Dict[str, Any],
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

    #nieużywane przy tworzeniu grafu, TerrainGraphMapper ma własną implementację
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
        val = self._compute_and_store_edge_constant(
            u,
            v,
            edge_data,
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
        self._find_path_cached.cache_clear()
        return val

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
        for u, v, edge_data in self.graph.edges(data=True):
            self._compute_and_store_edge_constant(
                u,
                v,
                edge_data,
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
        self._find_path_cached.cache_clear()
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
                edge_constant = self._compute_and_store_edge_constant(u, v, edge_data)

        if "distance_3d" in edge_data:
            dist_3d = float(edge_data["distance_3d"])
        else:
            _, _, dist_3d, _ = self._extract_geometry(u, v, edge_data)

        active_weather = weather if weather is not None else self.weather
        k_env = active_weather.env_modifier if active_weather is not None else 1.0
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
        active_weather = weather if weather is not None else self.weather
        k_env = active_weather.env_modifier if active_weather is not None else 1.0

        eff_speed_factor = max(speed_factor, 1e-6)
        v_eff = max(v_base * k_terrain * k_steep * k_env * eff_speed_factor, 0.05)

        travel_time_sec = dist_3d / v_eff
        return travel_time_sec / 60.0

    def _compute_and_store_quad_accessible(
        self,
        u: Union[int, str],
        v: Union[int, str],
        edge_data: Dict[str, Any],
    ) -> bool:
        """
        Fallback dla małych grafów testowych bez prekomputowanego atrybutu quad_accessible:
        - rzeki, zbiorniki wodne i potoki: False,
        - szlaki i mosty (on_path == True): True,
        - poza szlakiem (on_path == False): True tylko dla nachylenia <= self.max_quad_slope_deg (domyślnie 15°).
        Zapisuje wynik na krawędzi pod kluczem QUAD_ACCESSIBLE_ATTR.
        """
        edge_type = str(edge_data.get("edge_type", ""))
        if edge_type in ("river", "water_body", "stream") or bool(edge_data.get("is_stream", False)):
            result = False
        elif bool(edge_data.get("on_path", False)):
            result = True
        else:
            if "slope_degrees" in edge_data:
                slope_deg = abs(float(edge_data["slope_degrees"]))
            else:
                _, _, _, slope_s = self._extract_geometry(u, v, edge_data)
                slope_deg = abs(math.degrees(math.atan(slope_s)))
            forest_density = float(edge_data.get("forest_density", 0.0))
            result = (slope_deg <= self.max_quad_slope_deg) and (
                forest_density <= self.MAX_OFF_PATH_QUAD_FOREST_DENSITY
            )

        edge_data[self.QUAD_ACCESSIBLE_ATTR] = result
        return result

    def _has_quad_endpoints(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
    ) -> bool:
        """
        Sprawdza lokalnie w O(1), czy z węzła origin wychodzi choć jedna krawędź przejezdna dla quada
        oraz czy do węzła destination wchodzi choć jedna krawędź przejezdna dla quada.
        """
        quad_attr = self.QUAD_ACCESSIBLE_ATTR

        has_out_quad = False
        for _, v_nbr, ed in self.graph.out_edges(origin, data=True):
            qa = ed.get(quad_attr)
            if qa is None:
                qa = self._compute_and_store_quad_accessible(origin, v_nbr, ed)
            if qa:
                has_out_quad = True
                break
        if not has_out_quad:
            return False

        for u_nbr, _, ed in self.graph.in_edges(destination, data=True):
            qa = ed.get(quad_attr)
            if qa is None:
                qa = self._compute_and_store_quad_accessible(u_nbr, destination, ed)
            if qa:
                return True
        return False

    def _compute_astar_path(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        is_quad: bool = False,
    ) -> Tuple[Union[int, str], ...]:
        """Wewnętrzne wyznaczanie najkrótszej czasowo ścieżki A* (wynik jako krotka pod @lru_cache)."""
        if origin == destination:
            return (origin,)

        nodes = self.graph.nodes
        dest_data = nodes[destination]
        use_coords = "x_metric" in dest_data and "y_metric" in dest_data
        dest_x = float(dest_data["x_metric"]) if use_coords else 0.0
        dest_y = float(dest_data["y_metric"]) if use_coords else 0.0
        has_dest_z = use_coords and ("z" in dest_data)
        dest_z = float(dest_data["z"]) if has_dest_z else 0.0
        inv_max_speed = 1.0 / self.MAX_BASE_SPEED_M_PER_MIN
        hypot = math.hypot

        def heuristic(u: Any, _v: Any) -> float:
            if not use_coords:
                return 0.0
            nu = nodes[u]
            if "x_metric" not in nu or "y_metric" not in nu:
                return 0.0
            dx = float(nu["x_metric"]) - dest_x
            dy = float(nu["y_metric"]) - dest_y
            if has_dest_z and "z" in nu:
                return hypot(dx, dy, float(nu["z"]) - dest_z) * inv_max_speed
            return hypot(dx, dy) * inv_max_speed

        const_attr = self.EDGE_CONSTANT_ATTR
        quad_attr = self.QUAD_ACCESSIBLE_ATTR

        if is_quad and not self._has_quad_endpoints(origin, destination):
            raise nx.NetworkXNoPath(f"Brak przejazdu dla quada pomiędzy '{origin}' a '{destination}'.")

        def edge_weight(u: Any, v: Any, data: Dict[str, Any]) -> Optional[float]:
            if is_quad:
                qa = data.get(quad_attr)
                if qa is not None:
                    if not qa:
                        return None
                elif not self._compute_and_store_quad_accessible(u, v, data):
                    return None
            elif data.get("edge_type") in ("river", "water_body"):
                return None

            val = data.get(const_attr)
            if val is not None:
                return float(val)
            return self._compute_and_store_edge_constant(u, v, data)

        path = nx.astar_path(
            self.graph,
            origin,
            destination,
            heuristic=heuristic,
            weight=edge_weight,
        )
        return tuple(path)

    def clear_path_cache(self) -> None:
        """Czyści pamięć podręczną (@lru_cache) wyznaczonych ścieżek A*."""
        self._find_path_cached.cache_clear()

    def is_quad_accessible(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
    ) -> bool:
        """
        Sprawdza, czy istnieje przejezdna dla quada trasa pomiędzy origin a destination.
        Dla grafu z oczyszczonymi wyspami (quad_single_component=True) działa całkowicie w O(1) bez A*.
        """
        if origin not in self.graph or destination not in self.graph:
            return False
        if origin == destination:
            return True
        if not self._has_quad_endpoints(origin, destination):
            return False
        if self.graph.graph.get("quad_single_component"):
            return True
        try:
            path = self._find_path_cached(origin, destination, True)
            return len(path) > 1
        except (nx.NetworkXNoPath, nx.NodeNotFound, KeyError):
            return False

    def get_path(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        is_quad: bool = False,
        **kwargs
    ) -> List[Union[int, str]]:
        """
        Zwraca optymalną czasowo ścieżkę od origin do destination wyznaczoną algorytmem A*
        po prekomputowanych stałych czasowych krawędzi (edge_time_constant_min).
        """
        if origin not in self.graph:
            raise KeyError(f"Węzeł startowy '{origin}' nie istnieje w grafie terenu.")
        if destination not in self.graph:
            raise KeyError(f"Węzeł docelowy '{destination}' nie istnieje w grafie terenu.")
        if origin == destination:
            return [origin]

        return list(self._find_path_cached(origin, destination, bool(is_quad)))

    def get_total_time(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        speed_factor: float = 1.0,
        weather: Optional[WeatherConditions] = None,
        is_quad: bool = False,
        **kwargs
    ) -> float:
        """Zwraca łączny czas trasy [min] na bazie get_path i get_edge_travel_time."""
        if origin not in self.graph:
            raise KeyError(f"Węzeł startowy '{origin}' nie istnieje w grafie terenu.")
        if destination not in self.graph:
            raise KeyError(f"Węzeł docelowy '{destination}' nie istnieje w grafie terenu.")
        if origin == destination:
            return 0.0

        path = self._find_path_cached(origin, destination, bool(is_quad))
        if len(path) <= 1:
            return 0.0

        total_time = 0.0
        for u, v in zip(path[:-1], path[1:]):
            total_time += self.get_edge_travel_time(
                u,
                v,
                weather=weather,
                speed_factor=speed_factor,
                is_quad=is_quad,
                **kwargs,
            )
        return total_time

    # Alias dla zachowania zgodności
    get_travel_time = get_total_time
