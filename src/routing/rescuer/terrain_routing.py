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
    PATH_CACHE_MAXSIZE: int = 300000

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
        self._cache_generation: int = 0
        self._coords_xy: Dict[Any, Tuple[float, float]] = {}
        self._coords_xyz: Dict[Any, Tuple[float, float, float]] = {}
        self._coords_indexed_nodes: int = -1
        self._quad_nodes: set[Any] = set()
        self._quad_indexed_signature: Tuple[int, int] = (-1, -1)
        self._find_path_cached = lru_cache(maxsize=self.PATH_CACHE_MAXSIZE)(self._compute_astar_path)
        self._path_stats_cached = lru_cache(maxsize=self.PATH_CACHE_MAXSIZE)(self._compute_path_time_stats)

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
        self.clear_path_cache()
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
        self.clear_path_cache()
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

    def _ensure_quad_nodes_index(self) -> set[Any]:
        """
        Buduje i synchronizuje zbiór węzłów przejezdnych dla quada (`quad_accessible == True` na węźle).

        Węzeł uznajemy za dostępny dla quada wyłącznie wtedy, gdy posiada co najmniej jedną przejezdną
        krawędź wchodzącą ORAZ co najmniej jedną przejezdną krawędź wychodzącą (eliminacja jednostronnych
        pułapek bez możliwości powrotu pojazdu do bazy). Dla starszych grafów `.pkl` lub ręcznych grafów
        testowych bez atrybutu na węzłach wylicza i zapisuje flagę `quad_accessible` na każdym węźle.
        """
        sig = (self.graph.number_of_nodes(), self.graph.number_of_edges())
        if self._quad_indexed_signature == sig:
            return self._quad_nodes

        quad_attr = self.QUAD_ACCESSIBLE_ATTR
        nodes_view = self.graph.nodes(data=True)
        if sig[0] > 0 and all(quad_attr in nd for _, nd in nodes_view):
            valid_nodes = {nid for nid, nd in nodes_view if bool(nd.get(quad_attr))}
        else:
            out_quad: set[Any] = set()
            in_quad: set[Any] = set()
            for u_nbr, v_nbr, ed in self.graph.edges(data=True):
                qa = ed.get(quad_attr)
                if qa is None:
                    qa = self._compute_and_store_quad_accessible(u_nbr, v_nbr, ed)
                if qa:
                    out_quad.add(u_nbr)
                    in_quad.add(v_nbr)
            valid_nodes = out_quad & in_quad
            for nid, nd in nodes_view:
                nd[quad_attr] = nid in valid_nodes

        self._quad_nodes = valid_nodes
        self._quad_indexed_signature = sig
        return self._quad_nodes

    @property
    def quad_accessible_nodes(self) -> set[Any]:
        """Zwraca zbiór węzłów grafu posiadających dwukierunkową dostępność dla quada (O(1) po indeksacji)."""
        return self._ensure_quad_nodes_index()

    def _ensure_coords_index(self) -> None:
        """
        Buduje płaski słownik współrzędnych metrycznych węzłów (x, y) oraz (x, y, z),
        eliminując narzut `self.graph.nodes[u]` (NetworkX NodeView) wewnątrz heurystyki A*.
        """
        n_count = self.graph.number_of_nodes()
        if self._coords_indexed_nodes == n_count:
            return
        xy_map: Dict[Any, Tuple[float, float]] = {}
        xyz_map: Dict[Any, Tuple[float, float, float]] = {}
        for nid, ndata in self.graph.nodes(data=True):
            if "x_metric" in ndata and "y_metric" in ndata:
                xm = float(ndata["x_metric"])
                ym = float(ndata["y_metric"])
                xy_map[nid] = (xm, ym)
                if "z" in ndata:
                    xyz_map[nid] = (xm, ym, float(ndata["z"]))
        self._coords_xy = xy_map
        self._coords_xyz = xyz_map
        self._coords_indexed_nodes = n_count

    def _compute_astar_path(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        is_quad: bool = False,
    ) -> Tuple[Union[int, str], ...]:
        """Wewnętrzne wyznaczanie najkrótszej czasowo ścieżki A* (wynik jako krotka pod @lru_cache)."""
        if origin == destination:
            return (origin,)

        self._ensure_coords_index()
        dest_xyz = self._coords_xyz.get(destination)
        dest_xy = self._coords_xy.get(destination)
        inv_max_speed = 1.0 / self.MAX_BASE_SPEED_M_PER_MIN
        hypot = math.hypot

        if dest_xyz is not None:
            dest_x, dest_y, dest_z = dest_xyz
            xyz_get = self._coords_xyz.get
            xy_get = self._coords_xy.get

            def heuristic(u: Any, _v: Any) -> float:
                pt3 = xyz_get(u)
                if pt3 is not None:
                    return hypot(pt3[0] - dest_x, pt3[1] - dest_y, pt3[2] - dest_z) * inv_max_speed
                pt2 = xy_get(u)
                if pt2 is not None:
                    return hypot(pt2[0] - dest_x, pt2[1] - dest_y) * inv_max_speed
                return 0.0

        elif dest_xy is not None:
            dest_x, dest_y = dest_xy
            xy_get = self._coords_xy.get

            def heuristic(u: Any, _v: Any) -> float:
                pt2 = xy_get(u)
                if pt2 is not None:
                    return hypot(pt2[0] - dest_x, pt2[1] - dest_y) * inv_max_speed
                return 0.0

        else:
            def heuristic(_u: Any, _v: Any) -> float:
                return 0.0

        const_attr = self.EDGE_CONSTANT_ATTR
        compute_const = self._compute_and_store_edge_constant

        if is_quad:
            quad_nodes = self._ensure_quad_nodes_index()
            if origin not in quad_nodes or destination not in quad_nodes:
                raise nx.NetworkXNoPath(f"Brak przejazdu dla quada pomiędzy '{origin}' a '{destination}'.")
            quad_attr = self.QUAD_ACCESSIBLE_ATTR
            compute_qa = self._compute_and_store_quad_accessible

            def edge_weight(u: Any, v: Any, data: Dict[str, Any]) -> Optional[float]:
                if v not in quad_nodes:
                    return None
                qa = data.get(quad_attr)
                if qa is not None:
                    if not qa:
                        return None
                elif not compute_qa(u, v, data):
                    return None
                val = data.get(const_attr)
                return val if val is not None else compute_const(u, v, data)

        else:
            blocked_water = ("river", "water_body")

            def edge_weight(u: Any, v: Any, data: Dict[str, Any]) -> Optional[float]:
                if data.get("edge_type") in blocked_water:
                    return None
                val = data.get(const_attr)
                return val if val is not None else compute_const(u, v, data)

        path = nx.astar_path(
            self.graph,
            origin,
            destination,
            heuristic=heuristic,
            weight=edge_weight,
        )
        return tuple(path)

    def _compute_path_time_stats(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        is_quad: bool = False,
    ) -> Tuple[float, float, Tuple[Tuple[float, float], ...]]:
        """
        Prekomputuje statyczne parametry czasowe całej ścieżki A* (pod @lru_cache):
        - `sum_const`: suma `edge_time_constant_min` po wszystkich krawędziach ścieżki,
        - `cap_threshold`: próg `max(edge_const / (dist_3d / 3.0))`, powyżej którego żadna krawędź
          nie wpada w ograniczenie prędkości minimalnej 0.05 m/s -> czas całej ścieżki liczy się w O(1),
        - `pairs`: krotka `(edge_const, max_time_min)` używana wyłącznie w ekstremalnych warunkach pogodowych.
        """
        path = self._find_path_cached(origin, destination, is_quad)
        if len(path) <= 1:
            return 0.0, 0.0, ()

        const_attr = self.EDGE_CONSTANT_ATTR
        adj = self.graph._adj
        sum_const = 0.0
        cap_threshold = 0.0
        pairs: List[Tuple[float, float]] = []

        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            edge_data = adj[u][v]
            edge_const = edge_data.get(const_attr)
            if edge_const is None:
                c_val = float(self._compute_and_store_edge_constant(u, v, edge_data))
            else:
                c_val = float(edge_const)

            if "distance_3d" in edge_data:
                dist_3d = float(edge_data["distance_3d"])
            else:
                _, _, dist_3d, _ = self._extract_geometry(u, v, edge_data)

            max_t = dist_3d / 3.0
            sum_const += c_val
            if max_t > 0.0:
                ratio = c_val / max_t
                if ratio > cap_threshold:
                    cap_threshold = ratio
            else:
                cap_threshold = math.inf
            pairs.append((c_val, max_t))

        return sum_const, cap_threshold, tuple(pairs)

    def clear_path_cache(self) -> None:
        """Czyści pamięć podręczną (@lru_cache) wyznaczonych ścieżek A* i ich sum czasowych."""
        self._find_path_cached.cache_clear()
        self._path_stats_cached.cache_clear()
        self._coords_indexed_nodes = -1
        self._quad_indexed_signature = (-1, -1)
        self._cache_generation += 1

    def is_quad_accessible(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
    ) -> bool:
        """
        Sprawdza, czy istnieje przejezdna dla quada trasa pomiędzy origin a destination.
        Wykorzystuje flagę węzłową `quad_accessible` (zbiór `_quad_nodes` w O(1)); dla grafu
        z oczyszczonymi wyspami (quad_single_component=True) działa całkowicie w O(1) bez A*.
        """
        if origin not in self.graph or destination not in self.graph:
            return False
        if origin == destination:
            return True
        quad_nodes = self._ensure_quad_nodes_index()
        if origin not in quad_nodes or destination not in quad_nodes:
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

        if kwargs.get("edge_constant") is not None:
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

        sum_const, cap_threshold, pairs = self._path_stats_cached(origin, destination, bool(is_quad))
        if not pairs:
            return 0.0

        active_weather = weather if weather is not None else self.weather
        k_env = active_weather.env_modifier if active_weather is not None else 1.0
        total_modifier = k_env * max(speed_factor, 1e-6)

        if total_modifier <= 0.0:
            return sum(max_t for _, max_t in pairs)
        if total_modifier >= cap_threshold:
            return sum_const / total_modifier

        inv_mod = 1.0 / total_modifier
        return sum(min(c_e * inv_mod, max_t) for c_e, max_t in pairs)

    # Alias dla zachowania zgodności
    get_travel_time = get_total_time
