"""
Jedno źródło prawdy dla planowania dwuetapowych tras quadowych „Park & Hike” w warstwie `routing`.
Eliminuje duplikację wyszukiwania węzła przesiadkowego `dismount_node` pomiędzy poszczególnymi
implementacjami `AbstractRoutingService`.

Źródła operacyjne:
- USDA Forest Service / La Plata County SAR & Burr et al. (2010), Med. Sci. Sports Exerc.
  (prędkość szlakowa ATV 10-25 km/h; `quad_speed_factor = 2.6` ~ 12.5 km/h na sieci `quad_accessible == True`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import get_node_xy
from src.routing.weather_conditions import WeatherConditions

NodeId = Union[int, str]


@dataclass(frozen=True)
class QuadRouteConfig:
    """
    Parametry wyszukiwania punktu przesiadkowego `dismount_node` dla taktyki „Park & Hike”.

    :param allow_park_and_hike: Czy dopuszczać częściowy podjazd quadem do `dismount_node` i dalszy marsz pieszy.
    :param min_park_and_hike_gain_min: Minimalny zysk czasowy [min] względem trasy 100% pieszej uzasadniający użycie quada.
    :param candidate_search_radius_m: Promień [m] wokół celu do zawężenia kandydatów węzłów sieci `quad_accessible`.
    :param max_dismount_candidates: Maksymalna liczba najbliższych węzłów sieci quadowej sprawdzanych przez A*.
    """

    allow_park_and_hike: bool = True
    min_park_and_hike_gain_min: float = 2.0
    candidate_search_radius_m: float = 3000.0
    max_dismount_candidates: int = 12


@dataclass(frozen=True)
class QuadRoutePlan:
    """
    Wynik zaplanowania trasy z opcjonalnym odcinkiem quadowym („Park & Hike”).

    :param use_quad: Czy użycie quada na pierwszym odcinku jest przejezdne i opłacalne czasowo.
    :param dismount_node: Węzeł pozostawienia quada (`destination` przy pełnym dojeździe lub węzeł przesiadkowy).
    :param quad_leg_time_min: Szacowany czas odcinka quadowego `origin -> dismount_node` [min].
    :param foot_leg_time_min: Szacowany czas odcinka pieszego `dismount_node -> destination` [min].
    """

    use_quad: bool
    dismount_node: Optional[NodeId] = None
    quad_leg_time_min: float = 0.0
    foot_leg_time_min: float = 0.0

    @property
    def estimated_total_time_min(self) -> float:
        """Łączny szacowany czas trasy dwuetapowej [min]."""
        return self.quad_leg_time_min + self.foot_leg_time_min


class AbstractQuadRoutePlanner(ABC):
    """Abstrakcyjny kontrakt planera tras dwuetapowych „Park & Hike” działającego na `AbstractRoutingService`."""

    @abstractmethod
    def plan_route(
        self,
        origin: NodeId,
        destination: NodeId,
        routing_service: AbstractRoutingService,
        quad_speed_factor: float,
        foot_speed_factor: float,
        weather: Optional[WeatherConditions] = None,
    ) -> QuadRoutePlan:
        """Buduje kompletny `QuadRoutePlan` (pełny dojazd quadem, „Park & Hike” z `dismount_node` lub marsz pieszy)."""
        raise NotImplementedError


class QuadRoutePlanner(AbstractQuadRoutePlanner):
    """
    Domyślny planer tras „Park & Hike” współdzielony przez wszystkie serwisy `AbstractRoutingService`.
    Używa zcache'owanego drzewa `cKDTree` węzłów sieci `quad_accessible == True` dla szybkiej pracy na grafie 95 tys. węzłów.
    """

    def __init__(self, config: Optional[QuadRouteConfig] = None) -> None:
        self.config = config or QuadRouteConfig()
        # Cache (graph_id, edge_count) -> (list_of_quad_nodes, cKDTree)
        self._quad_tree_cache: Dict[Tuple[int, int], Tuple[List[NodeId], Optional[cKDTree]]] = {}

    def _get_quad_nodes_index(
        self,
        graph: nx.DiGraph,
        routing_service: Optional[AbstractRoutingService] = None,
    ) -> Tuple[List[NodeId], Optional[cKDTree]]:
        """Buduje i cache'uje indeks przestrzenny `cKDTree` węzłów z flagą `quad_accessible == True`."""
        cache_key = (id(graph), graph.number_of_edges())
        cached = self._quad_tree_cache.get(cache_key)
        if cached is not None:
            return cached

        service_quad_nodes = getattr(routing_service, "quad_accessible_nodes", None)
        if service_quad_nodes is not None:
            quad_nodes_set = set(service_quad_nodes)
        elif graph.number_of_nodes() > 0 and all("quad_accessible" in nd for _, nd in graph.nodes(data=True)):
            quad_nodes_set = {nid for nid, nd in graph.nodes(data=True) if bool(nd.get("quad_accessible"))}
        else:
            out_q = {u for u, _, ed in graph.edges(data=True) if bool(ed.get("quad_accessible", ed.get("on_path", False)))}
            in_q = {v for _, v, ed in graph.edges(data=True) if bool(ed.get("quad_accessible", ed.get("on_path", False)))}
            quad_nodes_set = out_q & in_q

        nodes_with_xy: List[NodeId] = []
        coords: List[Tuple[float, float]] = []
        for nid in quad_nodes_set:
            xy = get_node_xy(graph, nid)
            if xy is not None:
                nodes_with_xy.append(nid)
                coords.append(xy)

        tree = cKDTree(np.asarray(coords, dtype=float)) if coords else None
        result = (nodes_with_xy, tree)
        self._quad_tree_cache[cache_key] = result
        return result

    def _find_best_dismount_node(
        self,
        origin: NodeId,
        destination: NodeId,
        routing_service: AbstractRoutingService,
        quad_speed_factor: float,
        foot_speed_factor: float,
        weather: Optional[WeatherConditions] = None,
    ) -> Optional[NodeId]:
        """
        Prywatny krok pomocniczy wyznaczający optymalny węzeł przesiadkowy `dismount_node` w otoczeniu celu
        minimalizujący łączny czas `T_quad(origin -> d*) + T_foot(d* -> destination)`.
        """
        if origin == destination:
            return None

        if routing_service.is_quad_accessible(origin, destination):
            return destination

        if not self.config.allow_park_and_hike:
            return None

        graph = getattr(routing_service, "graph", None)
        if graph is None or origin not in graph or destination not in graph:
            return None

        # Sprawdź w O(1) po fladze węzła / zbiorze węzłów quadowych, czy z origin w ogóle da się wyjechać quadem
        service_quad_nodes = getattr(routing_service, "quad_accessible_nodes", None)
        if service_quad_nodes is not None:
            if origin not in service_quad_nodes:
                return None
        elif "quad_accessible" in graph.nodes[origin]:
            if not bool(graph.nodes[origin]["quad_accessible"]):
                return None
        else:
            has_quad_exit = any(
                bool(ed.get("quad_accessible", ed.get("on_path", False)))
                for _, _, ed in graph.out_edges(origin, data=True)
            )
            if not has_quad_exit:
                return None

        dest_xy = get_node_xy(graph, destination)
        quad_nodes, tree = self._get_quad_nodes_index(graph, routing_service=routing_service)
        if not quad_nodes:
            return None

        candidates: List[NodeId] = []
        if dest_xy is not None and tree is not None:
            k = min(len(quad_nodes), max(1, int(self.config.max_dismount_candidates)))
            dists, idxs = tree.query([dest_xy[0], dest_xy[1]], k=k)
            if k == 1:
                dists_iter = [float(dists)]
                idxs_iter = [int(idxs)]
            else:
                dists_iter = [float(d) for d in dists]
                idxs_iter = [int(i) for i in idxs]
            for d_m, idx in zip(dists_iter, idxs_iter):
                if d_m <= self.config.candidate_search_radius_m:
                    cand = quad_nodes[idx]
                    if cand != origin:
                        candidates.append(cand)
        else:
            candidates = [n for n in quad_nodes if n != origin][: self.config.max_dismount_candidates]

        # Dodatkowo sprawdź wyłącznie ostatni węzeł quadowy przed zejściem z drogi na najkrótszej ścieżce pieszej
        try:
            foot_path = routing_service.get_path(
                origin, destination, speed_factor=foot_speed_factor, weather=weather, is_quad=False
            )
            last_quad_prefix: Optional[NodeId] = None
            for u, v in zip(foot_path[:-1], foot_path[1:]):
                ed = graph.get_edge_data(u, v) or {}
                if bool(ed.get("quad_accessible", ed.get("on_path", False))):
                    if v != origin:
                        last_quad_prefix = v
                else:
                    break
            if last_quad_prefix is not None and last_quad_prefix not in candidates:
                candidates.append(last_quad_prefix)
        except Exception:
            pass

        best_node: Optional[NodeId] = None
        best_total_time = math.inf

        for cand in candidates:
            if not routing_service.is_quad_accessible(origin, cand):
                continue
            try:
                t_quad = routing_service.get_total_time(
                    origin, cand, speed_factor=quad_speed_factor, weather=weather, is_quad=True
                )
                t_foot = routing_service.get_total_time(
                    cand, destination, speed_factor=foot_speed_factor, weather=weather, is_quad=False
                )
            except Exception:
                continue
            total = t_quad + t_foot
            if total < best_total_time:
                best_total_time = total
                best_node = cand

        return best_node

    def plan_route(
        self,
        origin: NodeId,
        destination: NodeId,
        routing_service: AbstractRoutingService,
        quad_speed_factor: float,
        foot_speed_factor: float,
        weather: Optional[WeatherConditions] = None,
    ) -> QuadRoutePlan:
        """
        Porównuje czas pełnego marszu pieszego z dojazdem quadem (pełnym lub dwuetapowym „Park & Hike”)
        i zwraca optymalny `QuadRoutePlan`.
        """
        if origin == destination:
            return QuadRoutePlan(use_quad=False, dismount_node=None, quad_leg_time_min=0.0, foot_leg_time_min=0.0)

        t_foot_only = routing_service.get_total_time(
            origin, destination, speed_factor=max(foot_speed_factor, 1e-6), weather=weather, is_quad=False
        )

        dismount = self._find_best_dismount_node(
            origin=origin,
            destination=destination,
            routing_service=routing_service,
            quad_speed_factor=max(quad_speed_factor, 1e-6),
            foot_speed_factor=max(foot_speed_factor, 1e-6),
            weather=weather,
        )
        if dismount is None:
            return QuadRoutePlan(
                use_quad=False,
                dismount_node=None,
                quad_leg_time_min=0.0,
                foot_leg_time_min=t_foot_only,
            )

        t_quad_leg = routing_service.get_total_time(
            origin, dismount, speed_factor=max(quad_speed_factor, 1e-6), weather=weather, is_quad=True
        )
        t_foot_leg = (
            0.0
            if dismount == destination
            else routing_service.get_total_time(
                dismount, destination, speed_factor=max(foot_speed_factor, 1e-6), weather=weather, is_quad=False
            )
        )
        total_with_quad = t_quad_leg + t_foot_leg

        # Pełny dojazd pod cel wybieramy zawsze gdy jest szybszy; dla Park & Hike wymagamy min. zysku czasowego
        required_gain = 0.0 if dismount == destination else self.config.min_park_and_hike_gain_min
        if (t_foot_only - total_with_quad) >= required_gain and total_with_quad < t_foot_only:
            return QuadRoutePlan(
                use_quad=True,
                dismount_node=dismount,
                quad_leg_time_min=t_quad_leg,
                foot_leg_time_min=t_foot_leg,
            )

        return QuadRoutePlan(
            use_quad=False,
            dismount_node=None,
            quad_leg_time_min=0.0,
            foot_leg_time_min=t_foot_only,
        )
