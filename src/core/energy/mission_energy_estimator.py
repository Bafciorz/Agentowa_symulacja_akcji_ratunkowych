"""
Serwis estymacji kosztu energetycznego odcinków, ścieżek i pełnych misji (`MissionEnergyEstimator`).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional, Sequence, Tuple

from src.core.energy.energy_interface import (
    AbstractMissionEnergyEstimator,
    AbstractRescuerMetabolicModel,
    NodeId,
    RescuerActivityMode,
)
from src.core.energy.metabolic_model import PandolfRescuerMetabolicModel
from src.core.evacuation.evacuation_interface import EvacuationKinematicsConfig
from src.routing.rescuer.quad_route_planner import AbstractQuadRoutePlanner, QuadRoutePlanner
from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import EdgeGeometry, extract_edge_geometry
from src.routing.weather_conditions import WeatherConditions


class MissionEnergyEstimator(AbstractMissionEnergyEstimator):
    """
    Łączy `AbstractRescuerMetabolicModel` z `AbstractRoutingService` (z automatycznym fallbackiem
    płaskiej geometrii dla abstrakcyjnych serwisów testowych `MockRoutingService` bez grafu `nx.DiGraph`).
    """

    MAX_ROUTE_ENERGY_CACHE_SIZE: int = 131072

    def __init__(
        self,
        metabolic_model: Optional[AbstractRescuerMetabolicModel] = None,
        quad_route_planner: Optional[AbstractQuadRoutePlanner] = None,
    ) -> None:
        self.metabolic_model: AbstractRescuerMetabolicModel = metabolic_model or PandolfRescuerMetabolicModel()
        self.quad_route_planner: AbstractQuadRoutePlanner = quad_route_planner or QuadRoutePlanner()
        self._route_kj_cache: "OrderedDict[Tuple[Any, ...], float]" = OrderedDict()

    def _resolve_edge_geometry(
        self,
        u: NodeId,
        v: NodeId,
        duration_min: float,
        routing_service: AbstractRoutingService,
        fraction: float = 1.0,
    ) -> EdgeGeometry:
        """
        Pobiera geometrię krawędzi `(u, v)` z `routing_service.graph` (skalując dystanse przez `fraction`
        dla przerwań w połowie krawędzi) lub wylicza zastępczą płaską geometrię dla `MockRoutingService`.
        """
        frac = max(0.0, min(1.0, float(fraction)))
        graph = getattr(routing_service, "graph", None)
        if graph is not None and graph.has_edge(u, v):
            base_geom = extract_edge_geometry(graph, u, v)
            if frac >= 1.0 - 1e-12:
                return base_geom
            return EdgeGeometry(
                dist_2d_m=max(1e-6, base_geom.dist_2d_m * frac),
                dist_3d_m=max(1e-6, base_geom.dist_3d_m * frac),
                delta_h_m=base_geom.delta_h_m * frac,
                on_path=base_geom.on_path,
                eta_roughness=base_geom.eta_roughness,
            )

        # Fallback dla serwisów testowych bez grafu (np. MockRoutingService): płaski szlak przy 1.333 m/s
        eff_dur_sec = max(0.0, float(duration_min) * frac * 60.0)
        dist_m = max(1e-6, self.metabolic_model.physiology.nominal_flat_speed_m_s * eff_dur_sec)
        return EdgeGeometry(
            dist_2d_m=dist_m,
            dist_3d_m=dist_m,
            delta_h_m=0.0,
            on_path=True,
            eta_roughness=1.0,
        )

    def calculate_edge_traversal_kj(
        self,
        u: NodeId,
        v: NodeId,
        duration_min: float,
        routing_service: AbstractRoutingService,
        total_load_kg: float,
        is_quad_mounted: bool = False,
        weather: Optional[WeatherConditions] = None,
        fraction: float = 1.0,
    ) -> float:
        """Wylicza koszt energetyczny [kJ] pokonania krawędzi `u -> v` (lub jej ułamka `fraction` przy Interrupt)."""
        frac = max(0.0, min(1.0, float(fraction)))
        eff_duration_min = max(0.0, float(duration_min) * frac)
        if eff_duration_min <= 0.0:
            return 0.0

        active_weather = weather if weather is not None else getattr(routing_service, "weather", None)
        if is_quad_mounted:
            return self.metabolic_model.calculate_atv_riding_energy_kj(
                duration_min=eff_duration_min,
                weather=active_weather,
            )

        geom = self._resolve_edge_geometry(u, v, duration_min, routing_service, fraction=frac)
        return self.metabolic_model.calculate_walking_energy_kj(
            geometry=geom,
            duration_min=eff_duration_min,
            total_load_kg=total_load_kg,
            weather=active_weather,
        )

    def estimate_path_kj(
        self,
        path: Sequence[NodeId],
        routing_service: AbstractRoutingService,
        speed_factor: float,
        total_load_kg: float,
        is_quad_mounted: bool = False,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Szacuje łączny wydatek energii [kJ] na całej ścieżce węzłów."""
        if len(path) <= 1:
            return 0.0

        active_weather = weather if weather is not None else getattr(routing_service, "weather", None)
        total_kj = 0.0
        for u, v in zip(path[:-1], path[1:]):
            t_edge = routing_service.get_edge_travel_time(
                u,
                v,
                weather=active_weather,
                speed_factor=max(speed_factor, 1e-6),
                is_quad=is_quad_mounted,
            )
            total_kj += self.calculate_edge_traversal_kj(
                u=u,
                v=v,
                duration_min=t_edge,
                routing_service=routing_service,
                total_load_kg=total_load_kg,
                is_quad_mounted=is_quad_mounted,
                weather=active_weather,
                fraction=1.0,
            )
        return total_kj

    def _safe_path(
        self,
        origin: NodeId,
        destination: NodeId,
        routing_service: AbstractRoutingService,
        speed_factor: float,
        is_quad: bool = False,
    ) -> Sequence[NodeId]:
        if origin == destination:
            return [origin]
        try:
            return routing_service.get_path(
                origin,
                destination,
                speed_factor=max(speed_factor, 1e-6),
                is_quad=is_quad,
            )
        except Exception:
            if is_quad:
                try:
                    return routing_service.get_path(
                        origin,
                        destination,
                        speed_factor=max(speed_factor, 1e-6),
                        is_quad=False,
                    )
                except Exception:
                    return [origin]
            return [origin]

    def _estimate_cached_route_kj(
        self,
        origin: NodeId,
        destination: NodeId,
        routing_service: AbstractRoutingService,
        speed_factor: float,
        total_load_kg: float,
        is_quad_mounted: bool = False,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """
        Wylicza koszt energetyczny [kJ] najkrótszej trasy `origin -> destination` z pamięcią podręczną LRU
        dla serwisów grafowych (eliminuje wielokrotne sumowanie setek krawędzi Pandolfa dla tych samych par).
        """
        if origin == destination:
            return 0.0

        eff_speed = max(float(speed_factor), 1e-6)
        active_weather = weather if weather is not None else getattr(routing_service, "weather", None)
        graph = getattr(routing_service, "graph", None)

        if graph is None:
            path = self._safe_path(origin, destination, routing_service, eff_speed, is_quad=is_quad_mounted)
            return self.estimate_path_kj(
                path,
                routing_service,
                eff_speed,
                total_load_kg,
                is_quad_mounted=is_quad_mounted,
                weather=active_weather,
            )

        weather_sig = (
            (
                round(float(active_weather.rain_mm_h), 3),
                round(float(active_weather.snow_cm), 3),
                round(float(active_weather.wind_kmh), 3),
                round(float(active_weather.visibility_m), 1),
            )
            if active_weather is not None
            else None
        )
        cache_key = (
            id(routing_service),
            getattr(routing_service, "_cache_generation", 0),
            origin,
            destination,
            bool(is_quad_mounted),
            round(eff_speed, 6),
            round(float(total_load_kg), 4),
            weather_sig,
        )

        cached = self._route_kj_cache.get(cache_key)
        if cached is not None:
            self._route_kj_cache.move_to_end(cache_key)
            return cached

        path = self._safe_path(origin, destination, routing_service, eff_speed, is_quad=is_quad_mounted)
        val = self.estimate_path_kj(
            path,
            routing_service,
            eff_speed,
            total_load_kg,
            is_quad_mounted=is_quad_mounted,
            weather=active_weather,
        )
        self._route_kj_cache[cache_key] = val
        if len(self._route_kj_cache) > self.MAX_ROUTE_ENERGY_CACHE_SIZE:
            self._route_kj_cache.popitem(last=False)
        return val

    def estimate_return_to_base_kj(
        self,
        current_node: NodeId,
        home_base_node: NodeId,
        routing_service: AbstractRoutingService,
        foot_speed_factor: float,
        total_load_kg: float,
        parked_quad_node: Optional[NodeId] = None,
        is_currently_mounted: bool = False,
        quad_speed_factor: float = 2.6,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Szacuje koszt energetyczny [kJ] powrotu z bieżącego węzła (i przez ew. `parked_quad_node`) do bazy."""
        if parked_quad_node is not None and not is_currently_mounted:
            e_foot = self._estimate_cached_route_kj(
                current_node,
                parked_quad_node,
                routing_service,
                foot_speed_factor,
                total_load_kg,
                is_quad_mounted=False,
                weather=weather,
            )
            quad_home_ok = routing_service.is_quad_accessible(parked_quad_node, home_base_node)
            e_home = self._estimate_cached_route_kj(
                parked_quad_node,
                home_base_node,
                routing_service,
                quad_speed_factor if quad_home_ok else foot_speed_factor,
                total_load_kg,
                is_quad_mounted=quad_home_ok,
                weather=weather,
            )
            return e_foot + e_home

        use_quad = bool(is_currently_mounted and routing_service.is_quad_accessible(current_node, home_base_node))
        eff_speed = quad_speed_factor if use_quad else foot_speed_factor
        return self._estimate_cached_route_kj(
            current_node,
            home_base_node,
            routing_service,
            eff_speed,
            total_load_kg,
            is_quad_mounted=use_quad,
            weather=weather,
        )

    def _estimate_outbound_leg_kj(
        self,
        start_node: NodeId,
        target_node: NodeId,
        routing_service: AbstractRoutingService,
        foot_speed_factor: float,
        outbound_load_kg: float,
        weather: Optional[WeatherConditions] = None,
        is_quad_mounted: bool = False,
        quad_speed_factor: float = 2.6,
    ) -> Tuple[float, bool, Optional[NodeId]]:
        """
        Szacuje koszt energetyczny [kJ] samego dojścia/dojazdu z `start_node` do `target_node`
        (z uwzględnieniem pełnego ATV oraz Park & Hike).

        Zwraca `(e_outbound_kj, outbound_full_quad, park_and_hike_dismount)`.
        """
        active_weather = weather if weather is not None else getattr(routing_service, "weather", None)
        outbound_full_quad = False
        park_and_hike_dismount: Optional[NodeId] = None
        if is_quad_mounted and start_node != target_node:
            plan = self.quad_route_planner.plan_route(
                origin=start_node,
                destination=target_node,
                routing_service=routing_service,
                quad_speed_factor=max(foot_speed_factor, quad_speed_factor),
                foot_speed_factor=foot_speed_factor,
                weather=active_weather,
            )
            if plan.use_quad and plan.dismount_node is not None:
                e_quad_leg = self.metabolic_model.calculate_atv_riding_energy_kj(
                    duration_min=plan.quad_leg_time_min,
                    weather=active_weather,
                )
                if plan.dismount_node == target_node:
                    outbound_full_quad = True
                    e_outbound = e_quad_leg
                else:
                    park_and_hike_dismount = plan.dismount_node
                    e_foot_leg = self._estimate_cached_route_kj(
                        plan.dismount_node,
                        target_node,
                        routing_service,
                        foot_speed_factor,
                        outbound_load_kg,
                        is_quad_mounted=False,
                        weather=active_weather,
                    )
                    e_outbound = e_quad_leg + e_foot_leg
            else:
                e_outbound = self._estimate_cached_route_kj(
                    start_node,
                    target_node,
                    routing_service,
                    foot_speed_factor,
                    outbound_load_kg,
                    is_quad_mounted=False,
                    weather=active_weather,
                )
        else:
            e_outbound = self._estimate_cached_route_kj(
                start_node,
                target_node,
                routing_service,
                foot_speed_factor,
                outbound_load_kg,
                is_quad_mounted=False,
                weather=active_weather,
            )
        return e_outbound, outbound_full_quad, park_and_hike_dismount

    def estimate_outbound_and_scene_kj(
        self,
        start_node: NodeId,
        target_node: NodeId,
        routing_service: AbstractRoutingService,
        rescue_duration_min: float,
        foot_speed_factor: float,
        outbound_load_kg: float,
        on_scene_mode: RescuerActivityMode = RescuerActivityMode.ON_SCENE_TRAUMA_CARE,
        weather: Optional[WeatherConditions] = None,
        is_quad_mounted: bool = False,
        quad_speed_factor: float = 2.6,
    ) -> Tuple[float, float]:
        """Szacuje osobno koszt energetyczny [kJ] dojścia (`e_outbound_kj`) oraz pracy `ON_SCENE` (`e_scene_kj`)."""
        active_weather = weather if weather is not None else getattr(routing_service, "weather", None)
        e_outbound, _, _ = self._estimate_outbound_leg_kj(
            start_node=start_node,
            target_node=target_node,
            routing_service=routing_service,
            foot_speed_factor=foot_speed_factor,
            outbound_load_kg=outbound_load_kg,
            weather=active_weather,
            is_quad_mounted=is_quad_mounted,
            quad_speed_factor=quad_speed_factor,
        )
        e_scene = self.metabolic_model.calculate_stationary_work_energy_kj(
            duration_min=max(0.0, float(rescue_duration_min)),
            activity_mode=on_scene_mode,
            weather=active_weather,
        )
        return e_outbound, e_scene

    def estimate_full_mission_kj(
        self,
        start_node: NodeId,
        target_node: NodeId,
        home_base_node: NodeId,
        routing_service: AbstractRoutingService,
        rescue_duration_min: float,
        foot_speed_factor: float,
        outbound_load_kg: float,
        on_scene_mode: RescuerActivityMode = RescuerActivityMode.ON_SCENE_TRAUMA_CARE,
        handoff_base_node: Optional[NodeId] = None,
        evacuation_load_kg: Optional[float] = None,
        evacuation_speed_factor: Optional[float] = None,
        weather: Optional[WeatherConditions] = None,
        is_quad_mounted: bool = False,
        quad_speed_factor: float = 2.6,
        parked_quad_node: Optional[NodeId] = None,
    ) -> float:
        """
        Szacuje całkowity koszt energetyczny [kJ] nowej misji wraz z ewentualną jazdą quadem ATV
        (Burr et al. 2010), pracą `ON_SCENE`, ewakuacją (Campbell et al. 2019) i powrotem do bazy macierzystej.
        """
        active_weather = weather if weather is not None else getattr(routing_service, "weather", None)

        # 1. Dojście / dojazd do miejsca zdarzenia (z uwzględnieniem pełnego ATV oraz Park & Hike)
        e_outbound, outbound_full_quad, park_and_hike_dismount = self._estimate_outbound_leg_kj(
            start_node=start_node,
            target_node=target_node,
            routing_service=routing_service,
            foot_speed_factor=foot_speed_factor,
            outbound_load_kg=outbound_load_kg,
            weather=active_weather,
            is_quad_mounted=is_quad_mounted,
            quad_speed_factor=quad_speed_factor,
        )

        # 2. Praca ratownicza na miejscu zdarzenia
        e_scene = self.metabolic_model.calculate_stationary_work_energy_kj(
            duration_min=max(0.0, float(rescue_duration_min)),
            activity_mode=on_scene_mode,
            weather=active_weather,
        )

        # 3. Ewentualna ewakuacja poszkodowanego do bazy przekazania PRM
        e_evac = 0.0
        return_origin = target_node
        if handoff_base_node is not None and handoff_base_node != target_node:
            default_evac_ratio = EvacuationKinematicsConfig().stretcher_flat_speed_ratio
            evac_speed = (
                evacuation_speed_factor
                if evacuation_speed_factor is not None
                else (foot_speed_factor * default_evac_ratio)
            )
            evac_load = evacuation_load_kg if evacuation_load_kg is not None else outbound_load_kg
            e_evac = self._estimate_cached_route_kj(
                target_node,
                handoff_base_node,
                routing_service,
                evac_speed,
                evac_load,
                is_quad_mounted=False,
                weather=active_weather,
            )
            return_origin = handoff_base_node

        # 4. Powrót do bazy macierzystej (uwzględniając quada lub zaparkowany pojazd z Park & Hike)
        return_mounted = bool(outbound_full_quad and handoff_base_node is None)
        effective_parked = parked_quad_node
        if park_and_hike_dismount is not None and effective_parked is None:
            effective_parked = park_and_hike_dismount
        elif is_quad_mounted and not outbound_full_quad and effective_parked is None:
            effective_parked = start_node
        elif outbound_full_quad and handoff_base_node is not None and effective_parked is None:
            effective_parked = target_node

        e_return = self.estimate_return_to_base_kj(
            current_node=return_origin,
            home_base_node=home_base_node,
            routing_service=routing_service,
            foot_speed_factor=foot_speed_factor,
            total_load_kg=outbound_load_kg,
            parked_quad_node=effective_parked,
            is_currently_mounted=return_mounted,
            quad_speed_factor=quad_speed_factor,
            weather=active_weather,
        )

        return e_outbound + e_scene + e_evac + e_return
