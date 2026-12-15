from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Optional, Union
import networkx as nx
import numpy as np

from src.routing.rescuer import TerrainRoutingService
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions
from src.routing.rescuee.energy_model import AbstractEnergyModel, PandolfEnergyModel
from src.routing.rescuee.movement_policy import compute_direction_weight
from src.routing.terrain_geometry import EdgeGeometry, extract_edge_geometry, is_passable_foot_edge
from src.routing.rescuee.rescuee_state import (
    InjurySeverity,
    LostPersonCategory,
    RescueeBehaviorState,
    RescueeState,
    StepResult,
)


@dataclass(frozen=True)
class CategoryProfile:
    """Parametry zachowania zaginionego wg kategorii LPB (Koester / ISRID)."""

    default_speed_factor: float
    initial_behavior: RescueeBehaviorState
    trail_stickiness: float
    drainage_affinity: float
    p_lose_trail_base: float
    p_drainage_from_offpath: float
    p_return_to_trail: float
    p_view_enhancing: float
    direction_inertia: float
    injury_risk_multiplier: float
    rest_duration_min: float = 15.0


CATEGORY_PROFILES: Dict[LostPersonCategory, CategoryProfile] = {
    LostPersonCategory.HIKER: CategoryProfile(
        default_speed_factor=0.60,
        initial_behavior=RescueeBehaviorState.ROUTE_TRAVELING,
        trail_stickiness=2.2,
        drainage_affinity=1.25,
        p_lose_trail_base=0.10,
        p_drainage_from_offpath=0.30,
        p_return_to_trail=0.28,
        p_view_enhancing=0.10,
        direction_inertia=1.5,
        injury_risk_multiplier=1.0,
    ),
    LostPersonCategory.GATHERER: CategoryProfile(
        default_speed_factor=0.45,
        initial_behavior=RescueeBehaviorState.OFF_PATH_WANDERING,
        trail_stickiness=0.8,
        drainage_affinity=1.10,
        p_lose_trail_base=0.35,
        p_drainage_from_offpath=0.22,
        p_return_to_trail=0.12,
        p_view_enhancing=0.05,
        direction_inertia=0.65,
        injury_risk_multiplier=1.1,
    ),
    LostPersonCategory.TRAIL_RUNNER: CategoryProfile(
        default_speed_factor=1.05,
        initial_behavior=RescueeBehaviorState.ROUTE_TRAVELING,
        trail_stickiness=4.0,
        drainage_affinity=1.0,
        p_lose_trail_base=0.04,
        p_drainage_from_offpath=0.25,
        p_return_to_trail=0.45,
        p_view_enhancing=0.04,
        direction_inertia=2.2,
        injury_risk_multiplier=1.2,
        rest_duration_min=10.0,
    ),
    LostPersonCategory.DEMENTIA: CategoryProfile(
        default_speed_factor=0.35,
        initial_behavior=RescueeBehaviorState.OFF_PATH_WANDERING,
        trail_stickiness=0.6,
        drainage_affinity=0.35,
        p_lose_trail_base=0.40,
        p_drainage_from_offpath=0.10,
        p_return_to_trail=0.08,
        p_view_enhancing=0.0,
        direction_inertia=0.30,
        injury_risk_multiplier=1.25,
        rest_duration_min=20.0,
    ),
    LostPersonCategory.BACKCOUNTRY_SKIER: CategoryProfile(
        default_speed_factor=0.85,
        initial_behavior=RescueeBehaviorState.ROUTE_TRAVELING,
        trail_stickiness=1.8,
        drainage_affinity=1.35,
        p_lose_trail_base=0.12,
        p_drainage_from_offpath=0.38,
        p_return_to_trail=0.22,
        p_view_enhancing=0.08,
        direction_inertia=1.8,
        injury_risk_multiplier=1.15,
    ),
    LostPersonCategory.CHILD: CategoryProfile(
        default_speed_factor=0.40,
        initial_behavior=RescueeBehaviorState.OFF_PATH_WANDERING,
        trail_stickiness=1.0,
        drainage_affinity=1.20,
        p_lose_trail_base=0.30,
        p_drainage_from_offpath=0.32,
        p_return_to_trail=0.15,
        p_view_enhancing=0.02,
        direction_inertia=0.80,
        injury_risk_multiplier=1.15,
        rest_duration_min=18.0,
    ),
}

_INJURY_RANK: Dict[InjurySeverity, int] = {
    InjurySeverity.NONE: 0,
    InjurySeverity.MINOR: 1,
    InjurySeverity.MODERATE: 2,
    InjurySeverity.SEVERE: 3,
}

_INJURY_SPEED_SCALE: Dict[InjurySeverity, float] = {
    InjurySeverity.NONE: 1.0,
    InjurySeverity.MINOR: 0.55,     # spadek prędkości o 45% (kompendium LPB: 40-50%)
    InjurySeverity.MODERATE: 0.22,  # spadek prędkości o 78% (kompendium LPB: 75-80%)
    InjurySeverity.SEVERE: 0.05,    # i tak uziemiony (is_mobile=False, IMMOBILIZED)
}

_BASE_INJURY_LAMBDA_PER_M = 3.0e-6
_STREAM_HAZARD_GAMMA = 2.5


class AbstractLostPersonSimulator(ABC):
    """
    Kontrakt symulatora LPB wyznaczającego finalne położenie zaginionego
    na moment wyruszenia patrolu ratowniczego.
    """

    @abstractmethod
    def predict_final_location(
        self,
        starting_node: Union[int, str],
        time_until_patrol_min: float,
        initial_energy: float = 2500.0,
        category: LostPersonCategory = LostPersonCategory.HIKER,
        weather: Optional[WeatherConditions] = None,
        has_flashlight: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> RescueeState:
        """Wyznacza finalny stan i położenie osoby po czasie time_until_patrol_min od wypadku."""
        pass


class LPBLostPersonSimulator(AbstractLostPersonSimulator):
    """
    Symulator Lost Person Behavior (LPB) na grafie terenu.

    Wywoływany raz przez `predict_final_location(starting_node, time_until_patrol_min, ...)`,
    wewnątrz symuluje kroki w pętli aż do upłynięcia czasu wyruszenia patrolu
    lub uziemienia osoby (wyczerpanie energii / kontuzja), z uwzględnieniem chodzenia obok wody.
    """

    def __init__(
        self,
        graph_or_path: Optional[Union[nx.DiGraph, str, Path]] = None,
        routing_service: Optional[AbstractRoutingService] = None,
        energy_model: Optional[AbstractEnergyModel] = None,
        default_weather: Optional[WeatherConditions] = None,
    ):
        if graph_or_path is None and routing_service is not None and hasattr(routing_service, "graph"):
            self.graph: nx.DiGraph = routing_service.graph
        elif isinstance(graph_or_path, (str, Path)):
            from data.mappers.terrain_mapper import TerrainGraphMapper

            self.graph = TerrainGraphMapper().load_graph(str(graph_or_path))
        elif isinstance(graph_or_path, nx.DiGraph):
            self.graph = graph_or_path
        else:
            raise TypeError("Oczekiwano nx.DiGraph, ścieżki do pliku lub routing_service z atrybutem .graph.")

        self.routing_service: AbstractRoutingService = (
            routing_service if routing_service is not None else TerrainRoutingService(self.graph)
        )
        self.energy_model: AbstractEnergyModel = (
            energy_model if energy_model is not None else PandolfEnergyModel()
        )
        self.default_weather: WeatherConditions = (
            default_weather if default_weather is not None else WeatherConditions()
        )

    def predict_final_location(
        self,
        starting_node: Union[int, str],
        time_until_patrol_min: float,
        initial_energy: float = 2500.0,
        category: LostPersonCategory = LostPersonCategory.HIKER,
        weather: Optional[WeatherConditions] = None,
        has_flashlight: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> RescueeState:
        """
        Wyznacza końcowe położenie i stan zaginionego po czasie `time_until_patrol_min`
        (za ile wyruszy patrol), z uwzględnieniem kontuzji oraz wyczerpania energii.
        """
        if starting_node not in self.graph:
            raise ValueError(f"Węzeł startowy {starting_node!r} nie istnieje w grafie.")
        if time_until_patrol_min < 0.0:
            raise ValueError("Czas do wyruszenia patrolu (time_until_patrol_min) nie może być ujemny.")

        active_weather = weather if weather is not None else self.default_weather
        local_rng = rng if rng is not None else np.random.default_rng()
        profile = CATEGORY_PROFILES[category]
        start_data = self.graph.nodes[starting_node]
        starts_near_water = self._node_has_water(start_data)

        state = RescueeState(
            starting_node=starting_node,
            initial_energy=float(initial_energy),
            speed_factor=profile.default_speed_factor,
            category=category,
            near_water=starts_near_water,
            has_flashlight=has_flashlight,
            report_delay_min=float(time_until_patrol_min),
            is_on_trail=(profile.initial_behavior == RescueeBehaviorState.ROUTE_TRAVELING),
            behavior_state=profile.initial_behavior,
        )

        if time_until_patrol_min <= 0.0 or not state.is_mobile:
            return state

        max_iterations = 100_000
        iterations = 0
        while (
            state.is_mobile
            and state.elapsed_time_min < time_until_patrol_min - 1e-9
            and iterations < max_iterations
        ):
            remaining_min = time_until_patrol_min - state.elapsed_time_min
            result = self._execute_step(
                state=state,
                weather=active_weather,
                rng=local_rng,
                remaining_time_min=remaining_min,
            )
            iterations += 1
            if result.travel_time_min <= 0.0:
                break

        state.elapsed_time_min = min(state.elapsed_time_min, float(time_until_patrol_min))
        return state

    def step(
        self,
        state: RescueeState,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> StepResult:
        """Pojedynczy krok ruchu w pętli: wybór stanu i węzła, ocena urazu oraz pobór energii."""
        active_weather = weather if weather is not None else self.default_weather
        local_rng = rng if rng is not None else np.random.default_rng()
        return self._execute_step(state, active_weather, local_rng, remaining_time_min=None)

    def _execute_step(
        self,
        state: RescueeState,
        weather: WeatherConditions,
        rng: np.random.Generator,
        remaining_time_min: Optional[float],
    ) -> StepResult:
        u = state.current_node
        current_energy = 0.0 if state.energy is None else float(state.energy)

        if not state.is_mobile or current_energy <= 0.0 or state.injury == InjurySeverity.SEVERE:
            state.is_mobile = False
            state.behavior_state = RescueeBehaviorState.IMMOBILIZED
            return StepResult(
                from_node=u,
                to_node=u,
                action="IMMOBILIZED",
                behavior_state=RescueeBehaviorState.IMMOBILIZED,
                travel_time_min=0.0,
                energy_spent_kj=0.0,
                remaining_energy_kj=max(0.0, current_energy),
            )

        state.behavior_state = self.resolve_behavior_state(state, weather, rng)
        if state.behavior_state == RescueeBehaviorState.IMMOBILIZED:
            state.is_mobile = False
            return StepResult(
                from_node=u,
                to_node=u,
                action="IMMOBILIZED",
                behavior_state=RescueeBehaviorState.IMMOBILIZED,
                travel_time_min=0.0,
                energy_spent_kj=0.0,
                remaining_energy_kj=current_energy,
            )

        if state.behavior_state == RescueeBehaviorState.STAYING_PUT:
            return self._execute_rest_step(state, u, weather, remaining_time_min)

        next_node = self.choose_next_node(state, weather, rng)
        if next_node is None:
            state.behavior_state = RescueeBehaviorState.STAYING_PUT
            return self._execute_rest_step(state, u, weather, remaining_time_min)

        geom = extract_edge_geometry(self.graph, u, next_node)
        self._update_trail_flag(state, geom)

        full_travel_min = self._compute_edge_travel_time(u, next_node, state, geom, weather)
        full_energy_kj = self._estimate_move_energy(u, next_node, geom, full_travel_min, state, weather)

        time_frac = 1.0
        if remaining_time_min is not None and full_travel_min > remaining_time_min:
            time_frac = max(0.0, remaining_time_min / full_travel_min)

        energy_frac = 1.0
        if full_energy_kj > 0.0 and current_energy < full_energy_kj * time_frac:
            energy_frac = max(0.0, current_energy / full_energy_kj)

        progress_frac = min(time_frac, energy_frac)

        if progress_frac >= 1.0 - 1e-12:
            spent_kj = self.consume_energy(state, u, next_node, full_travel_min, weather)
            actual_time_min = full_travel_min
            crossed = True
        else:
            actual_time_min = (
                remaining_time_min if time_frac <= energy_frac and remaining_time_min is not None
                else full_travel_min * progress_frac
            )
            if energy_frac <= time_frac and full_energy_kj > 0.0:
                spent_kj = current_energy
                state.energy = 0.0
                state.is_mobile = False
                state.behavior_state = RescueeBehaviorState.IMMOBILIZED
            else:
                spent_kj = min(current_energy, full_energy_kj * progress_frac)
                state.energy = max(0.0, current_energy - spent_kj)
                if state.energy <= 0.0:
                    state.is_mobile = False
                    state.behavior_state = RescueeBehaviorState.IMMOBILIZED
            crossed = progress_frac >= 0.5

        state.elapsed_time_min += actual_time_min
        destination = u
        if crossed:
            state.prev_node = u
            state.current_node = next_node
            state.path_history.append(next_node)
            destination = next_node

            edge_data = self.graph.get_edge_data(u, next_node) or {}
            node_data = self.graph.nodes[next_node]
            state.near_water = bool(edge_data.get("is_stream", False)) or self._node_has_water(node_data)

            if state.is_mobile:
                new_injury = self.evaluate_injury_risk(u, next_node, state, weather, rng)
                self.apply_injury(state, new_injury)

        action = "IMMOBILIZED" if not state.is_mobile else "MOVE"
        remaining_energy = 0.0 if state.energy is None else float(state.energy)
        return StepResult(
            from_node=u,
            to_node=destination,
            action=action,
            behavior_state=state.behavior_state,
            travel_time_min=actual_time_min,
            energy_spent_kj=spent_kj,
            remaining_energy_kj=remaining_energy,
        )

    def _execute_rest_step(
        self,
        state: RescueeState,
        u: Union[int, str],
        weather: WeatherConditions,
        remaining_time_min: Optional[float],
    ) -> StepResult:
        rest_min = CATEGORY_PROFILES[state.category].rest_duration_min
        if remaining_time_min is not None:
            rest_min = min(rest_min, max(0.0, remaining_time_min))

        current_energy = 0.0 if state.energy is None else float(state.energy)
        full_rest_energy = self.energy_model.calculate_rest_energy(rest_min, weather)
        if full_rest_energy > 0.0 and current_energy < full_rest_energy:
            rest_min *= max(0.0, current_energy / full_rest_energy)

        spent_kj = self.consume_energy(state, u, u, rest_min, weather)
        state.elapsed_time_min += rest_min
        action = "IMMOBILIZED" if not state.is_mobile else "STAY_PUT"
        remaining_energy = 0.0 if state.energy is None else float(state.energy)
        return StepResult(
            from_node=u,
            to_node=u,
            action=action,
            behavior_state=state.behavior_state,
            travel_time_min=rest_min,
            energy_spent_kj=spent_kj,
            remaining_energy_kj=remaining_energy,
        )

    def resolve_behavior_state(
        self,
        state: RescueeState,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> RescueeBehaviorState:
        """
        Wyznacza stan Markowa LPB (ROUTE_TRAVELING, OFF_PATH_WANDERING,
        DRAINAGE_FOLLOWING, VIEW_ENHANCING, STAYING_PUT, IMMOBILIZED).
        """
        current_energy = 0.0 if state.energy is None else float(state.energy)
        if not state.is_mobile or current_energy <= 0.0 or state.injury == InjurySeverity.SEVERE:
            return RescueeBehaviorState.IMMOBILIZED

        active_weather = weather if weather is not None else self.default_weather
        local_rng = rng if rng is not None else np.random.default_rng()
        profile = CATEGORY_PROFILES[state.category]

        neighbors = [
            nb for nb in self.graph.successors(state.current_node)
            if is_passable_foot_edge(self.graph, state.current_node, nb)
        ]
        has_trail_ahead = any(
            bool((self.graph.get_edge_data(state.current_node, nb) or {}).get("on_path", False))
            for nb in neighbors
        )
        has_water_ahead = any(
            self._is_water_edge_or_node(state.current_node, nb) for nb in neighbors
        )

        # W nocy / mgle (< 50 m) bez latarki >70% zaginionych zatrzymuje się (Staying Put)
        if not state.has_flashlight and active_weather.visibility_m < 50.0:
            p_dark_stop = 0.85 if state.category == LostPersonCategory.CHILD else 0.75
            if local_rng.random() < p_dark_stop:
                return RescueeBehaviorState.STAYING_PUT

        # Uraz umiarkowany wyklucza wspinaczkę i skłania ku postojom / dolinom
        if state.injury == InjurySeverity.MODERATE:
            if state.is_fatigued and local_rng.random() < 0.45:
                return RescueeBehaviorState.STAYING_PUT
            if local_rng.random() < 0.25:
                return RescueeBehaviorState.STAYING_PUT
            if state.is_on_trail and has_trail_ahead and local_rng.random() < 0.45:
                return RescueeBehaviorState.ROUTE_TRAVELING
            return RescueeBehaviorState.DRAINAGE_FOLLOWING

        can_view_enhance = (
            state.injury == InjurySeverity.NONE
            and not state.is_fatigued
            and active_weather.visibility_m >= 100.0
            and profile.p_view_enhancing > 0.0
        )

        current = state.behavior_state
        if current == RescueeBehaviorState.STAYING_PUT:
            p_keep_resting = 0.55 if (state.is_fatigued or state.category == LostPersonCategory.DEMENTIA) else 0.25
            if local_rng.random() < p_keep_resting:
                return RescueeBehaviorState.STAYING_PUT
            if state.is_on_trail and has_trail_ahead:
                return RescueeBehaviorState.ROUTE_TRAVELING
            if state.near_water or has_water_ahead or state.is_fatigued:
                return RescueeBehaviorState.DRAINAGE_FOLLOWING
            return RescueeBehaviorState.OFF_PATH_WANDERING

        if current == RescueeBehaviorState.ROUTE_TRAVELING:
            if not has_trail_ahead:
                state.is_on_trail = False
                return (
                    RescueeBehaviorState.DRAINAGE_FOLLOWING
                    if (state.near_water or has_water_ahead or state.is_fatigued)
                    else RescueeBehaviorState.OFF_PATH_WANDERING
                )

            snow_factor = 3.0 if active_weather.snow_cm > 15.0 else (1.5 if active_weather.snow_cm > 5.0 else 1.0)
            vis_factor = 1.6 if active_weather.visibility_m < 50.0 else 1.0
            p_lose = min(0.85, profile.p_lose_trail_base * snow_factor * vis_factor)

            roll = local_rng.random()
            if roll < p_lose:
                state.is_on_trail = False
                if (state.near_water or has_water_ahead) and local_rng.random() < 0.45:
                    return RescueeBehaviorState.DRAINAGE_FOLLOWING
                return RescueeBehaviorState.OFF_PATH_WANDERING

            if can_view_enhance and local_rng.random() < profile.p_view_enhancing:
                return RescueeBehaviorState.VIEW_ENHANCING

            p_rest = 0.28 if state.is_fatigued else 0.04
            if local_rng.random() < p_rest:
                return RescueeBehaviorState.STAYING_PUT

            if state.injury == InjurySeverity.MINOR and (state.near_water or has_water_ahead):
                if local_rng.random() < 0.30:
                    return RescueeBehaviorState.DRAINAGE_FOLLOWING

            return RescueeBehaviorState.ROUTE_TRAVELING

        if current == RescueeBehaviorState.DRAINAGE_FOLLOWING:
            if (
                has_trail_ahead
                and state.injury == InjurySeverity.NONE
                and not state.is_fatigued
                and local_rng.random() < profile.p_return_to_trail * 0.65
            ):
                state.is_on_trail = True
                return RescueeBehaviorState.ROUTE_TRAVELING

            if state.is_fatigued and local_rng.random() < 0.28:
                return RescueeBehaviorState.STAYING_PUT

            if not (state.near_water or has_water_ahead) and local_rng.random() < 0.20:
                return RescueeBehaviorState.OFF_PATH_WANDERING

            return RescueeBehaviorState.DRAINAGE_FOLLOWING

        if current == RescueeBehaviorState.VIEW_ENHANCING:
            if not can_view_enhance or local_rng.random() < 0.45:
                if state.is_on_trail and has_trail_ahead:
                    return RescueeBehaviorState.ROUTE_TRAVELING
                return (
                    RescueeBehaviorState.DRAINAGE_FOLLOWING
                    if (state.near_water or has_water_ahead or state.is_fatigued)
                    else RescueeBehaviorState.OFF_PATH_WANDERING
                )
            return RescueeBehaviorState.VIEW_ENHANCING

        # OFF_PATH_WANDERING
        if has_trail_ahead and local_rng.random() < profile.p_return_to_trail:
            state.is_on_trail = True
            return RescueeBehaviorState.ROUTE_TRAVELING

        p_drain = profile.p_drainage_from_offpath
        if state.near_water or has_water_ahead:
            p_drain = min(0.85, p_drain + 0.35)
        if state.is_fatigued or state.injury == InjurySeverity.MINOR:
            p_drain = min(0.85, p_drain + 0.20)
        if local_rng.random() < p_drain:
            return RescueeBehaviorState.DRAINAGE_FOLLOWING

        if can_view_enhance and local_rng.random() < profile.p_view_enhancing:
            return RescueeBehaviorState.VIEW_ENHANCING

        p_rest_off = 0.25 if (state.is_fatigued or state.category in (LostPersonCategory.DEMENTIA, LostPersonCategory.CHILD)) else 0.08
        if local_rng.random() < p_rest_off:
            return RescueeBehaviorState.STAYING_PUT

        return RescueeBehaviorState.OFF_PATH_WANDERING

    def choose_next_node(
        self,
        state: RescueeState,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[Union[int, str]]:
        """
        Wybiera sąsiedni węzeł na podstawie kategorii LPB, nachylenia, szlaku (on_path)
        oraz wagi wody (`evaluate_water_weight`). Zwraca None, jeśli osoba stoi w miejscu.
        """
        if not state.is_mobile or state.behavior_state in (
            RescueeBehaviorState.STAYING_PUT,
            RescueeBehaviorState.IMMOBILIZED,
        ):
            return None

        neighbors = [
            nb for nb in self.graph.successors(state.current_node)
            if is_passable_foot_edge(self.graph, state.current_node, nb)
        ]
        if not neighbors:
            return None

        local_rng = rng if rng is not None else np.random.default_rng()
        profile = CATEGORY_PROFILES[state.category]

        weights = []
        for neighbor in neighbors:
            geom = extract_edge_geometry(self.graph, state.current_node, neighbor)
            dir_w = compute_direction_weight(
                self.graph,
                state.prev_node,
                state.current_node,
                neighbor,
                inertia_coeff=profile.direction_inertia,
            )
            slope_abs = abs(geom.delta_h_m) / max(geom.dist_2d_m, 1e-6)
            steep_w = math.exp(-3.0 * min(slope_abs, 2.0))
            terrain_w = self._behavior_terrain_weight(geom, slope_abs, state, profile)
            water_w = self.evaluate_water_weight(state.current_node, neighbor, state)

            score = max(1e-9, dir_w * steep_w * terrain_w * water_w)
            weights.append(score)

        total = sum(weights)
        if total <= 0.0 or not math.isfinite(total):
            idx = int(local_rng.integers(len(neighbors)))
            return neighbors[idx]

        probs = [w / total for w in weights]
        idx = int(local_rng.choice(len(neighbors), p=probs))
        return neighbors[idx]

    def evaluate_water_weight(
        self,
        u: Union[int, str],
        v: Union[int, str],
        state: RescueeState,
    ) -> float:
        """
        Ocenia mnożnik wagi krawędzi u -> v dla chodzenia wzdłuż cieków wodnych / rzeki
        (`is_stream` / `near_water`) w strategii Drainage Following.
        """
        edge_data = self.graph.get_edge_data(u, v) or {}
        node_v = self.graph.nodes[v]

        is_water_edge = bool(edge_data.get("is_stream", False) or edge_data.get("near_water", False))
        is_water_node = self._node_has_water(node_v)
        water_prox = max(
            0.0,
            float(edge_data.get("water_proximity", node_v.get("water_proximity", 0.0))),
        )

        if not (is_water_edge or is_water_node or water_prox > 0.0):
            return 1.0

        # Dla osób z demencją ciek wodny działa jak bariera terenowa / miejsce zatrzymania
        if state.category == LostPersonCategory.DEMENTIA:
            return 0.35

        # Osoba wspinająca się na punkt widokowy nie kieruje się w dół do potoku
        if state.behavior_state == RescueeBehaviorState.VIEW_ENHANCING:
            return 1.0

        affinity = CATEGORY_PROFILES[state.category].drainage_affinity
        if state.behavior_state == RescueeBehaviorState.DRAINAGE_FOLLOWING:
            if is_water_edge:
                return max(1.0, 2.8 * affinity)
            if is_water_node:
                return max(1.0, 1.9 * affinity)
            return max(1.0, (1.0 + 1.5 * min(water_prox, 1.0)) * affinity)

        # W pozostałych stanach bliskość wody delikatnie przyciąga (chodzenie wzdłuż potoku)
        if is_water_edge:
            return max(1.0, 1.35 * affinity)
        if is_water_node or state.near_water:
            return max(1.0, 1.20 * affinity)
        return 1.0 + 0.35 * min(water_prox, 1.0)

    def evaluate_injury_risk(
        self,
        u: Union[int, str],
        v: Union[int, str],
        state: RescueeState,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> InjurySeverity:
        """
        Ocenia ryzyko kontuzji na krawędzi u -> v wg funkcji hazardu (stromizna,
        szorstkość, cieki wodne, pogoda) i zwraca poziom urazu.
        """
        active_weather = weather if weather is not None else self.default_weather
        local_rng = rng if rng is not None else np.random.default_rng()

        geom = extract_edge_geometry(self.graph, u, v)
        if geom.dist_3d_m <= 0.0:
            return InjurySeverity.NONE

        edge_data = self.graph.get_edge_data(u, v) or {}
        slope_abs = abs(geom.delta_h_m) / max(geom.dist_2d_m, 1e-6)
        slope_clamped = min(slope_abs, 2.0)

        k_env = max(
            active_weather.env_modifier if hasattr(active_weather, "env_modifier") else 1.0,
            0.15,
        )
        gamma_stream = _STREAM_HAZARD_GAMMA if self._is_water_edge_or_node(u, v) else 1.0
        eff_eta = max(geom.eta_roughness, 1.0)
        if not geom.on_path:
            eff_eta *= 1.3

        profile = CATEGORY_PROFILES[state.category]
        extra_risk = profile.injury_risk_multiplier
        if state.is_fatigued:
            extra_risk *= 1.35
        if not state.has_flashlight and active_weather.visibility_m < 50.0:
            extra_risk *= 1.8

        hazard = (
            _BASE_INJURY_LAMBDA_PER_M
            * geom.dist_3d_m
            * eff_eta
            * (math.exp(3.5 * slope_clamped) / k_env)
            * gamma_stream
            * extra_risk
        )
        p_inj = 1.0 - math.exp(-max(0.0, hazard))

        if local_rng.random() >= p_inj:
            return InjurySeverity.NONE

        sev_roll = local_rng.random()
        is_stream = bool(edge_data.get("is_stream", False))
        p_severe = 0.20 if (slope_abs > 0.30 or is_stream) else 0.10
        p_moderate = 0.30

        if sev_roll < p_severe:
            return InjurySeverity.SEVERE
        if sev_roll < p_severe + p_moderate:
            return InjurySeverity.MODERATE
        return InjurySeverity.MINOR

    def apply_injury(
        self,
        state: RescueeState,
        injury: InjurySeverity,
    ) -> None:
        """Aplikuje skutki urazu idempotentnie względem bazowej prędkości (brak kumulacji i degradacji)."""
        if injury == InjurySeverity.NONE:
            return

        if _INJURY_RANK[injury] > _INJURY_RANK[state.injury]:
            state.injury = injury

        base_sf = state.base_speed_factor if state.base_speed_factor is not None else state.speed_factor
        scale = _INJURY_SPEED_SCALE[state.injury]
        state.speed_factor = max(1e-4, base_sf * scale)

        if state.injury == InjurySeverity.SEVERE:
            state.is_mobile = False
            state.behavior_state = RescueeBehaviorState.IMMOBILIZED

    def consume_energy(
        self,
        state: RescueeState,
        u: Union[int, str],
        v: Union[int, str],
        travel_time_min: float,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """
        Odejmuje energię kroku lub postoju; przy wyczerpaniu energii (`energy <= 0`)
        ustawia `is_mobile=False` i `IMMOBILIZED` (osoba stoi w miejscu z przemęczenia).
        """
        active_weather = weather if weather is not None else self.default_weather
        current = 0.0 if state.energy is None else max(0.0, float(state.energy))

        if travel_time_min <= 0.0:
            if current <= 0.0:
                state.energy = 0.0
                state.is_mobile = False
                state.behavior_state = RescueeBehaviorState.IMMOBILIZED
            return 0.0

        if u == v:
            energy_kj = self.energy_model.calculate_rest_energy(travel_time_min, active_weather)
        else:
            geom = extract_edge_geometry(self.graph, u, v)
            energy_kj = self._estimate_move_energy(u, v, geom, travel_time_min, state, active_weather)

        spent_kj = min(current, max(0.0, float(energy_kj)))
        state.energy = max(0.0, current - energy_kj)
        if state.energy <= 0.0:
            state.energy = 0.0
            state.is_mobile = False
            state.behavior_state = RescueeBehaviorState.IMMOBILIZED

        return spent_kj

    def _compute_edge_travel_time(
        self,
        u: Union[int, str],
        v: Union[int, str],
        state: RescueeState,
        geom: EdgeGeometry,
        weather: WeatherConditions,
    ) -> float:
        eff_speed_factor = state.speed_factor
        # Krawędź zapisana jako szlakowa (on_path=True), lecz osoba błądzi poza szlakiem
        if state.behavior_state == RescueeBehaviorState.OFF_PATH_WANDERING and geom.on_path:
            eff_speed_factor *= 0.67 / max(geom.eta_roughness, 1.0)

        travel_time_min = float(
            self.routing_service.get_edge_travel_time(
                u,
                v,
                weather=weather,
                speed_factor=max(eff_speed_factor, 1e-4),
            )
        )
        return max(travel_time_min, 1e-4)

    def _estimate_move_energy(
        self,
        u: Union[int, str],
        v: Union[int, str],
        geom: EdgeGeometry,
        travel_time_min: float,
        state: RescueeState,
        weather: WeatherConditions,
    ) -> float:
        eff_eta = max(geom.eta_roughness, 1.0)
        if weather.snow_cm > 10.0:
            eff_eta *= 1.0 + min(weather.snow_cm, 60.0) / 35.0
        return float(
            self.energy_model.calculate_move_energy(
                dist_2d_m=geom.dist_2d_m,
                dist_3d_m=geom.dist_3d_m,
                delta_h_m=geom.delta_h_m,
                travel_time_min=travel_time_min,
                body_mass_kg=state.body_mass_kg,
                load_mass_kg=state.load_mass_kg,
                eta_roughness=eff_eta,
            )
        )

    @staticmethod
    def _behavior_terrain_weight(
        geom: EdgeGeometry,
        slope_abs: float,
        state: RescueeState,
        profile: CategoryProfile,
    ) -> float:
        # Uraz umiarkowany ogranicza ruch do łagodnego zejścia w dół
        if state.injury == InjurySeverity.MODERATE:
            if geom.delta_h_m > 1.0 or slope_abs > 0.20:
                return 0.05
            return 2.4 if geom.delta_h_m < -1.0 else 1.3

        mode = state.behavior_state
        if mode == RescueeBehaviorState.DRAINAGE_FOLLOWING:
            elev_w = 3.0 if geom.delta_h_m < -1.0 else (1.4 if abs(geom.delta_h_m) <= 1.0 else 0.25)
            path_w = 1.2 if geom.on_path else 0.9
            base_w = elev_w * path_w
        elif mode == RescueeBehaviorState.VIEW_ENHANCING:
            base_w = 3.2 if geom.delta_h_m > 1.0 else (1.0 if abs(geom.delta_h_m) <= 1.0 else 0.2)
        elif mode == RescueeBehaviorState.ROUTE_TRAVELING:
            trail_w = profile.trail_stickiness if geom.on_path else 0.35
            elev_w = 1.3 if geom.delta_h_m <= 1.0 else 0.75
            base_w = trail_w * elev_w
        else:
            # OFF_PATH_WANDERING: demencja porusza się niemal losowo, reszta lekko preferuje zejście
            if state.category == LostPersonCategory.DEMENTIA:
                base_w = 1.1 if abs(geom.delta_h_m) <= 1.0 else 0.95
            else:
                base_w = 2.0 if geom.delta_h_m < -1.0 else (1.15 if abs(geom.delta_h_m) <= 1.0 else 0.65)

        if state.injury == InjurySeverity.MINOR and geom.delta_h_m > 1.0:
            base_w *= 0.35

        return base_w

    @staticmethod
    def _update_trail_flag(state: RescueeState, geom: EdgeGeometry) -> None:
        if state.behavior_state == RescueeBehaviorState.ROUTE_TRAVELING and geom.on_path:
            state.is_on_trail = True
        elif not geom.on_path and state.behavior_state in (
            RescueeBehaviorState.OFF_PATH_WANDERING,
            RescueeBehaviorState.DRAINAGE_FOLLOWING,
            RescueeBehaviorState.VIEW_ENHANCING,
        ):
            state.is_on_trail = False

    def _is_water_edge_or_node(self, u: Union[int, str], v: Union[int, str]) -> bool:
        edge_data = self.graph.get_edge_data(u, v) or {}
        if edge_data.get("is_stream", False) or edge_data.get("near_water", False):
            return True
        return self._node_has_water(self.graph.nodes[v])

    @staticmethod
    def _node_has_water(node_data: dict) -> bool:
        return bool(
            node_data.get("near_water", False)
            or node_data.get("is_stream", False)
            or float(node_data.get("water_proximity", 0.0)) > 0.0
        )
