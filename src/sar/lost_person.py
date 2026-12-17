"""
Fasada obiektu zaginionego turysty (`LostPerson`) dla modułu WiSAR / SimPy.
Korzysta z jednego autorytatywnego silnika `AbstractLostPersonSimulator` (domyślnie `LPBLostPersonSimulator`),
eliminując utrzymywanie równoległego starszego silnika `RescueeRoutingService` wewnątrz `LostPerson`.
"""

from __future__ import annotations

from typing import Any, List, Optional, Union

import networkx as nx
import numpy as np

from src.routing.rescuee import (
    AbstractLostPersonSimulator,
    InjurySeverity,
    LPBLostPersonSimulator,
    LostPersonCategory,
    RescueeBehaviorState,
    RescueeState,
)
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions


class LostPerson:
    """
    Cienka fasada (adapter) obiektu zaginionego turysty dla modułu SAR / SimPy.
    Deleguje fizykę ruchu, budżet energetyczny Pandolfa, kontuzje i statystyki LPB
    do jednego wstrzykniętego (lub domyślnie zbudowanego) `AbstractLostPersonSimulator`.
    """

    def __init__(
        self,
        lkp_node: Union[int, str],
        energy: float = 2500.0,
        lost_delay_min: float = 60.0,
        speed_factor: float = 0.6,
        body_mass_kg: float = 75.0,
        load_mass_kg: float = 5.0,
        fatigue_ratio: float = 0.35,
        category: LostPersonCategory = LostPersonCategory.HIKER,
        injury: InjurySeverity = InjurySeverity.NONE,
        has_flashlight: bool = True,
        graph: Optional[nx.DiGraph] = None,
        routing_service: Optional[AbstractRoutingService] = None,
        lpb_simulator: Optional[AbstractLostPersonSimulator] = None,
    ):
        self.lost_delay_min = float(lost_delay_min)
        if lpb_simulator is not None:
            self.lpb_simulator: Optional[AbstractLostPersonSimulator] = lpb_simulator
        elif graph is not None or (routing_service is not None and hasattr(routing_service, "graph")):
            self.lpb_simulator = LPBLostPersonSimulator(
                graph_or_path=graph,
                routing_service=routing_service,
            )
        else:
            self.lpb_simulator = None

        self.state = RescueeState(
            starting_node=lkp_node,
            initial_energy=energy,
            speed_factor=speed_factor,
            body_mass_kg=body_mass_kg,
            load_mass_kg=load_mass_kg,
            fatigue_ratio=fatigue_ratio,
            category=category,
            injury=injury,
            has_flashlight=has_flashlight,
            report_delay_min=self.lost_delay_min,
        )

    @property
    def current_node(self) -> Union[int, str]:
        return self.state.current_node

    @current_node.setter
    def current_node(self, value: Union[int, str]) -> None:
        self.state.current_node = value

    @property
    def lkp_node(self) -> Union[int, str]:
        return self.state.starting_node

    @property
    def energy(self) -> float:
        return 0.0 if self.state.energy is None else self.state.energy

    @energy.setter
    def energy(self, value: float) -> None:
        self.state.energy = max(0.0, float(value))
        if self.state.energy <= 0.0:
            self.state.is_mobile = False
            self.state.behavior_state = RescueeBehaviorState.IMMOBILIZED

    @property
    def speed_factor(self) -> float:
        return self.state.speed_factor

    @property
    def is_mobile(self) -> bool:
        return self.state.is_mobile

    @is_mobile.setter
    def is_mobile(self, value: bool) -> None:
        self.state.is_mobile = bool(value)

    @property
    def is_found(self) -> bool:
        return self.state.is_found

    @is_found.setter
    def is_found(self, value: bool) -> None:
        self.state.is_found = bool(value)

    @property
    def behavior_state(self) -> RescueeBehaviorState:
        return self.state.behavior_state

    @property
    def category(self) -> LostPersonCategory:
        return self.state.category

    @property
    def injury(self) -> InjurySeverity:
        return self.state.injury

    @injury.setter
    def injury(self, value: InjurySeverity) -> None:
        self.state.injury = value
        if value == InjurySeverity.SEVERE:
            self.state.is_mobile = False
            self.state.behavior_state = RescueeBehaviorState.IMMOBILIZED

    @property
    def near_water(self) -> bool:
        return self.state.near_water

    @near_water.setter
    def near_water(self, value: bool) -> None:
        self.state.near_water = bool(value)

    @property
    def has_flashlight(self) -> bool:
        return self.state.has_flashlight

    @property
    def path_history(self) -> List[Union[int, str]]:
        return self.state.path_history

    def _resolve_simulator(
        self,
        graph: Optional[nx.DiGraph] = None,
        routing_service: Optional[AbstractRoutingService] = None,
    ) -> LPBLostPersonSimulator:
        if graph is not None or routing_service is not None:
            return LPBLostPersonSimulator(graph_or_path=graph, routing_service=routing_service)
        if isinstance(self.lpb_simulator, LPBLostPersonSimulator):
            return self.lpb_simulator
        raise ValueError("Wymagany jest symulator LPBLostPersonSimulator, graf terenu lub routing_service z .graph.")

    def choose_next_node(
        self,
        graph: Optional[nx.DiGraph] = None,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[Union[int, str]]:
        """Wybiera kolejny węzeł na podstawie pełnego modelu LPB (kategoria ISRID, woda, energia, pogoda)."""
        simulator = self._resolve_simulator(graph=graph)
        return simulator.choose_next_node(self.state, weather=weather, rng=rng)

    def resolve_final_location(
        self,
        time_until_patrol_min: Optional[float] = None,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[RescueeState]:
        """
        Jednorazowe wyznaczenie końcowego położenia i stanu osoby (*One-Shot LPB*) na moment dotarcia
        patrolu (`time_until_patrol_min`) poprzez `AbstractLostPersonSimulator.predict_final_location`.
        Zachowuje początkową ciężkość urazu `self.state.injury` (dla `SEVERE` osoba pozostaje unieruchomiona w LKP).
        """
        if self.lpb_simulator is None:
            return None

        initial_injury = self.state.injury
        if initial_injury == InjurySeverity.SEVERE:
            self.state.is_mobile = False
            self.state.behavior_state = RescueeBehaviorState.IMMOBILIZED
            return self.state

        delay = self.lost_delay_min if time_until_patrol_min is None else float(time_until_patrol_min)
        result_state = self.lpb_simulator.predict_final_location(
            starting_node=self.lkp_node,
            time_until_patrol_min=delay,
            initial_energy=self.state.initial_energy,
            category=self.category,
            weather=weather,
            has_flashlight=self.has_flashlight,
            rng=rng,
        )
        if result_state is not None:
            severity_order = {
                InjurySeverity.NONE: 0,
                InjurySeverity.MINOR: 1,
                InjurySeverity.MODERATE: 2,
                InjurySeverity.SEVERE: 3,
            }
            if severity_order.get(initial_injury, 0) > severity_order.get(result_state.injury, 0):
                result_state.injury = initial_injury
            self.state = result_state
        return result_state

    def wander_process(
        self,
        env: Any,
        graph: Optional[nx.DiGraph] = None,
        routing_service: Optional[AbstractRoutingService] = None,
        weather: Optional[WeatherConditions] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Opcjonalny proces SimPy krokowego błądzenia oparty na `LPBLostPersonSimulator.step`
        (zachowany dla scenariuszy ciągłych i testów integracyjnych SimPy).
        """
        simulator = self._resolve_simulator(graph=graph, routing_service=routing_service)
        while self.state.is_mobile and not self.state.is_found:
            step_result = simulator.step(self.state, weather=weather, rng=rng)
            if step_result.action == "IMMOBILIZED" or step_result.travel_time_min <= 0.0:
                break
            yield env.timeout(step_result.travel_time_min)
