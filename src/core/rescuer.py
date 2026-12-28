"""
Agent ratownika górskiego GOPR (`Rescuer`) oraz stany jego cyklu życia (`RescuerState`) w symulacji DES SimPy.

Integruje wszystkie 5 faz architektury w czystym podziale odpowiedzialności (SOLID):
- Faza 1: Fizjologia i budżet glikogenu (`RescuerEnergyTracker`, `MissionEnergyEstimator`, `GOPREquipmentRequirementPolicy`).
- Faza 2: Mobilność quadów ATV na `quad_accessible == True` oraz Park & Hike (`QuadMobilityController`, `QuadRoutePlanner`).
- Faza 3: Role misyjne `FIRST_RESPONDER` / `EQUIPMENT_SUPPORT` i bariera sprzętowa `equipment_ready_event`.
- Faza 4: Nieprzerywalna ewakuacja `EVACUATING` do najbliższej działającej stacji z karetką (`EvacuationPolicy`).
- Faza 5: Tryb B WiSAR (`SEARCHING`) z koordynacją Lider–Skrzydłowi (`GroupStepCoordinator`), tablicą
  `SearchOperationContext`, selektorem 6 kategorii ISRID (`ProfileTacticSelector`) oraz *shift handover*.

Źródła literaturowe:
- Pandolf et al. (1977), Santee et al. (2001), Burr et al. (2010), Baubin et al. (1996), Wu & Wang (2002),
  Campbell et al. (2019), Sullivan et al. (2020), Koester (2008, 2014), Koopman (1980).
"""

from dataclasses import replace
import enum
from typing import TYPE_CHECKING, Any, Generator, Optional, Union

import numpy as np
import simpy
from simpy import Timeout

from src.core.dispatch.eligibility_interface import MissionRole
from src.core.energy.energy_interface import (
    AbstractMissionEnergyEstimator,
    AbstractRescuerEnergyTracker,
    RescuerActivityMode,
)
from src.core.energy.energy_tracker import RescuerEnergyTracker
from src.core.energy.mission_energy_estimator import MissionEnergyEstimator
from src.core.equipment.equipment_interface import AbstractEquipmentRequirementPolicy, EquipmentItem
from src.core.equipment.equipment_policy import GOPREquipmentRequirementPolicy
from src.core.evacuation.evacuation_interface import (
    AbstractEvacuationPolicy,
    EvacuationMode,
    EvacuationPlan,
)
from src.core.evacuation.evacuation_policy import EvacuationPolicy
from src.core.incident import Incident, Priority
from src.core.mobility.quad_controller import QuadMobilityController
from src.core.mobility.quad_interface import AbstractQuadMobilityController
from src.routing.rescuer.quad_route_planner import QuadRoutePlanner
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions
from src.sar.coordination.group_step_coordinator import GroupStepCoordinator, PatrolStep
from src.sar.coordination.lost_person_spec import ISRIDLostPersonProfileSampler, LostPersonSpec
from src.sar.coordination.search_context import SearchOperationContext
from src.sar.search_manager import SearchManager
from src.sar.tactics.profile_selector import AbstractTacticSelector, ProfileTacticSelector

if TYPE_CHECKING:
    from src.core.base import RescueBase
    from src.core.patrol import PatrolGroup
    from src.visualization.recorder import AbstractSimulationRecorder

DEFAULT_VOLUNTEER_MOBILIZATION_MIN: float = 5.0
MAX_ASSEMBLY_WAIT_WITHOUT_REINFORCEMENT_MIN: float = 60.0


class RescuerState(enum.Enum):
    IDLE = "IDLE"  # czeka w bazie na wezwanie
    MOBILIZING = "MOBILIZING"  # ubieranie sie / zbiorka patrolu
    EN_ROUTE = "EN_ROUTE"  # idzie/jedzie do wypadku lub LKP
    ON_SCENE = "ON_SCENE"  # udziela pomocy (nieprzerywalne)
    EVACUATING = "EVACUATING"  # transportuje poszkodowanego do bazy PRM (nieprzerywalne)
    RETURNING = "RETURNING"  # wraca z akcji bez poszkodowanego
    SEARCHING = "SEARCHING"  # prowadzi poszukiwania WiSAR (Tryb B)


class Rescuer:
    def __init__(
        self,
        env: simpy.Environment,
        agent_id: str,
        base_node: Optional[Union[int, str]] = None,
        routing_service: Optional[AbstractRoutingService] = None,
        speed_factor: float = 1.0,
        is_volunteer: bool = False,
        base: Optional["RescueBase"] = None,
        quad_speed_factor: float = 2.6,
        verbose: bool = True,
        foot_speed_factor: Optional[float] = None,
        has_permanent_quad: bool = False,
        energy_tracker: Optional[AbstractRescuerEnergyTracker] = None,
        quad_controller: Optional[AbstractQuadMobilityController] = None,
        evacuation_policy: Optional[AbstractEvacuationPolicy] = None,
        energy_estimator: Optional[AbstractMissionEnergyEstimator] = None,
        equipment_policy: Optional[AbstractEquipmentRequirementPolicy] = None,
        quad_route_planner: Optional[QuadRoutePlanner] = None,
        search_manager: Optional[SearchManager] = None,
        tactic_selector: Optional[AbstractTacticSelector] = None,
        recorder: Optional["AbstractSimulationRecorder"] = None,
    ):
        if routing_service is None:
            raise ValueError("Wymagane jest przekazanie routing_service do obiektu Rescuer.")
        resolved_base_node = (
            base_node
            if base_node is not None
            else (
                base.node_id
                if (base is not None and base.node_id is not None)
                else (base.base_id if base is not None else None)
            )
        )
        if resolved_base_node is None:
            raise ValueError("Wymagane jest podanie base_node lub obiektu RescueBase.")

        self.env = env
        self.agent_id = agent_id
        self.base: Optional["RescueBase"] = base
        self.base_node = resolved_base_node
        self.current_node = resolved_base_node
        self.routing_service = routing_service
        self.speed_factor = speed_factor
        self.foot_speed_factor: float = (
            float(foot_speed_factor) if foot_speed_factor is not None else float(speed_factor)
        )
        self.quad_speed_factor = quad_speed_factor
        self.has_permanent_quad: bool = bool(has_permanent_quad)
        self.is_volunteer = is_volunteer
        self.disable_quads: bool = False
        self._using_base_quad: bool = False
        self._carrying_stretcher: bool = False
        self._carrying_aed: bool = False

        # Komponenty domenowe (SOLID / DI z bezpiecznymi wartościami domyślnymi)
        self.equipment_policy: AbstractEquipmentRequirementPolicy = (
            equipment_policy if equipment_policy is not None else GOPREquipmentRequirementPolicy()
        )
        self.energy_tracker: AbstractRescuerEnergyTracker = (
            energy_tracker if energy_tracker is not None else RescuerEnergyTracker()
        )
        self.energy_estimator: AbstractMissionEnergyEstimator = (
            energy_estimator if energy_estimator is not None else MissionEnergyEstimator()
        )
        self._solo_quad_controller: AbstractQuadMobilityController = (
            quad_controller
            if quad_controller is not None
            else QuadMobilityController(has_permanent_quad=has_permanent_quad)
        )
        self.evacuation_policy: AbstractEvacuationPolicy = (
            evacuation_policy
            if evacuation_policy is not None
            else EvacuationPolicy(equipment_policy=self.equipment_policy)
        )
        self.quad_route_planner: QuadRoutePlanner = quad_route_planner or QuadRoutePlanner()
        self.search_manager: SearchManager = search_manager or SearchManager()
        self.tactic_selector: AbstractTacticSelector = tactic_selector or ProfileTacticSelector()

        self.energy_tracker.mark_idle_in_base(float(env.now))

        self.state: RescuerState = RescuerState.IDLE
        self.current_incident: Incident | None = None
        self.patrol_group: Optional["PatrolGroup"] = None
        self.process: simpy.Process | None = None
        # Pozycja pośrednia na krawędzi (u, v, ułamek_postępu_od_u_do_v) po przerwaniu marszu
        self._mid_edge: tuple[Any, Any, float] | None = None
        self._remaining_mobilization: float = 0.0
        self._forced_mobilization_delay: Optional[float] = None
        self._needs_mobilization: bool = False
        self._active_evacuation_plan: Optional[EvacuationPlan] = None
        self._waiting_for_team_assembly: bool = False

        self.dispatcher: Any = None
        self.verbose: bool = bool(verbose)
        self.recorder: Optional["AbstractSimulationRecorder"] = recorder
        if self.recorder is not None:
            self.recorder.register_rescuer(self)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    @property
    def active_quad_controller(self) -> Optional[AbstractQuadMobilityController]:
        """
        Jedno źródło prawdy o stanie quada: zwraca współdzielony kontroler `patrol_group.quad_controller`,
        gdy ratownik działa w grupie, lub jego indywidualny kontroler `_solo_quad_controller` w trybie solo.
        """
        if self.patrol_group is not None and self.patrol_group.quad_controller is not None:
            return self.patrol_group.quad_controller
        return self._solo_quad_controller

    @property
    def is_using_quad(self) -> bool:
        """
        Czy ratownik porusza się obecnie na quadzie (jedno źródło prawdy: współdzielony
        `active_quad_controller.is_mounted`, z fallbackiem dla trwałego pojazdu).
        """
        if self.disable_quads:
            return False
        controller = self.active_quad_controller
        if controller is not None:
            return controller.is_mounted
        return self._using_base_quad or self.has_permanent_quad

    @property
    def has_stretcher(self) -> bool:
        """Czy ratownik pobrał z bazy nosze alpejskie na bieżący wyjazd."""
        return self._carrying_stretcher

    @property
    def has_aed(self) -> bool:
        """Czy ratownik pobrał z bazy defibrylator AED na bieżący wyjazd."""
        return self._carrying_aed

    @property
    def effective_speed_factor(self) -> float:
        """
        Bieżący mnożnik prędkości uwzględniający:
        - ewentualną jazdę na quadzie (gdy quady nie są wyłączone),
        - zsynchronizowane tempo marszu zwartej grupy ratowniczej (`PatrolGroup`) wraz z `K_fatigue`,
        - prędkość pieszą `foot_speed_factor * K_fatigue` po zsiadaniu z quada.
        """
        if not self.disable_quads and self.is_using_quad:
            if self.patrol_group is not None and self.patrol_group.sync_speed and self.patrol_group.members:
                return min(
                    max(float(m.foot_speed_factor), float(m.quad_speed_factor))
                    for m in self.patrol_group.members
                )
            return max(self.foot_speed_factor, self.quad_speed_factor)
        if self.patrol_group is not None and self.patrol_group.sync_speed:
            return self.patrol_group.effective_group_speed_factor(
                now_min=float(self.env.now), include_fatigue=True
            )
        fatigue = (
            self.energy_tracker.speed_fatigue_modifier(float(self.env.now))
            if self.energy_tracker is not None
            else 1.0
        )
        return max(0.05, self.foot_speed_factor * fatigue)

    def _get_weather(self) -> Optional[WeatherConditions]:
        """Pobiera bieżące warunki pogodowe z dyspozytora lub serwisu trasowania."""
        if self.dispatcher is not None and getattr(self.dispatcher, "weather", None) is not None:
            return self.dispatcher.weather
        return getattr(self.routing_service, "weather", None)

    def _is_group_leader(self) -> bool:
        """Zwraca `True`, jeśli ratownik działa solo lub jest dowódcą/nawigatorem `PatrolGroup`."""
        return self.patrol_group is None or self.patrol_group.leader is self

    def _current_total_load_kg(self) -> float:
        """
        Oblicza bieżącą całkowitą masę ekwipunku [kg] niesionego przez ratownika
        (plecak bazowy 13.6 kg + AED + puste nosze lub udział w ewakuacji noszowej wg `EquipmentLoadSpec`).
        """
        spec = self.equipment_policy.load_spec
        if self._active_evacuation_plan is not None and self._active_evacuation_plan.requires_evacuation:
            aed_mass = spec.aed_mass_kg if self._carrying_aed else 0.0
            return spec.base_pack_kg + aed_mass + float(self._active_evacuation_plan.extra_load_per_rescuer_kg)

        team_size = (
            self.patrol_group.size
            if (self.patrol_group is not None and self.patrol_group.size > 0)
            else 1
        )
        extra = self.equipment_policy.compute_extra_load_per_rescuer_kg(
            has_aed=self._carrying_aed,
            has_empty_stretcher=self._carrying_stretcher,
            is_evacuating_stretcher=False,
            team_size=team_size,
        )
        return spec.base_pack_kg + extra

    def _compute_edge_speed_factor(self, u: Any, v: Any, is_quad_mounted: bool) -> float:
        """
        Wylicza dynamiczny mnożnik prędkości dla konkretnej krawędzi `u -> v`:
        - jazda quadem ATV,
        - ewakuacja (`EVACUATING`) z redukcją Campbell-Sullivan `0.47x` (`0.35x` na stromym > 15°),
        - marsz z pustymi noszami (`0.77x`),
        - bieżące zmęczenie `K_fatigue(env.now)` (Wu & Wang, 2002) aktualizowane na każdej krawędzi.
        """
        if is_quad_mounted and not self.disable_quads:
            if self.patrol_group is not None and self.patrol_group.sync_speed and self.patrol_group.members:
                return min(
                    max(float(m.foot_speed_factor), float(m.quad_speed_factor))
                    for m in self.patrol_group.members
                )
            return max(float(self.foot_speed_factor), float(self.quad_speed_factor))

        if self.patrol_group is not None and self.patrol_group.sync_speed and self.patrol_group.members:
            base_foot = self.patrol_group.effective_group_speed_factor(
                now_min=float(self.env.now), include_fatigue=True
            )
            carrying_empty_stretcher = any(m.has_stretcher for m in self.patrol_group.members)
        else:
            fatigue = (
                self.energy_tracker.speed_fatigue_modifier(float(self.env.now))
                if self.energy_tracker is not None
                else 1.0
            )
            base_foot = max(0.05, float(self.foot_speed_factor) * fatigue)
            carrying_empty_stretcher = self._carrying_stretcher

        if self._active_evacuation_plan is not None and self._active_evacuation_plan.requires_evacuation:
            # Gdy ewakuację prowadzi połączony zespół z kilku PatrolGroup (np. 2+2 do noszy),
            # wszystkie podgrupy idą równym tempem najwolniejszego ratownika na miejscu akcji.
            evac_base_foot = base_foot
            inc = self.current_incident
            if inc is not None and self.dispatcher is not None and len(inc._rescuer_arrival_map) > 1:
                now_min = float(self.env.now)
                co_speeds = []
                for other in self.dispatcher.rescuers:
                    if other.agent_id in inc._rescuer_arrival_map and other.current_incident is inc:
                        o_fat = (
                            other.energy_tracker.speed_fatigue_modifier(now_min)
                            if other.energy_tracker is not None
                            else 1.0
                        )
                        co_speeds.append(max(0.05, float(other.foot_speed_factor) * o_fat))
                if co_speeds:
                    evac_base_foot = min(evac_base_foot, min(co_speeds))
            return self.evacuation_policy.edge_evacuation_speed_factor(
                u=u,
                v=v,
                base_team_speed_factor=evac_base_foot,
                plan=self._active_evacuation_plan,
                routing_service=self.routing_service,
            )

        if carrying_empty_stretcher:
            return max(0.05, base_foot * self.evacuation_policy.kinematics.empty_stretcher_speed_ratio)

        return max(0.05, base_foot)

    def _checkout_base_equipment(self, incident: Incident) -> None:
        """
        Pobiera sprzęt z garażu i magazynu bazy przy wyruszeniu ratownika do zdarzenia:
        - quady dla całej grupy przez atomowy `QuadMobilityController` + `QuadRoutePlanner` (Park & Hike),
        - nosze alpejskie i defibrylator AED wg `GOPREquipmentRequirementPolicy`.
        """
        if (
            self.base is None
            or self.current_node != self.base_node
            or self._mid_edge is not None
        ):
            return

        controller = self.active_quad_controller
        if (
            controller is not None
            and not self.disable_quads
            and incident.target_node != self.current_node
        ):
            group_size = (
                self.patrol_group.size
                if (self.patrol_group is not None and self.patrol_group.size > 0)
                else 1
            )
            foot_speed = (
                self.patrol_group.effective_group_speed_factor(float(self.env.now), True)
                if (self.patrol_group is not None and self.patrol_group.sync_speed)
                else self.foot_speed_factor
            )
            quad_speed = max(foot_speed, float(self.quad_speed_factor))
            plan = self.quad_route_planner.plan_route(
                origin=self.current_node,
                destination=incident.target_node,
                routing_service=self.routing_service,
                quad_speed_factor=quad_speed,
                foot_speed_factor=foot_speed,
                weather=self._get_weather(),
            )
            had_quads = controller.checked_out_quads > 0
            checked_out = controller.try_checkout_for_group(
                base=self.base,
                group_size=group_size,
                route_plan=plan,
                disable_quads=self.disable_quads,
            )
            self._using_base_quad = controller.checked_out_quads > 0
            if checked_out and not had_quads and controller.checked_out_quads > 0:
                self._log(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Pobiera {controller.checked_out_quads} quad(y) "
                    f"z garażu bazy {self.base.name} (pozostało: {self.base.available_quads})."
                )

        required_eq = self.equipment_policy.required_equipment(incident)
        if (
            EquipmentItem.STRETCHER in required_eq
            and not self._carrying_stretcher
            and incident.stretcher_holder is None
            and self.base.checkout_stretcher()
        ):
            self._carrying_stretcher = True
            incident.stretcher_holder = self.agent_id
            self._log(
                f"[{self.env.now:.1f} min] {self.agent_id}: Pobiera nosze alpejskie z magazynu bazy {self.base.name} "
                f"(pozostało: {self.base.available_stretchers})."
            )

        if (
            EquipmentItem.AED in required_eq
            and not self._carrying_aed
            and incident.aed_holder is None
            and self.base.checkout_aed()
        ):
            self._carrying_aed = True
            incident.aed_holder = self.agent_id
            self._log(
                f"[{self.env.now:.1f} min] {self.agent_id}: Pobiera defibrylator AED z magazynu bazy {self.base.name} "
                f"(pozostało: {self.base.available_aed})."
            )
        if self.recorder is not None:
            self.recorder.record_base_inventory(float(self.env.now), self.base)

    def _return_base_equipment(self) -> None:
        """
        Zwraca pobrany sprzęt (quady, nosze, AED) wyłącznie po fizycznym powrocie
        do macierzystej stacji `base_node` (nigdy w obcej bazie przekazania PRM!).
        Resetuje również stan kontrolera `has_permanent_quad` w trybie bez `RescueBase`.
        """
        if self.current_node != self.base_node or self._mid_edge is not None:
            return

        controller = self.active_quad_controller
        if controller is not None:
            controller.return_quads_to_home_base(
                base=self.base,
                current_node=self.current_node,
                home_base_node=self.base_node,
            )
            self._using_base_quad = False
        elif self.base is not None and self._using_base_quad:
            self.base.return_quad()
            self._using_base_quad = False

        if self.base is None:
            return

        if self._carrying_stretcher:
            self.base.return_stretcher()
            self._carrying_stretcher = False
        if self._carrying_aed:
            self.base.return_aed()
            self._carrying_aed = False
        if self.recorder is not None:
            self.recorder.record_quad_remounted(float(self.env.now), self)
            self.recorder.record_base_inventory(float(self.env.now), self.base)

    def _safe_reverse_edge_time(
        self,
        u: Any,
        v: Any,
        forward_time: float,
        speed: Optional[float] = None,
        is_quad: Optional[bool] = None,
    ) -> float:
        """Zwraca czas przejścia krawędzi powrotnej (v -> u) lub przybliżenie czasem przednim."""
        eff_speed = self.effective_speed_factor if speed is None else speed
        quad_flag = self.is_using_quad if is_quad is None else is_quad
        try:
            return self.routing_service.get_edge_travel_time(
                v, u, speed_factor=eff_speed, weather=self._get_weather(), is_quad=quad_flag
            )
        except (KeyError, ValueError):
            return forward_time

    def estimate_eta(
        self,
        destination: Any,
        speed_override: Optional[float] = None,
        extra_mob_delay: float = 0.0,
    ) -> float:
        """
        Szacuje rzeczywisty czas dotarcia (ETA) ratownika do zadanego węzła z uwzględnieniem:
        - ewentualnego położenia pomiędzy węzłami (po wcześniejszym przerwaniu marszu),
        - czasu mobilizacji ochotnika (lub zbiórki grupy w bazie),
        - dostępnego wolnego quada w garażu bazy macierzystej (wraz z wariantem Park & Hike).
        """
        mob_delay = float(extra_mob_delay)
        if self.state == RescuerState.MOBILIZING:
            mob_delay = max(mob_delay, self._remaining_mobilization)
        elif self.is_volunteer and self.state == RescuerState.IDLE and self.current_node == self.base_node:
            mob_delay = max(mob_delay, DEFAULT_VOLUNTEER_MOBILIZATION_MIN)

        weather = self._get_weather()
        can_take_garage_quad = (
            not self.disable_quads
            and speed_override is None
            and self.state == RescuerState.IDLE
            and self.current_node == self.base_node
            and self._mid_edge is None
            and self.base is not None
            and self.base.available_quads > 0
            and destination != self.current_node
        )

        if self._mid_edge is None and not self.disable_quads and (can_take_garage_quad or (speed_override is None and self.is_using_quad)):
            foot_speed = (
                self.foot_speed_factor
                * (self.energy_tracker.speed_fatigue_modifier(float(self.env.now)) if self.energy_tracker else 1.0)
            )
            quad_speed = max(float(self.foot_speed_factor), float(self.quad_speed_factor))
            plan = self.quad_route_planner.plan_route(
                origin=self.current_node,
                destination=destination,
                routing_service=self.routing_service,
                quad_speed_factor=quad_speed,
                foot_speed_factor=max(0.1, foot_speed),
                weather=weather,
            )
            if plan.use_quad:
                return mob_delay + float(plan.estimated_total_time_min)

        if speed_override is not None:
            est_speed = float(speed_override)
            est_quad = False
        else:
            est_speed = self.effective_speed_factor
            est_quad = self.is_using_quad and self.routing_service.is_quad_accessible(
                self.current_node, destination
            )

        if self._mid_edge is None:
            return mob_delay + self.routing_service.get_travel_time(
                self.current_node, destination, speed_factor=est_speed, weather=weather, is_quad=est_quad
            )

        u, v, frac = self._mid_edge
        t_uv = self.routing_service.get_edge_travel_time(
            u, v, speed_factor=est_speed, weather=weather, is_quad=est_quad
        )
        t_vu = self._safe_reverse_edge_time(u, v, t_uv, speed=est_speed, is_quad=est_quad)

        via_v = (1.0 - frac) * t_uv + self.routing_service.get_travel_time(
            v, destination, speed_factor=est_speed, weather=weather, is_quad=est_quad
        )
        via_u = frac * t_vu + self.routing_service.get_travel_time(
            u, destination, speed_factor=est_speed, weather=weather, is_quad=est_quad
        )
        return mob_delay + min(via_v, via_u)

    def assign_incident(
        self,
        incident: Incident,
        mobilization_delay: Optional[float] = None,
    ) -> simpy.Process:
        """
        Przypisanie incydentu ratownikowi (opcjonalnie ze zsynchronizowanym czasem zbiórki grupy w bazie).
        """
        self.current_incident = incident
        if self.agent_id not in incident.assigned_rescuers:
            incident.assigned_rescuers.append(self.agent_id)

        if self.state == RescuerState.IDLE and self.current_node == self.base_node and self._mid_edge is None:
            self._needs_mobilization = True
            if mobilization_delay is not None:
                self._forced_mobilization_delay = float(mobilization_delay)

        if self.process is None or not self.process.is_alive:
            self.process = self.env.process(self._mission_lifecycle())
        return self.process

    def _resolve_mid_edge(self, destination: Any, allow_quad: bool = True) -> Generator[Timeout, Any, bool]:
        """
        Dokończenie lub zawrócenie z częściowo pokonanej krawędzi (brak teleportacji przy Interrupt)
        z dokładnym rozliczeniem ułamka wydatkowanej energii [kJ].
        """
        if self._mid_edge is None:
            return True

        u, v, frac = self._mid_edge
        weather = self._get_weather()
        quad_flag = allow_quad and self.is_using_quad
        eff_speed = self._compute_edge_speed_factor(u, v, is_quad_mounted=quad_flag)
        load_kg = self._current_total_load_kg()

        t_uv = self.routing_service.get_edge_travel_time(
            u, v, speed_factor=eff_speed, weather=weather, is_quad=quad_flag
        )
        t_vu = self._safe_reverse_edge_time(u, v, t_uv, speed=eff_speed, is_quad=quad_flag)

        try:
            rem_v = self.routing_service.get_travel_time(
                v, destination, speed_factor=eff_speed, weather=weather, is_quad=quad_flag
            )
            rem_u = self.routing_service.get_travel_time(
                u, destination, speed_factor=eff_speed, weather=weather, is_quad=quad_flag
            )
        except Exception:
            rem_v = self.routing_service.get_travel_time(
                v, destination, speed_factor=eff_speed, weather=weather, is_quad=False
            )
            rem_u = self.routing_service.get_travel_time(
                u, destination, speed_factor=eff_speed, weather=weather, is_quad=False
            )

        via_v = (1.0 - frac) * t_uv + rem_v
        via_u = frac * t_vu + rem_u

        if via_v <= via_u:
            rem_frac = max(0.0, 1.0 - frac)
            rem_time = rem_frac * t_uv
            t0 = self.env.now
            if self.recorder is not None and rem_time > 0.0:
                self.recorder.record_rescuer_edge_start(
                    float(self.env.now),
                    self,
                    u,
                    v,
                    f0=frac,
                    expected_f1=1.0,
                    expected_duration=rem_time,
                    is_quad=quad_flag,
                )
            try:
                if rem_time > 0.0:
                    yield self.env.timeout(rem_time)
                self.current_node = v
                self._mid_edge = None
                kj = self.energy_estimator.calculate_edge_traversal_kj(
                    u, v, t_uv, self.routing_service, total_load_kg=load_kg,
                    is_quad_mounted=quad_flag, weather=weather, fraction=rem_frac
                )
                self.energy_tracker.consume_kj(kj, float(self.env.now))
                if self.recorder is not None and rem_time > 0.0:
                    self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=1.0, interrupted=False)
                return True
            except simpy.Interrupt as inter:
                dt = max(0.0, self.env.now - t0)
                delta_frac = (dt / t_uv) if t_uv > 0 else rem_frac
                kj = self.energy_estimator.calculate_edge_traversal_kj(
                    u, v, t_uv, self.routing_service, total_load_kg=load_kg,
                    is_quad_mounted=quad_flag, weather=weather, fraction=min(rem_frac, delta_frac)
                )
                self.energy_tracker.consume_kj(kj, float(self.env.now))
                new_frac = min(1.0, frac + delta_frac)
                if new_frac >= 1.0 - 1e-9:
                    self.current_node = v
                    self._mid_edge = None
                else:
                    self._mid_edge = (u, v, new_frac)
                if self.recorder is not None and rem_time > 0.0:
                    self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=new_frac, interrupted=True)
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
                return False
        else:
            rem_frac = max(0.0, frac)
            rem_time = rem_frac * t_vu
            t0 = self.env.now
            if self.recorder is not None and rem_time > 0.0:
                self.recorder.record_rescuer_edge_start(
                    float(self.env.now),
                    self,
                    u,
                    v,
                    f0=frac,
                    expected_f1=0.0,
                    expected_duration=rem_time,
                    is_quad=quad_flag,
                )
            try:
                if rem_time > 0.0:
                    yield self.env.timeout(rem_time)
                self.current_node = u
                self._mid_edge = None
                kj = self.energy_estimator.calculate_edge_traversal_kj(
                    v, u, t_vu, self.routing_service, total_load_kg=load_kg,
                    is_quad_mounted=quad_flag, weather=weather, fraction=rem_frac
                )
                self.energy_tracker.consume_kj(kj, float(self.env.now))
                if self.recorder is not None and rem_time > 0.0:
                    self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=0.0, interrupted=False)
                return True
            except simpy.Interrupt as inter:
                dt = max(0.0, self.env.now - t0)
                delta_frac = (dt / t_vu) if t_vu > 0 else rem_frac
                kj = self.energy_estimator.calculate_edge_traversal_kj(
                    v, u, t_vu, self.routing_service, total_load_kg=load_kg,
                    is_quad_mounted=quad_flag, weather=weather, fraction=min(rem_frac, delta_frac)
                )
                self.energy_tracker.consume_kj(kj, float(self.env.now))
                new_frac = max(0.0, frac - delta_frac)
                if new_frac <= 1e-9:
                    self.current_node = u
                    self._mid_edge = None
                else:
                    self._mid_edge = (u, v, new_frac)
                if self.recorder is not None and rem_time > 0.0:
                    self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=new_frac, interrupted=True)
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
                return False

    def _walk_path_segment(self, destination: Any, is_quad_leg: bool) -> Generator[Timeout, Any, bool]:
        """
        Pokonuje jednorodny odcinek trasy (wyłącznie quad albo wyłącznie pieszo) krawędź po krawędzi,
        aktualizując `eff_speed` (w tym `K_fatigue`) i pobierając dokładną energię na każdej krawędzi.
        """
        if self.current_node == destination:
            return True

        weather = self._get_weather()
        init_speed = self._compute_edge_speed_factor(self.current_node, destination, is_quad_mounted=is_quad_leg)
        try:
            path = self.routing_service.get_path(
                self.current_node, destination, speed_factor=init_speed, weather=weather, is_quad=is_quad_leg
            )
        except Exception:
            if is_quad_leg:
                controller = self.active_quad_controller
                if controller is not None and controller.is_mounted:
                    controller.park_quad(self.current_node)
                    if self.recorder is not None:
                        self.recorder.record_quad_parked(float(self.env.now), self, self.current_node)
                is_quad_leg = False
                init_speed = self._compute_edge_speed_factor(
                    self.current_node, destination, is_quad_mounted=False
                )
                path = self.routing_service.get_path(
                    self.current_node, destination, speed_factor=init_speed, weather=weather, is_quad=False
                )
            else:
                raise

        if len(path) <= 1:
            return True

        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            eff_speed = self._compute_edge_speed_factor(u, v, is_quad_mounted=is_quad_leg)
            t_edge = self.routing_service.get_edge_travel_time(
                u, v, speed_factor=eff_speed, weather=weather, is_quad=is_quad_leg
            )
            load_kg = self._current_total_load_kg()
            t0 = self.env.now
            if self.recorder is not None:
                self.recorder.record_rescuer_edge_start(
                    float(self.env.now),
                    self,
                    u,
                    v,
                    f0=0.0,
                    expected_f1=1.0,
                    expected_duration=t_edge,
                    is_quad=is_quad_leg,
                )
            try:
                yield self.env.timeout(t_edge)
                self.current_node = v
                self._mid_edge = None
                kj = self.energy_estimator.calculate_edge_traversal_kj(
                    u, v, t_edge, self.routing_service, total_load_kg=load_kg,
                    is_quad_mounted=is_quad_leg, weather=weather, fraction=1.0
                )
                self.energy_tracker.consume_kj(kj, float(self.env.now))
                if self.recorder is not None:
                    self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=1.0, interrupted=False)
            except simpy.Interrupt as inter:
                dt = max(0.0, self.env.now - t0)
                frac = min(1.0, max(0.0, dt / t_edge)) if t_edge > 0 else 1.0
                kj = self.energy_estimator.calculate_edge_traversal_kj(
                    u, v, t_edge, self.routing_service, total_load_kg=load_kg,
                    is_quad_mounted=is_quad_leg, weather=weather, fraction=frac
                )
                self.energy_tracker.consume_kj(kj, float(self.env.now))
                if frac >= 1.0 - 1e-9:
                    self.current_node = v
                    self._mid_edge = None
                elif frac <= 1e-9:
                    self.current_node = u
                    self._mid_edge = None
                else:
                    self.current_node = u
                    self._mid_edge = (u, v, frac)
                if self.recorder is not None:
                    self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=frac, interrupted=True)
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Otrzymano rozkaz przerwania marszu! ({inter.cause})")
                return False
        return True

    def _travel_to(self, destination: Any, allow_quad: bool = True) -> Generator[Timeout, Any, bool]:
        """
        Pokonuje trasę do węzła docelowego z obsługą:
        - bezstratnego przerywania w połowie krawędzi (`_resolve_mid_edge`),
        - wariantu Park & Hike (`dismount_node` + `park_quad`) gdy cel leży poza szlakiem `quad_accessible`,
        - dynamicznego poboru energii i zmęczenia na każdej krawędzi.
        """
        if self._mid_edge is not None:
            resolved = yield from self._resolve_mid_edge(destination, allow_quad=allow_quad)
            if not resolved:
                return False

        if self.current_node == destination:
            return True

        controller = self.active_quad_controller
        if (
            allow_quad
            and not self.disable_quads
            and controller is not None
            and controller.parked_at_node is not None
            and controller.parked_at_node == self.current_node
        ):
            controller.remount_quad(self.current_node)
            if self.recorder is not None:
                self.recorder.record_quad_remounted(float(self.env.now), self)

        if allow_quad and not self.disable_quads and self.is_using_quad:
            if self.routing_service.is_quad_accessible(self.current_node, destination):
                return (yield from self._walk_path_segment(destination, is_quad_leg=True))

            # Cel nieosiągalny w 100% po quad_accessible -> dwuetapowy Park & Hike
            foot_speed = (
                self.patrol_group.effective_group_speed_factor(float(self.env.now), True)
                if (self.patrol_group is not None and self.patrol_group.sync_speed)
                else max(0.1, self.foot_speed_factor * self.energy_tracker.speed_fatigue_modifier(float(self.env.now)))
            )
            quad_speed = max(foot_speed, float(self.quad_speed_factor))
            plan = self.quad_route_planner.plan_route(
                origin=self.current_node,
                destination=destination,
                routing_service=self.routing_service,
                quad_speed_factor=quad_speed,
                foot_speed_factor=foot_speed,
                weather=self._get_weather(),
            )
            if plan.use_quad and plan.dismount_node is not None and plan.dismount_node != self.current_node:
                reached_dismount = yield from self._walk_path_segment(plan.dismount_node, is_quad_leg=True)
                if not reached_dismount:
                    return False

            if controller is not None and controller.is_mounted:
                controller.park_quad(self.current_node)
                if self.recorder is not None:
                    self.recorder.record_quad_parked(float(self.env.now), self, self.current_node)
                self._log(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Park & Hike — pozostawia quad w węźle "
                    f"{self.current_node} i kontynuuje pieszo do {destination}."
                )
            return (yield from self._walk_path_segment(destination, is_quad_leg=False))

        return (yield from self._walk_path_segment(destination, is_quad_leg=False))

    def _mission_lifecycle(self):
        """
        Cykl życia misji ratunkowej w czasie SimPy łączący Tryb A (znana lokalizacja) i Tryb B (WiSAR SEARCH),
        mobilizację, parkowanie quada, fazę `ON_SCENE`, nieprzerywalną `EVACUATING` oraz `RETURNING` -> `IDLE`.
        """
        while True:
            # 1. Mobilizacja ochotnika lub wspólna zbiórka patrolu w bazie (odporna na przerwania Triage)
            if (
                self.current_incident is not None
                and self._needs_mobilization
                and self.current_node == self.base_node
                and self._mid_edge is None
            ):
                self._needs_mobilization = False
                mob_delay = (
                    self._forced_mobilization_delay
                    if self._forced_mobilization_delay is not None
                    else (DEFAULT_VOLUNTEER_MOBILIZATION_MIN if self.is_volunteer else 0.0)
                )
                self._forced_mobilization_delay = None
                if mob_delay > 1e-9:
                    self.state = RescuerState.MOBILIZING
                    self._remaining_mobilization = mob_delay
                    if self.recorder is not None:
                        self.recorder.record_rescuer_stationary(float(self.env.now), self)
                    if self.is_volunteer:
                        self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Wezwanie ochotnika. Mobilizacja ({mob_delay:.1f} min)...")
                    else:
                        self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Zbiórka zespołu w bazie ({mob_delay:.1f} min)...")
                    while self._remaining_mobilization > 1e-9:
                        t0 = self.env.now
                        try:
                            yield self.env.timeout(self._remaining_mobilization)
                            self._remaining_mobilization = 0.0
                        except simpy.Interrupt as inter:
                            elapsed = self.env.now - t0
                            self._remaining_mobilization = max(0.0, self._remaining_mobilization - elapsed)
                            self._log(
                                f"[{self.env.now:.1f} min] {self.agent_id}: Przekierowanie w trakcie mobilizacji! ({inter.cause})"
                            )
                            if self.current_incident is None:
                                break

            # 2. Wyjście z bazy -> zatwierdzenie regeneracji glikogenu i pobranie sprzętu
            if self.current_incident is not None:
                if self.energy_tracker is not None:
                    self.energy_tracker.mark_active_departure(float(self.env.now))
                self._checkout_base_equipment(self.current_incident)

            # 3. Pętla obsługi incydentu (lub kolejnych incydentów pobieranych z kolejki)
            while self.current_incident is not None:
                incident = self.current_incident
                self.state = RescuerState.EN_ROUTE
                if self.recorder is not None:
                    self.recorder.record_rescuer_stationary(float(self.env.now), self)
                en_route_target = incident.target_node
                if (
                    str(incident.incident_type).upper() == "SEARCH"
                    and incident.search_context is not None
                    and incident.search_context.is_lpb_resolved
                    and incident.target_node in incident.search_context.visited_nodes
                    and incident.search_context.poa_model is not None
                ):
                    # Kolejna zmiana WiSAR po przeszukaniu LKP udaje się bezpośrednio do nieodwiedzonego
                    # sektora o najwyższym prawdopodobieństwie POA zamiast powtarzać marsz do LKP.
                    grp_key = self.patrol_group.group_id if self.patrol_group is not None else self.agent_id
                    for cand_node, poa in incident.search_context.poa_model.top_candidate_nodes(limit=12):
                        if (
                            poa > 0.0
                            and cand_node not in incident.search_context.visited_nodes
                            and not any(
                                g != grp_key and n == cand_node
                                for g, n in incident.search_context.claimed_targets.items()
                            )
                        ):
                            en_route_target = cand_node
                            break
                self._log(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Wyrusza do wypadku {incident.incident_id} "
                    f"(węzeł {en_route_target})..."
                )
                reached_target = yield from self._travel_to(en_route_target, allow_quad=True)
                if not reached_target:
                    # Marsz przerwany przez dyspozytora (Triage) -> sprawdzamy nowy cel
                    continue
                # Tryb B: Poszukiwania osoby zaginionej (SEARCH / WiSAR)
                if str(incident.incident_type).upper() == "SEARCH":
                    found_by_us = yield from self._execute_search_phase(incident)
                    if self.current_incident is not incident:
                        # Wywłaszczenie Triage podczas SEARCHING
                        continue
                    if not found_by_us:
                        ctx = incident.search_context
                        found_by_other = bool(
                            ctx is not None and ctx.found_event is not None and ctx.found_event.triggered
                        )
                        self.current_incident = None
                        if found_by_other and self.dispatcher:
                            self.state = (
                                RescuerState.IDLE
                                if (self.current_node == self.base_node and self._mid_edge is None)
                                else RescuerState.RETURNING
                            )
                            if self.recorder is not None:
                                self.recorder.record_rescuer_stationary(float(self.env.now), self)
                            if self.patrol_group is not None and len(self.patrol_group.members) > 1:
                                if any(m.current_incident is incident for m in self.patrol_group.members):
                                    try:
                                        yield self.env.timeout(0)
                                    except simpy.Interrupt:
                                        pass
                                    if self.current_incident is not None:
                                        continue
                                elif self.dispatcher.notify_rescuer_available(self):
                                    continue
                            elif self.dispatcher.notify_rescuer_available(self):
                                continue
                        # Shift handover (niska energia) lub pusta kolejka -> powrót do bazy
                        break

                # Faza ON_SCENE (Tryb A oraz Tryb B po odnalezieniu poszkodowanego)
                completed_on_scene = yield from self._execute_on_scene_phase(incident)
                if not completed_on_scene or self.current_incident is not incident:
                    continue

                # Faza EVACUATING (nieprzerywalny transport pacjenta do najbliższej działającej stacji PRM)
                yield from self._execute_evacuation_phase(incident)
                self.current_incident = None

                # Jeśli ewakuacja zakończyła się w macierzystej bazie, oddajemy sprzęt przed podjęciem kolejnego zadania
                if self.current_node == self.base_node and self._mid_edge is None:
                    self._return_base_equipment()

                # Patrol z zaparkowanym quadem w terenie po powrocie ewakuacyjnym do bazy macierzystej
                # musi najpierw wspólnie odebrać pojazd w fazie RETURNING (nie miesza się z pulą IDLE bazy!).
                qc_after_evac = self.active_quad_controller
                must_recover_quad_first = bool(
                    self.current_node == self.base_node
                    and self._mid_edge is None
                    and qc_after_evac is not None
                    and qc_after_evac.parked_at_node is not None
                )

                if self.dispatcher and not must_recover_quad_first:
                    # Synchronizacja wieloosobowej grupy w tym samym tiku env.now przed zgłoszeniem do dyspozytora
                    if self.patrol_group is not None and len(self.patrol_group.members) > 1:
                        self.state = (
                            RescuerState.IDLE
                            if (self.current_node == self.base_node and self._mid_edge is None)
                            else RescuerState.RETURNING
                        )
                        if self.recorder is not None:
                            self.recorder.record_rescuer_stationary(float(self.env.now), self)
                        if any(m.current_incident is incident for m in self.patrol_group.members):
                            try:
                                yield self.env.timeout(0)
                            except simpy.Interrupt:
                                pass
                            if self.current_incident is not None:
                                self._checkout_base_equipment(self.current_incident)
                                continue
                        elif self.dispatcher.notify_rescuer_available(self):
                            if self.current_incident is not None:
                                self._checkout_base_equipment(self.current_incident)
                            continue
                    elif self.dispatcher.notify_rescuer_available(self):
                        if self.current_incident is not None:
                            self._checkout_base_equipment(self.current_incident)
                        continue

            # 4. RETURNING: Powrót do macierzystej bazy (z obowiązkowym odbiorem zaparkowanego quada)
            qc_ret = self.active_quad_controller
            has_parked_quad = bool(qc_ret is not None and qc_ret.parked_at_node is not None)
            if self.current_node != self.base_node or self._mid_edge is not None or has_parked_quad:
                reached_base = yield from self._execute_return_phase()
                if not reached_base:
                    if self.current_node == self.base_node and self._mid_edge is None:
                        self._return_base_equipment()
                    if self.current_incident is not None:
                        continue

            # 5. IDLE: Ratownik z powrotem w bazie macierzystej (zwrot sprzętu, rozwiązanie patrolu, regeneracja)
            self._return_base_equipment()
            if self.patrol_group is not None:
                self.patrol_group.remove_member(self)
            self.state = RescuerState.IDLE
            if self.energy_tracker is not None:
                self.energy_tracker.mark_idle_in_base(float(self.env.now))
            if self.recorder is not None:
                self.recorder.record_rescuer_stationary(float(self.env.now), self)
            self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Jest w bazie. Status: IDLE (gotowy do kolejnych wezwań).")
            if self.dispatcher and self.dispatcher.notify_rescuer_available(self):
                continue

            # Jeśli w kolejce nadal czekają zgłoszenia, ratownik regeneruje się etapowo w bazie:
            # najpierw do progu zmęczenia (30%), a potem sprawdza kolejkę co 10 min aż do 100% glikogenu.
            yield from self._wait_for_base_recovery_if_pending()
            if self.current_incident is not None:
                continue
            break

    def _wait_for_base_recovery_if_pending(self) -> Generator[Timeout, Any, None]:
        """
        Etapowa regeneracja w bazie macierzystej przy niepustej kolejce zgłoszeń:
        najpierw do progu zmęczenia (30%), następnie sprawdzanie kolejki co 10 min aż do 100% glikogenu.
        """
        while (
            self.dispatcher is not None
            and self.energy_tracker is not None
            and self.current_incident is None
            and self.state == RescuerState.IDLE
            and self.current_node == self.base_node
            and self._mid_edge is None
            and any(not inc.is_resolved for inc in self.dispatcher.pending_incidents)
        ):
            phys = self.energy_tracker.physiology
            if phys.base_recovery_kj_per_min <= 0.0:
                break
            curr_e = self.energy_tracker.current_energy_kj(float(self.env.now))
            if curr_e >= phys.max_glycogen_kj - 1e-6:
                break
            fatigue_kj = phys.fatigue_threshold_ratio * phys.max_glycogen_kj
            if curr_e < fatigue_kj - 1e-6:
                wait_min = max(0.01, (fatigue_kj - curr_e) / phys.base_recovery_kj_per_min + 0.01)
            else:
                time_to_full = (phys.max_glycogen_kj - curr_e) / phys.base_recovery_kj_per_min + 0.01
                wait_min = max(0.01, min(10.0, time_to_full))
            try:
                yield self.env.timeout(wait_min)
            except simpy.Interrupt:
                break
            if self.current_incident is not None:
                break
            if self.dispatcher.notify_rescuer_available(self):
                break

    def _idle_recovery_watcher_lifecycle(self):
        yield from self._wait_for_base_recovery_if_pending()
        if self.current_incident is not None:
            yield from self._mission_lifecycle()

    def ensure_idle_recovery_watcher(self) -> None:
        """
        Uruchamia proces oczekiwania na regenerację w bazie dla uśpionego ratownika `IDLE`,
        gdy w kolejce pojawi się nowe zgłoszenie, a jego poprzedni proces już się zakończył.
        Nie emituje żadnych dodatkowych zdarzeń `SimulationRecorder` ani logów.
        """
        if (
            self.state != RescuerState.IDLE
            or self.current_incident is not None
            or self.current_node != self.base_node
            or self._mid_edge is not None
            or (self.process is not None and self.process.is_alive)
            or self.energy_tracker is None
        ):
            return
        phys = self.energy_tracker.physiology
        if phys.base_recovery_kj_per_min <= 0.0:
            return
        if self.energy_tracker.current_energy_kj(float(self.env.now)) >= phys.max_glycogen_kj - 1e-6:
            return
        self.process = self.env.process(self._idle_recovery_watcher_lifecycle())

    # ------------------------------------------------------------------
    # Metody fazowe cyklu życia (Fazy 2–5 wg SOLID)
    # ------------------------------------------------------------------

    def _execute_on_scene_phase(self, incident: Incident) -> Generator[simpy.Event, Any, bool]:
        """
        Realizuje działania medyczne na miejscu wypadku (`ON_SCENE`):
        - rejestracja przybycia i odblokowanie bariery sprzętowej (`equipment_ready_event`) przez patrol ze sprzętem,
        - dla `FIRST_RESPONDER`: wczesna stabilizacja/RKO do chwili dotarcia AED/noszy wraz z poborem energii
          (Baubin et al. 1996 / Ainsworth et al. 2011),
        - oczekiwanie na pełny skład (`simpy.AllOf`), działania medyczne przez `rescue_duration`, pobór energii pracy
          oraz ustawienie `incident.is_resolved = True` i `resolved_time` przed wejściem w `EVACUATING`.
        """
        self.state = RescuerState.ON_SCENE
        incident.register_arrival(self.env, self.agent_id)
        arrived = len(incident._rescuer_arrival_map)
        if self.recorder is not None:
            if arrived == 1:
                self.recorder.record_incident_status(float(self.env.now), incident, "ON_SCENE")
            self.recorder.record_rescuer_stationary(float(self.env.now), self)
        self._log(
            f"[{self.env.now:.1f} min] {self.agent_id}: Dotarł na miejsce wypadku {incident.incident_id} "
            f"[{arrived}/{incident.required_rescuers} ratowników]."
        )

        role = incident.rescuer_roles.get(self.agent_id, MissionRole.FULL_ASSIGNMENT)
        req_eq = self.equipment_policy.required_equipment(incident)
        weather = self._get_weather()
        inc_type = str(incident.incident_type).upper()
        is_cardiac = inc_type == "CRITICAL_CARDIAC" or incident.priority >= Priority.CRITICAL

        brings_required = (
            role in (MissionRole.EQUIPMENT_SUPPORT, MissionRole.FULL_ASSIGNMENT)
            or not req_eq
            or (EquipmentItem.AED in req_eq and self._carrying_aed)
            or (EquipmentItem.STRETCHER in req_eq and self._carrying_stretcher)
        )
        if brings_required and incident.equipment_ready_event is not None:
            incident.mark_equipment_ready(self.env)

        if (
            role == MissionRole.FIRST_RESPONDER
            and incident.equipment_ready_event is not None
            and not incident.equipment_ready_event.triggered
        ):
            t_wait_start = self.env.now
            self._log(
                f"[{self.env.now:.1f} min] {self.agent_id}: [FIRST_RESPONDER] Rozpoczyna wczesną stabilizację "
                f"dla {incident.incident_id} w oczekiwaniu na zespół ze sprzętem..."
            )
            yield incident.equipment_ready_event
            wait_dur = max(0.0, float(self.env.now - t_wait_start))
            if wait_dur > 0.0 and self.energy_tracker is not None:
                stab_mode = (
                    RescuerActivityMode.ON_SCENE_CPR_SOLO
                    if is_cardiac
                    else RescuerActivityMode.ON_SCENE_TRAUMA_CARE
                )
                stab_kj = self.energy_estimator.metabolic_model.calculate_stationary_work_energy_kj(
                    duration_min=wait_dur,
                    activity_mode=stab_mode,
                    weather=weather,
                )
                self.energy_tracker.consume_kj(stab_kj, float(self.env.now))

        # Dla SEARCH: wyłącznie zespół/ratownik odnajdujący przechodzi w ON_SCENE (bez zakleszczenia AllOf w trybie solo)
        if inc_type == "SEARCH":
            finder_size = (
                self.patrol_group.size
                if (self.patrol_group is not None and self.patrol_group.size > 0)
                else 1
            )
            if finder_size < len(incident.arrival_events):
                untriggered = [ev for ev in incident.arrival_events if not ev.triggered]
                excess = len(incident.arrival_events) - finder_size
                for ev in untriggered[:max(0, excess)]:
                    if ev in incident.arrival_events:
                        incident.arrival_events.remove(ev)

        self._waiting_for_team_assembly = True
        try:
            if inc_type == "SEARCH" or all(ev.triggered for ev in incident.arrival_events):
                yield incident.get_team_assembly_condition(self.env)
            else:
                while any(not ev.triggered for ev in incident.arrival_events):
                    assembly = incident.get_team_assembly_condition(self.env)
                    res = yield simpy.AnyOf(
                        self.env,
                        [assembly, self.env.timeout(MAX_ASSEMBLY_WAIT_WITHOUT_REINFORCEMENT_MIN)],
                    )
                    if assembly in res:
                        break
                    # Po timeout bez wsparcia w drodze: awaryjnie realizuj akcję i ewakuację w obecnym składzie.
                    if (
                        len(incident.assigned_rescuers) < incident.required_rescuers
                        and len(incident._rescuer_arrival_map) >= 1
                    ):
                        untriggered = [ev for ev in incident.arrival_events if not ev.triggered]
                        excess = len(incident.arrival_events) - len(incident._rescuer_arrival_map)
                        for ev in untriggered[:max(0, excess)]:
                            if ev in incident.arrival_events:
                                incident.arrival_events.remove(ev)
                            if not ev.triggered:
                                ev.succeed()
                        if self.dispatcher is not None and incident in self.dispatcher.pending_incidents:
                            self.dispatcher.pending_incidents.remove(incident)
                        incident._emergency_understaffed_evac = True
                        break
        except simpy.Interrupt:
            return False
        finally:
            self._waiting_for_team_assembly = False

        self._log(
            f"[{self.env.now:.1f} min] {self.agent_id}: Rozpoczyna działania ratownicze "
            f"({incident.rescue_duration} min)..."
        )
        yield self.env.timeout(incident.rescue_duration)

        if self.energy_tracker is not None and incident.rescue_duration > 0.0:
            team_count = max(
                1,
                self.patrol_group.size
                if (self.patrol_group is not None and self.patrol_group.size > 0)
                else len(incident.assigned_rescuers),
            )
            if is_cardiac:
                work_mode = (
                    RescuerActivityMode.ON_SCENE_CPR_SOLO
                    if team_count == 1
                    else RescuerActivityMode.ON_SCENE_CPR_TEAM
                )
            else:
                work_mode = RescuerActivityMode.ON_SCENE_TRAUMA_CARE
            work_kj = self.energy_estimator.metabolic_model.calculate_stationary_work_energy_kj(
                duration_min=float(incident.rescue_duration),
                activity_mode=work_mode,
                weather=weather,
            )
            self.energy_tracker.consume_kj(work_kj, float(self.env.now))

        was_already_resolved = bool(incident.is_resolved)
        incident.is_resolved = True
        if incident.resolved_time is None:
            incident.resolved_time = self.env.now
        if self.recorder is not None:
            if not was_already_resolved:
                self.recorder.record_incident_status(float(self.env.now), incident, "RESOLVED")
            self.recorder.record_rescuer_stationary(float(self.env.now), self)
        self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Zakończył akcję ratunkową {incident.incident_id}!")
        return True

    def _execute_search_phase(self, incident: Incident) -> Generator[simpy.Event, Any, bool]:
        """
        Realizuje fazę `RescuerState.SEARCHING` (Tryb B WiSAR) po dotarciu do LKP:
        - jednorazowe wyznaczenie pozycji zaginionego (*One-Shot LPB*) w `SearchOperationContext`,
        - synchronizacja Lider–Skrzydłowi przez `GroupStepCoordinator`,
        - dobór potoku taktyk dla 6 kategorii ISRID (`ProfileTacticSelector`),
        - pojedynczy rzut detekcji na krok z `pod_multiplier` szyku i responsywnością kategorii,
        - kontrola rezerwy powrotnej i zlecenie *shift handover* przy niskim glikogenie.
        """
        self.state = RescuerState.SEARCHING
        if incident.lkp_arrival_time is None:
            incident.lkp_arrival_time = self.env.now
        if self.recorder is not None:
            self.recorder.record_rescuer_stationary(float(self.env.now), self)

        weather = self._get_weather()
        if incident.search_context is None:
            if isinstance(incident.lost_person_spec, LostPersonSpec):
                spec = incident.lost_person_spec
            else:
                fallback_delay = float(incident.report_delay_min) if incident.report_delay_min > 0.0 else 60.0
                spec = ISRIDLostPersonProfileSampler().derive_deterministic_profile(
                    incident_key=incident.incident_id,
                    dataset_seed=None,
                    fallback_report_delay_min=fallback_delay,
                )
                incident.lost_person_spec = spec
            incident.search_context = SearchOperationContext(
                lkp_node=incident.target_node,
                spec=spec,
                lost_person=incident.lost_person,
            )

        context: SearchOperationContext = incident.search_context
        elapsed_since_report = max(0.0, float(self.env.now) - float(incident.created_at))
        cached_lpb_sim = self.search_manager.get_or_create_lpb_simulator(self.routing_service)
        lost_person = context.ensure_initialized(
            env=self.env,
            elapsed_since_report_min=elapsed_since_report,
            routing_service=self.routing_service,
            lpb_simulator=cached_lpb_sim,
            weather=weather,
            poa_num_samples=self.search_manager.config.poa_num_samples,
            poa_seed_offset=self.search_manager.config.poa_seed_offset,
        )
        incident.lost_person = lost_person
        if self.recorder is not None:
            self.recorder.record_wisar_initialized(float(self.env.now), incident, context)

        group = self.patrol_group
        group_id = group.group_id if group is not None else self.agent_id

        if context.found_event is not None and context.found_event.triggered:
            return context.finder_group_id == group_id

        graph = getattr(self.routing_service, "graph", None)
        if graph is None or self.current_node not in graph:
            # Tryb abstrakcyjny (np. MockRoutingService bez siatki grafowej) -> natychmiastowe wykrycie w LKP
            context.mark_found(group_id, self.current_node)
            incident.register_victim_found(float(self.env.now))
            return True

        if group is not None and (
            group.step_coordinator is None
            or getattr(group.step_coordinator, "incident_id", None) != incident.incident_id
        ):
            group.step_coordinator = GroupStepCoordinator(
                self.env, group.group_id, incident_id=incident.incident_id
            )
        coordinator = group.step_coordinator if group is not None else None

        # Bariera zbiórki całej grupy w LKP przed publikacją kroku 0 (odporna na simpy.Interrupt)
        if group is not None and group.size > 1 and coordinator is not None:
            assembled = yield from coordinator.wait_for_lkp_assembly(self.agent_id, group.size)
            if not assembled or self.current_incident is not incident:
                return False
            if context.found_event is not None and context.found_event.triggered:
                return context.finder_group_id == group_id

        # Gałąź skrzydłowego (podąża dokładnie krok po kroku za nawigatorem/liderem)
        if not self._is_group_leader() and coordinator is not None:
            step_index = 0
            while True:
                step = yield from coordinator.wait_for_step(step_index)
                if step is None or step.to_node is None:
                    break
                u = self.current_node
                v = step.to_node
                t_edge = max(0.0, float(step.travel_time_min))
                load_kg = self._current_total_load_kg()
                t0 = self.env.now
                if self.recorder is not None:
                    self.recorder.record_rescuer_edge_start(
                        float(self.env.now),
                        self,
                        u,
                        v,
                        f0=0.0,
                        expected_f1=1.0,
                        expected_duration=t_edge,
                        is_quad=step.is_quad_mounted,
                    )
                try:
                    yield self.env.timeout(t_edge)
                    self.current_node = v
                    self._mid_edge = None
                    kj = self.energy_estimator.calculate_edge_traversal_kj(
                        u, v, t_edge, self.routing_service, total_load_kg=load_kg,
                        is_quad_mounted=step.is_quad_mounted, weather=weather, fraction=1.0
                    )
                    self.energy_tracker.consume_kj(kj, float(self.env.now))
                    if self.recorder is not None:
                        self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=1.0, interrupted=False)
                except simpy.Interrupt:
                    dt = max(0.0, self.env.now - t0)
                    frac = min(1.0, max(0.0, dt / t_edge)) if t_edge > 0 else 1.0
                    kj = self.energy_estimator.calculate_edge_traversal_kj(
                        u, v, t_edge, self.routing_service, total_load_kg=load_kg,
                        is_quad_mounted=step.is_quad_mounted, weather=weather, fraction=frac
                    )
                    self.energy_tracker.consume_kj(kj, float(self.env.now))
                    if frac >= 1.0 - 1e-9:
                        self.current_node = v
                        self._mid_edge = None
                    elif frac <= 1e-9:
                        self.current_node = u
                        self._mid_edge = None
                    else:
                        self.current_node = u
                        self._mid_edge = (u, v, frac)
                    if self.recorder is not None:
                        self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=frac, interrupted=True)
                    return False
                step_index += 1
            return bool(
                context.found_event is not None
                and context.found_event.triggered
                and context.finder_group_id == group_id
            )

        # Gałąź lidera / ratownika solo
        ordinal = context.allocate_patrol_ordinal(group_id)
        pipeline = self.tactic_selector.select_pipeline(context.spec.category, patrol_ordinal=ordinal)
        search_rng = np.random.default_rng(int(context.spec.lpb_seed) + 31 * (ordinal + 1))
        pod_mult_base = group.search_pod_multiplier if group is not None else 1.0
        rescuee_state = context.target_rescuee_state
        step_index = 0
        max_search_steps = max(1, int(self.search_manager.config.max_search_steps))

        self._log(
            f"[{self.env.now:.1f} min] {self.agent_id}: Rozpoczyna przeszukiwanie {incident.incident_id} "
            f"(kategoria={context.spec.category.value}, taktyka={pipeline.name}, patrol #{ordinal})."
        )

        # Wstępny rzut detekcji już w punkcie LKP
        if rescuee_state is not None:
            total_pod_mult = pod_mult_base * pipeline.pod_modifier
            radius_lkp, eff_pod_lkp = self.search_manager.compute_effective_detection_params(
                rescuee_state=rescuee_state,
                graph=graph,
                weather=weather,
                pod_multiplier=total_pod_mult,
                respect_responsiveness=True,
            )
            if self.search_manager.check_detection(
                rescuer_node=self.current_node,
                rescuee_state=rescuee_state,
                graph=graph,
                weather=weather,
                rng=search_rng,
                pod_multiplier=total_pod_mult,
                respect_responsiveness=True,
            ):
                context.mark_found(group_id, self.current_node)
                incident.register_victim_found(float(self.env.now))
                if self.recorder is not None:
                    self.recorder.record_wisar_step(
                        float(self.env.now),
                        incident.incident_id,
                        group_id,
                        self.current_node,
                        self.current_node,
                        pipeline.current_stage.name,
                        radius_lkp,
                        eff_pod_lkp,
                    )
                    self.recorder.record_wisar_found(float(self.env.now), incident, group_id, self.current_node)
                if coordinator is not None:
                    coordinator.publish_step(PatrolStep(step_index=step_index, from_node=self.current_node, to_node=None))
                self._log(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Odnaleziono zaginionego ({incident.incident_id}) "
                    f"w pobliżu LKP ({self.current_node})!"
                )
                return True
            context.record_searched_step(self.current_node, self.current_node, eff_pod_lkp)
            if self.recorder is not None:
                self.recorder.record_wisar_step(
                    float(self.env.now),
                    incident.incident_id,
                    group_id,
                    self.current_node,
                    self.current_node,
                    pipeline.current_stage.name,
                    radius_lkp,
                    eff_pod_lkp,
                )

        while step_index < max_search_steps and not (
            context.found_event is not None and context.found_event.triggered
        ):
            # 1. Wybór kolejnego węzła przez aktywną taktykę w potoku
            next_node = pipeline.choose_next_node(
                group_id=group_id,
                current_node=self.current_node,
                context=context,
                routing_service=self.routing_service,
                rng=search_rng,
            )
            if next_node is None:
                break

            # 2. Kontrola bezpiecznej rezerwy energetycznej na powrót do bazy (*shift handover*)
            can_continue = self._can_continue_search_step(
                next_node=next_node,
                group=group,
                step_index=step_index,
                weather=weather,
            )

            if not can_continue:
                if coordinator is not None:
                    coordinator.publish_step(
                        PatrolStep(
                            step_index=step_index,
                            from_node=self.current_node,
                            to_node=None,
                            abort_for_shift_handover=True,
                        )
                    )
                context.release_group_claim(group_id)
                if self.dispatcher is not None:
                    if group is not None:
                        self.dispatcher.request_search_shift_handover(incident, group)
                    else:
                        from src.core.patrol import PatrolGroup

                        solo_wrapper = PatrolGroup(
                            group_id=group_id,
                            members=[self],
                            incident_id=incident.incident_id,
                        )
                        self.dispatcher.request_search_shift_handover(incident, solo_wrapper)
                return False

            context.try_claim_target(group_id, next_node)

            # 3. Decyzja quad vs zejście piesze (Park & Hike podczas SEARCHING)
            qc = self.active_quad_controller
            can_ride_edge = (
                not self.disable_quads
                and self.is_using_quad
                and not pipeline.requires_foot
                and graph.has_edge(self.current_node, next_node)
                and bool(graph[self.current_node][next_node].get("quad_accessible", False))
            )
            if self.is_using_quad and not can_ride_edge and qc is not None:
                qc.park_quad(self.current_node)
                if self.recorder is not None:
                    self.recorder.record_quad_parked(float(self.env.now), self, self.current_node)

            # 4. Wyliczenie wspólnego czasu kroku i publikacja dla skrzydłowych
            u = self.current_node
            eff_speed = self._compute_edge_speed_factor(u, next_node, is_quad_mounted=can_ride_edge)
            t_edge = self.routing_service.get_edge_travel_time(
                u, next_node, speed_factor=eff_speed, weather=weather, is_quad=can_ride_edge
            )
            if coordinator is not None:
                coordinator.publish_step(
                    PatrolStep(
                        step_index=step_index,
                        from_node=u,
                        to_node=next_node,
                        travel_time_min=t_edge,
                        is_quad_mounted=can_ride_edge,
                    )
                )

            # 5. Wykonanie kroku z pełną ochroną `simpy.Interrupt` i bilansem energii
            load_kg = self._current_total_load_kg()
            t0 = self.env.now
            if self.recorder is not None:
                self.recorder.record_rescuer_edge_start(
                    float(self.env.now),
                    self,
                    u,
                    next_node,
                    f0=0.0,
                    expected_f1=1.0,
                    expected_duration=t_edge,
                    is_quad=can_ride_edge,
                )
            try:
                yield self.env.timeout(t_edge)
                self.current_node = next_node
                self._mid_edge = None
                kj = self.energy_estimator.calculate_edge_traversal_kj(
                    u, next_node, t_edge, self.routing_service, total_load_kg=load_kg,
                    is_quad_mounted=can_ride_edge, weather=weather, fraction=1.0
                )
                self.energy_tracker.consume_kj(kj, float(self.env.now))
                if self.recorder is not None:
                    self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=1.0, interrupted=False)
            except simpy.Interrupt as inter:
                dt = max(0.0, self.env.now - t0)
                frac = min(1.0, max(0.0, dt / t_edge)) if t_edge > 0 else 1.0
                kj = self.energy_estimator.calculate_edge_traversal_kj(
                    u, next_node, t_edge, self.routing_service, total_load_kg=load_kg,
                    is_quad_mounted=can_ride_edge, weather=weather, fraction=frac
                )
                self.energy_tracker.consume_kj(kj, float(self.env.now))
                if frac >= 1.0 - 1e-9:
                    self.current_node = next_node
                    self._mid_edge = None
                elif frac <= 1e-9:
                    self.current_node = u
                    self._mid_edge = None
                else:
                    self.current_node = u
                    self._mid_edge = (u, next_node, frac)
                if self.recorder is not None:
                    self.recorder.record_rescuer_edge_end(float(self.env.now), self, f1=frac, interrupted=True)
                context.release_group_claim(group_id)
                if coordinator is not None:
                    coordinator.cancel_pending(str(inter.cause))
                self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Przerwanie poszukiwań ({inter.cause}).")
                return False

            # 6. Czy inny patrol odnalazł zaginionego w trakcie naszego kroku?
            if context.found_event is not None and context.found_event.triggered:
                context.release_group_claim(group_id)
                if coordinator is not None:
                    coordinator.publish_step(
                        PatrolStep(step_index=step_index + 1, from_node=self.current_node, to_node=None)
                    )
                return context.finder_group_id == group_id

            # 7. Pojedynczy rzut detekcji dla całego zespołu w nowym węźle
            total_pod_mult = pod_mult_base * pipeline.pod_modifier
            if rescuee_state is not None:
                radius_step, eff_pod = self.search_manager.compute_effective_detection_params(
                    rescuee_state=rescuee_state,
                    graph=graph,
                    weather=weather,
                    pod_multiplier=total_pod_mult,
                    respect_responsiveness=True,
                )
                if self.search_manager.check_detection(
                    rescuer_node=self.current_node,
                    rescuee_state=rescuee_state,
                    graph=graph,
                    weather=weather,
                    rng=search_rng,
                    pod_multiplier=total_pod_mult,
                    respect_responsiveness=True,
                ):
                    context.release_group_claim(group_id)
                    context.mark_found(group_id, self.current_node)
                    incident.register_victim_found(float(self.env.now))
                    if self.recorder is not None:
                        self.recorder.record_wisar_step(
                            float(self.env.now),
                            incident.incident_id,
                            group_id,
                            u,
                            next_node,
                            pipeline.current_stage.name,
                            radius_step,
                            eff_pod,
                        )
                        self.recorder.record_wisar_found(float(self.env.now), incident, group_id, self.current_node)
                    if coordinator is not None:
                        coordinator.publish_step(
                            PatrolStep(step_index=step_index + 1, from_node=self.current_node, to_node=None)
                        )
                    self._log(
                        f"[{self.env.now:.1f} min] {self.agent_id}: Odnaleziono zaginionego ({incident.incident_id}) "
                        f"w węźle {self.current_node} (po {step_index + 1} krokach)!"
                    )
                    return True
                context.record_searched_step(u, next_node, eff_pod)
                if self.recorder is not None:
                    self.recorder.record_wisar_step(
                        float(self.env.now),
                        incident.incident_id,
                        group_id,
                        u,
                        next_node,
                        pipeline.current_stage.name,
                        radius_step,
                        eff_pod,
                    )

            context.release_group_claim(group_id)
            step_index += 1

        context.release_group_claim(group_id)
        if coordinator is not None:
            coordinator.publish_step(PatrolStep(step_index=step_index, from_node=self.current_node, to_node=None))
        found_now = bool(context.found_event is not None and context.found_event.triggered)
        if not found_now and self.current_incident is incident:
            if group is not None:
                for member in list(group.members):
                    incident.release_preempted_rescuer(member.agent_id)
            else:
                incident.release_preempted_rescuer(self.agent_id)
            if (
                self.dispatcher is not None
                and not incident.is_resolved
                and incident not in self.dispatcher.pending_incidents
            ):
                self.dispatcher.pending_incidents.append(incident)
                if hasattr(self.dispatcher, "_sort_pending_incidents"):
                    self.dispatcher._sort_pending_incidents()
                else:
                    self.dispatcher.pending_incidents.sort(key=lambda inc: int(inc.priority), reverse=True)
        return bool(found_now and context.finder_group_id == group_id)

    def _can_continue_search_step(
        self,
        next_node: Any,
        group: Optional["PatrolGroup"],
        step_index: int,
        weather: Optional[WeatherConditions],
    ) -> bool:
        """
        Ocenia, czy patrol (lub ratownik solo) ma bezpieczną rezerwę energetyczną na wykonanie kolejnego
        kroku poszukiwań w kierunku `next_node`, dopuszczając:
        - ścisły krok powrotny zbliżający do bazy (`ret_from_next < ret_from_curr` bez narzutu energii),
        - co najmniej 1 krok postępu świeżemu patrolowi w bardzo odległym LKP (`step_index == 0`, `E > 20%`).
        """
        now_min = float(self.env.now)
        if group is not None:
            if group.all_members_can_return_safely(
                now_min=now_min,
                energy_estimator=self.energy_estimator,
                routing_service=self.routing_service,
                weather=weather,
            ):
                return True
        else:
            qc = self.active_quad_controller
            foot_speed = max(
                0.1,
                self.foot_speed_factor * self.energy_tracker.speed_fatigue_modifier(now_min),
            )
            ret_kj = self.energy_estimator.estimate_return_to_base_kj(
                current_node=self.current_node,
                home_base_node=self.base_node,
                routing_service=self.routing_service,
                foot_speed_factor=foot_speed,
                total_load_kg=self._current_total_load_kg(),
                parked_quad_node=(qc.parked_at_node if qc is not None else None),
                is_currently_mounted=self.is_using_quad,
                quad_speed_factor=float(self.quad_speed_factor),
                weather=weather,
            )
            if self.energy_tracker.can_afford_kj(now_min, ret_kj):
                return True

        qc_chk = self.active_quad_controller
        foot_spd_chk = max(
            0.1,
            self.foot_speed_factor * self.energy_tracker.speed_fatigue_modifier(now_min),
        )
        load_kg = self._current_total_load_kg()
        ret_from_curr = self.energy_estimator.estimate_return_to_base_kj(
            current_node=self.current_node,
            home_base_node=self.base_node,
            routing_service=self.routing_service,
            foot_speed_factor=foot_spd_chk,
            total_load_kg=load_kg,
            parked_quad_node=(qc_chk.parked_at_node if qc_chk is not None else None),
            is_currently_mounted=self.is_using_quad,
            quad_speed_factor=float(self.quad_speed_factor),
            weather=weather,
        )
        ret_from_next = self.energy_estimator.estimate_return_to_base_kj(
            current_node=next_node,
            home_base_node=self.base_node,
            routing_service=self.routing_service,
            foot_speed_factor=foot_spd_chk,
            total_load_kg=load_kg,
            parked_quad_node=(qc_chk.parked_at_node if qc_chk is not None else None),
            is_currently_mounted=self.is_using_quad,
            quad_speed_factor=float(self.quad_speed_factor),
            weather=weather,
        )
        step_t_est = self.routing_service.get_edge_travel_time(
            self.current_node, next_node, speed_factor=foot_spd_chk, weather=weather, is_quad=False
        )
        step_kj_est = self.energy_estimator.calculate_edge_traversal_kj(
            self.current_node,
            next_node,
            step_t_est,
            self.routing_service,
            total_load_kg=load_kg,
            is_quad_mounted=False,
            weather=weather,
        )
        # Warunek ścisłego zbliżenia do bazy (`ret_from_next < ret_from_curr`) wyklucza krążenie bokiem na DEM
        step_is_homeward = (
            ret_from_next < ret_from_curr
            and (step_kj_est + ret_from_next) <= (ret_from_curr * 1.05 + 1.0)
        )
        members_to_check = group.members if group is not None else [self]
        fresh_first_step = step_index == 0 and all(
            m.energy_tracker is None or m.energy_tracker.energy_ratio(now_min) > 0.20
            for m in members_to_check
        )
        return step_is_homeward or fresh_first_step

    def _execute_evacuation_phase(self, incident: Incident) -> Generator[Timeout, Any, bool]:
        """
        Realizuje nieprzerywalną fazę `RescuerState.EVACUATING` (`STRETCHER` lub `ASSISTED_WALK`)
        do najbliższej działającej (`is_active == True`) bazy z dojazdem karetki PRM (`has_ambulance_access == True`).
        Nie oddaje sprzętu w obcej bazie przekazania (zwrot dopiero w macierzystym `base_node`).
        """
        if incident.evacuation_plan is not None:
            plan = incident.evacuation_plan
        else:
            operating_bases = (
                self.dispatcher.get_operating_bases()
                if self.dispatcher is not None
                else ([self.base] if (self.base is not None and self.base.is_active) else [])
            )
            group_size = (
                self.patrol_group.size
                if (self.patrol_group is not None and self.patrol_group.size > 0)
                else 1
            )
            is_emergency_understaffed = bool(getattr(incident, "_emergency_understaffed_evac", False))
            if is_emergency_understaffed and incident._rescuer_arrival_map:
                team_size = max(1, len(incident._rescuer_arrival_map))
            else:
                team_size = max(
                    1,
                    group_size,
                    len(incident._rescuer_arrival_map),
                    len(incident.assigned_rescuers),
                )
            base_speed = (
                self.patrol_group.effective_group_speed_factor(float(self.env.now), True)
                if (self.patrol_group is not None and self.patrol_group.sync_speed)
                else max(
                    0.1,
                    self.foot_speed_factor * self.energy_tracker.speed_fatigue_modifier(float(self.env.now)),
                )
            )

            plan = self.evacuation_policy.build_evacuation_plan(
                incident=incident,
                current_node=self.current_node,
                home_base_node=self.base_node,
                team_size=team_size,
                base_team_speed_factor=base_speed,
                operating_bases=operating_bases,
                routing_service=self.routing_service,
                weather=self._get_weather(),
            )
            if is_emergency_understaffed and plan.mode == EvacuationMode.STRETCHER and team_size < 4:
                plan = replace(plan, speed_multiplier=min(plan.speed_multiplier, 0.30))
            incident.evacuation_plan = plan
        if not plan.requires_evacuation or plan.destination_node is None:
            return False

        self.state = RescuerState.EVACUATING
        self._active_evacuation_plan = plan
        if self.recorder is not None:
            self.recorder.record_incident_status(float(self.env.now), incident, "EVACUATING")
            self.recorder.record_rescuer_stationary(float(self.env.now), self)
        self._log(
            f"[{self.env.now:.1f} min] {self.agent_id}: Rozpoczyna ewakuację ({plan.mode.value}) "
            f"dla {incident.incident_id} -> węzeł {plan.destination_node} "
            f"({plan.destination_base_id or 'baza macierzysta'})."
        )

        can_quad_evac = (
            not self.disable_quads
            and self.is_using_quad
            and self.routing_service.is_quad_accessible(self.current_node, plan.destination_node)
        )
        if self.is_using_quad and not can_quad_evac:
            controller = self.active_quad_controller
            if controller is not None and controller.is_mounted:
                controller.park_quad(self.current_node)
                if self.recorder is not None:
                    self.recorder.record_quad_parked(float(self.env.now), self, self.current_node)

        try:
            yield from self._travel_to(plan.destination_node, allow_quad=can_quad_evac)
        finally:
            self._active_evacuation_plan = None

        evac_done = incident.register_evacuation_arrival(self.agent_id, float(self.env.now))
        if evac_done and self.recorder is not None:
            self.recorder.record_incident_status(float(self.env.now), incident, "EVACUATED")
        self._log(
            f"[{self.env.now:.1f} min] {self.agent_id}: Zakończył ewakuację {incident.incident_id} "
            f"w węźle {self.current_node}."
        )
        return True

    def _execute_return_phase(self) -> Generator[Timeout, Any, bool]:
        """
        Realizuje fazę powrotu `RescuerState.RETURNING` do macierzystej stacji `base_node`
        (wraz z wcześniejszym dojściem pieszo i odbiorem ewentualnego zaparkowanego quada z `parked_at_node`).
        """
        controller = self.active_quad_controller
        has_parked_quad = bool(controller is not None and controller.parked_at_node is not None)
        if self.current_node == self.base_node and self._mid_edge is None and not has_parked_quad:
            return True

        self.state = RescuerState.RETURNING
        if self.recorder is not None:
            self.recorder.record_rescuer_stationary(float(self.env.now), self)

        if controller is not None and controller.parked_at_node is not None:
            parked_node = controller.parked_at_node
            if self.current_node != parked_node or self._mid_edge is not None:
                self._log(
                    f"[{self.env.now:.1f} min] {self.agent_id}: Wraca pieszo po zaparkowanego quada "
                    f"w węźle {parked_node}..."
                )
                reached_parked = yield from self._travel_to(parked_node, allow_quad=False)
                if not reached_parked:
                    return False
            controller.remount_quad(self.current_node)
            if self.recorder is not None:
                self.recorder.record_quad_remounted(float(self.env.now), self)

        if self.current_node != self.base_node or self._mid_edge is not None:
            self._log(f"[{self.env.now:.1f} min] {self.agent_id}: Wraca do bazy {self.base_node}...")
            return (yield from self._travel_to(self.base_node, allow_quad=True))

        return True
