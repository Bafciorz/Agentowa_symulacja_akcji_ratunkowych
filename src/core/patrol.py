"""
Model grup/patroli ratowniczych GOPR (PatrolPolicy oraz PatrolGroup).

Odzwierciedla rzeczywiste procedury operacyjne Grupy Podhalańskiej GOPR:
1. Zasada „dwójki ratowniczej” (min_patrol_size = 2): ratownicy co do zasady nie wychodzą
   w teren górski w pojedynkę (asekuracja i bezpieczeństwo własne ratownika).
2. „Szybka Trójka Poszukiwawcza” (STP, search_team_size = 3): taktyka opracowana przez
   Grupę Podhalańską GOPR — 3-osobowy zespół sektorowy (nawigator GPS + 2 ratowników bocznych)
   poruszający się razem z szerszym pasem detekcji (wyższe POD).
3. Zespół transportowy / noszowy (stretcher_team_size = 4): minimum operacyjne do znoszenia
   poszkodowanego w noszach koszowych (80-120 kg) w terenie górskim.
4. Spójność patrolu: preferowanie kompletowania grupy z jednej bazy, wspólne wyjście po
   mobilizacji ochotnika, wspólne tempo marszu najwolniejszego członka zespołu (z uwzględnieniem
   zmęczenia K_fatigue wg Wu & Wang 2002) oraz zakaz rozrywania dwójki przy wywłaszczaniu Triage.
"""

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, List, Optional, Union

from src.core.incident import Incident, Priority
from src.routing.rescuer.quad_route_planner import QuadRoutePlanner

if TYPE_CHECKING:
    from src.core.energy.energy_interface import AbstractMissionEnergyEstimator
    from src.core.mobility.quad_interface import AbstractQuadMobilityController
    from src.core.rescuer import Rescuer
    from src.routing.routing_interface import AbstractRoutingService
    from src.routing.weather_conditions import WeatherConditions
    from src.sar.coordination.group_step_coordinator import AbstractGroupStepCoordinator


@dataclass(frozen=True)
class PatrolPolicy:
    """
    Konfigurowalna polityka formowania i poruszania się zespołów ratowniczych GOPR.
    Domyślny profil `solo_legacy()` zachowuje pełną kompatybilność wsteczną z testami
    jednoosobowymi; profil `gopr_standard()` włącza realne zasady BHP i strukturę STP.
    """

    min_patrol_size: int = 1
    search_team_size: Optional[int] = None
    stretcher_team_size: Optional[int] = None
    allow_solo_departure: bool = True
    prefer_same_base: bool = False
    sync_group_departure: bool = False
    sync_group_speed: bool = False
    disable_quads: bool = False

    def __post_init__(self) -> None:
        if self.min_patrol_size < 1:
            raise ValueError("min_patrol_size musi wynosić co najmniej 1.")
        if self.search_team_size is not None and self.search_team_size < self.min_patrol_size:
            raise ValueError("search_team_size nie może być mniejsze niż min_patrol_size.")
        if self.stretcher_team_size is not None and self.stretcher_team_size < self.min_patrol_size:
            raise ValueError("stretcher_team_size nie może być mniejsze niż min_patrol_size.")

    @property
    def is_group_mode(self) -> bool:
        """Czy aktywna jest logika grupowa (minimum >= 2, zakaz wyjść solo lub synchronizacja patrolu)."""
        return (
            self.min_patrol_size > 1
            or not self.allow_solo_departure
            or self.prefer_same_base
            or self.sync_group_departure
            or self.sync_group_speed
        )

    def effective_required_rescuers(self, incident: Incident) -> int:
        """
        Wylicza docelową liczbę ratowników dla danego incydentu zgodnie z polityką GOPR:
        - nigdy mniej niż `min_patrol_size`,
        - dla poszukiwań (`SEARCH`) co najmniej `search_team_size` (np. 3 dla STP),
        - dla ciężkich urazów noszowych (`HIGH` / `MAJOR_TRAUMA`) co najmniej `stretcher_team_size`.
        """
        required = int(incident.required_rescuers)
        inc_type = str(incident.incident_type).upper()

        if self.search_team_size is not None and inc_type == "SEARCH":
            required = max(required, self.search_team_size)

        if self.stretcher_team_size is not None and (
            incident.priority == Priority.HIGH or inc_type == "MAJOR_TRAUMA"
        ):
            required = max(required, self.stretcher_team_size)

        return max(required, self.min_patrol_size)

    @classmethod
    def solo_legacy(cls) -> "PatrolPolicy":
        """Tryb domyślny (1-osobowy) zapewniający 100% kompatybilności z wcześniejszymi testami."""
        return cls(
            min_patrol_size=1,
            search_team_size=None,
            stretcher_team_size=None,
            allow_solo_departure=True,
            prefer_same_base=False,
            sync_group_departure=False,
            sync_group_speed=False,
            disable_quads=False,
        )

    @classmethod
    def gopr_standard(
        cls,
        min_patrol_size: int = 2,
        search_team_size: int = 3,
        stretcher_team_size: int = 4,
        disable_quads: bool = True,
    ) -> "PatrolPolicy":
        """
        Realistyczny profil operacyjny Grupy Podhalańskiej GOPR:
        - minimum dwójka ratownicza (zakaz wyjść solo),
        - Szybka Trójka Poszukiwawcza (STP, 3 osoby) na akcje SEARCH,
        - 4-osobowy zespół transportowy do noszy koszowych (HIGH),
        - wspólny wymarsz ze stacji i wspólne tempo marszu grupy (domyślnie bez quadów; ustaw `disable_quads=False` dla ATV).
        """
        return cls(
            min_patrol_size=min_patrol_size,
            search_team_size=search_team_size,
            stretcher_team_size=stretcher_team_size,
            allow_solo_departure=False,
            prefer_same_base=True,
            sync_group_departure=True,
            sync_group_speed=True,
            disable_quads=disable_quads,
        )

    @classmethod
    def gopr_pairs(
        cls,
        min_patrol_size: int = 2,
        disable_quads: bool = True,
    ) -> "PatrolPolicy":
        """
        Kompaktowy profil dwójek ratowniczych (każda akcja min. 2 osoby, w tym SEARCH i HIGH),
        idealny do testów porównawczych BHP: solo (1) vs dwójki (2) przy małym budżecie kadrowym.
        """
        return cls(
            min_patrol_size=min_patrol_size,
            search_team_size=min_patrol_size,
            stretcher_team_size=min_patrol_size,
            allow_solo_departure=(min_patrol_size <= 1),
            prefer_same_base=True,
            sync_group_departure=(min_patrol_size > 1),
            sync_group_speed=(min_patrol_size > 1),
            disable_quads=disable_quads,
        )


@dataclass
class PatrolGroup:
    """
    Zwarty patrol / zespół ratowniczy (np. dwójka ratownicza lub Szybka Trójka STP)
    poruszający się wspólnie w terenie górskim.
    """

    group_id: str
    members: List["Rescuer"] = field(default_factory=list)
    incident_id: Optional[str] = None
    origin_base_node: Optional[Union[int, str]] = None
    sync_speed: bool = True
    quad_controller: Optional["AbstractQuadMobilityController"] = None
    step_coordinator: Optional["AbstractGroupStepCoordinator"] = None

    @property
    def leader(self) -> Optional["Rescuer"]:
        """Dowódca / nawigator GPS patrolu (pierwszy członek grupy)."""
        return self.members[0] if self.members else None

    @property
    def flankers(self) -> List["Rescuer"]:
        """Skrzydłowi patrolu podążający w szyku za nawigatorem."""
        return list(self.members[1:]) if len(self.members) > 1 else []

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def member_ids(self) -> List[str]:
        return [r.agent_id for r in self.members]

    @property
    def group_speed_factor(self) -> float:
        """
        Tempo marszu zwartej grupy dostosowane do najwolniejszego członka patrolu
        z uwzględnieniem bieżącego zmęczenia `K_fatigue` (Wu & Wang, 2002).
        """
        return self.effective_group_speed_factor(now_min=None, include_fatigue=True)

    @property
    def search_pod_multiplier(self) -> float:
        """
        Mnożnik skuteczności przeszukiwania (POD) wynikający z szerokości szyku:
        - 1 osoba: 1.00x
        - 2 osoby (dwójka ratownicza): 1.15x
        - 3+ osoby (Szybka Trójka Poszukiwawcza STP w linii co 10-15 m): 1.30x
        """
        if self.size >= 3:
            return 1.30
        if self.size == 2:
            return 1.15
        return 1.0

    def attach_to_members(self) -> None:
        """Przypisuje ten patrol wszystkim jego członkom."""
        for rescuer in self.members:
            rescuer.patrol_group = self

    def remove_member(self, rescuer: "Rescuer") -> None:
        """Odłącza pojedynczego ratownika od patrolu."""
        if rescuer in self.members:
            self.members.remove(rescuer)
        if getattr(rescuer, "patrol_group", None) is self:
            rescuer.patrol_group = None

    def dissolve(self) -> None:
        """Rozwiązuje patrol (np. po wspólnym powrocie do bazy)."""
        for rescuer in list(self.members):
            if getattr(rescuer, "patrol_group", None) is self:
                rescuer.patrol_group = None
        self.members.clear()

    def effective_group_speed_factor(
        self,
        now_min: Optional[float] = None,
        include_fatigue: bool = True,
    ) -> float:
        """
        Oblicza wspólny pieszy mnożnik prędkości całej grupy w chwili `now_min`, biorąc minimum
        po wszystkich członkach z uwzględnieniem ich aktualnego zmęczenia `K_fatigue` (Wu & Wang, 2002).
        """
        if not self.members:
            return 1.0

        speeds: List[float] = []
        for member in self.members:
            base = float(getattr(member, "foot_speed_factor", member.speed_factor))
            if include_fatigue and getattr(member, "energy_tracker", None) is not None:
                t_now = float(member.env.now) if now_min is None else float(now_min)
                base *= member.energy_tracker.speed_fatigue_modifier(t_now)
            speeds.append(max(0.05, base))
        return min(speeds)

    def estimate_eta(
        self,
        destination: Any,
        sync_departure: bool = True,
    ) -> float:
        """
        Autorytatywne wyznaczanie ETA [min] dla całej zwartej grupy z uwzględnieniem:
        - wspólnej mobilizacji w bazie (5.0 min, jeśli w grupie jest wolny ochotnik i `sync_departure=True`),
        - wspólnego tempa marszu z `effective_group_speed_factor`,
        - współdzielonego stanu quada (`quad_controller` lub wolnych quadów w garażu bazy dla całej grupy)
          wraz z wariantem Park & Hike (`QuadRoutePlanner`).
        """
        from src.core.rescuer import DEFAULT_VOLUNTEER_MOBILIZATION_MIN, RescuerState

        if not self.members:
            return float("inf")

        mob_delay = 0.0
        if sync_departure:
            delays = []
            for r in self.members:
                if r.state == RescuerState.MOBILIZING:
                    delays.append(float(r._remaining_mobilization))
                elif (
                    r.is_volunteer
                    and r.state == RescuerState.IDLE
                    and r.current_node == r.base_node
                    and r._mid_edge is None
                ):
                    delays.append(DEFAULT_VOLUNTEER_MOBILIZATION_MIN)
                else:
                    delays.append(0.0)
            mob_delay = max(delays, default=0.0)

        first = self.members[0]
        routing = first.routing_service
        now_min = float(first.env.now)
        weather = (
            getattr(first.dispatcher, "weather", None)
            if first.dispatcher is not None
            else getattr(routing, "weather", None)
        )
        group_foot_speed = self.effective_group_speed_factor(now_min=now_min, include_fatigue=True)
        group_quad_speed = min(
            max(float(r.foot_speed_factor), float(r.quad_speed_factor)) for r in self.members
        )
        quads_disabled = any(r.disable_quads for r in self.members)
        all_co_located = (
            len({r.current_node for r in self.members}) == 1
            and all(r._mid_edge is None for r in self.members)
        )

        qc = self.quad_controller
        if all_co_located and not quads_disabled and first.current_node != destination:
            can_use_quad = False
            if qc is not None and qc.is_mounted:
                can_use_quad = True
            elif (
                len({id(r.base) for r in self.members}) == 1
                and first.base is not None
                and all(
                    r.state in (RescuerState.IDLE, RescuerState.RETURNING)
                    and r.current_incident is None
                    and r.current_node == r.base_node
                    and r._mid_edge is None
                    for r in self.members
                )
            ):
                req_quads = (
                    qc.required_quads_for_group(self.size)
                    if qc is not None
                    else math.ceil(max(1, self.size) / 2)
                )
                can_use_quad = first.base.available_quads >= req_quads

            if can_use_quad:
                planner = getattr(first, "quad_route_planner", None) or QuadRoutePlanner()
                plan = planner.plan_route(
                    origin=first.current_node,
                    destination=destination,
                    routing_service=routing,
                    quad_speed_factor=group_quad_speed,
                    foot_speed_factor=group_foot_speed,
                    weather=weather,
                )
                if plan.use_quad:
                    return mob_delay + float(plan.estimated_total_time_min)

        speed_override = group_foot_speed if self.sync_speed else None
        return max(
            r.estimate_eta(
                destination,
                speed_override=speed_override,
                extra_mob_delay=mob_delay,
            )
            for r in self.members
        )

    def all_members_can_return_safely(
        self,
        now_min: float,
        energy_estimator: "AbstractMissionEnergyEstimator",
        routing_service: "AbstractRoutingService",
        weather: Optional["WeatherConditions"] = None,
    ) -> bool:
        """
        Sprawdza indywidualnie dla każdego członka grupy (uwzględniając jego własną masę niesionego sprzętu
        oraz ewentualny odbiór zaparkowanego quada w `quad_controller.parked_at_node`), czy po powrocie do
        `base_node` zachowa bezpieczną rezerwę energetyczną `min_mission_reserve_ratio` (Wu & Wang, 2002).
        """
        if not self.members:
            return True

        qc = self.quad_controller
        parked_node = qc.parked_at_node if qc is not None else None
        is_mounted = qc.is_mounted if qc is not None else False
        team_size = max(1, self.size)

        for member in self.members:
            tracker = getattr(member, "energy_tracker", None)
            if tracker is None:
                continue

            eq_policy = getattr(member, "equipment_policy", None)
            if eq_policy is not None:
                base_pack = eq_policy.load_spec.base_pack_kg
                extra_load = eq_policy.compute_extra_load_per_rescuer_kg(
                    has_aed=member.has_aed,
                    has_empty_stretcher=member.has_stretcher,
                    is_evacuating_stretcher=False,
                    team_size=team_size,
                )
            else:
                base_pack = 13.6
                extra_load = 0.0

            foot_speed = max(
                0.1,
                float(getattr(member, "foot_speed_factor", member.speed_factor))
                * tracker.speed_fatigue_modifier(now_min),
            )
            ret_kj = energy_estimator.estimate_return_to_base_kj(
                current_node=member.current_node,
                home_base_node=member.base_node,
                routing_service=routing_service,
                foot_speed_factor=foot_speed,
                total_load_kg=base_pack + extra_load,
                parked_quad_node=parked_node,
                is_currently_mounted=is_mounted,
                quad_speed_factor=float(member.quad_speed_factor),
                weather=weather,
            )
            if not tracker.can_afford_kj(now_min, ret_kj):
                return False

        return True
