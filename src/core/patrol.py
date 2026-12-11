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
   mobilizacji ochotnika, wspólne tempo marszu najwolniejszego członka zespołu oraz zakaz
   rozrywania dwójki przy wywłaszczaniu Triage.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, List, Optional, Union

from src.core.incident import Incident, Priority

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
        disable_quads: bool = False,
    ) -> "PatrolPolicy":
        """
        Realistyczny profil operacyjny Grupy Podhalańskiej GOPR:
        - minimum dwójka ratownicza (zakaz wyjść solo),
        - Szybka Trójka Poszukiwawcza (STP, 3 osoby) na akcje SEARCH,
        - 4-osobowy zespół transportowy do noszy koszowych (HIGH),
        - wspólny wymarsz ze stacji i wspólne tempo marszu grupy (domyślnie bez quadów).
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
        disable_quads: bool = False,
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
        (w Fazie 1 deleguje do `effective_group_speed_factor` ze zmęczeniem `K_fatigue`).
        """
        if not self.members:
            return 1.0
        return min(float(r.foot_speed_factor) for r in self.members)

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
        Oblicza wspólny mnożnik prędkości całej grupy w chwili `now_min`, biorąc minimum
        po wszystkich członkach z uwzględnieniem ich aktualnego zmęczenia `K_fatigue` i obciążenia.
        """
        raise NotImplementedError("Szablon metody effective_group_speed_factor do implementacji w Fazie 1.")

    def estimate_eta(
        self,
        destination: Any,
        sync_departure: bool = True,
    ) -> float:
        """
        Autorytatywne wyznaczanie ETA [min] dla całej zwartej grupy (wspólna zbiórka w bazie,
        wspólne tempo marszu oraz współdzielony stan quada `quad_controller`).
        """
        raise NotImplementedError("Szablon metody PatrolGroup.estimate_eta do implementacji w Fazie 2/3.")

    def all_members_can_return_safely(
        self,
        now_min: float,
        energy_estimator: "AbstractMissionEnergyEstimator",
        routing_service: "AbstractRoutingService",
        weather: Optional["WeatherConditions"] = None,
    ) -> bool:
        """
        Sprawdza indywidualnie dla każdego członka grupy (uwzględniając jego własną masę niesionego sprzętu),
        czy posiada bezpieczną rezerwę energii na powrót do bazy macierzystej.
        """
        raise NotImplementedError("Szablon metody all_members_can_return_safely do implementacji w Fazie 5.")

