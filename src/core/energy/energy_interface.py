"""
Trzy ściśle rozdzielone interfejsy energetyki ratownika GOPR (SRP / ISP / DIP):
1. `AbstractRescuerMetabolicModel` — bezstanowa fizyka mocy metabolicznej [W]/[kJ] dla pojedynczej krawędzi lub pracy.
2. `AbstractRescuerEnergyTracker` — stanowy licznik glikogenu pojedynczego ratownika (bez wiedzy o grafach i A*).
3. `AbstractMissionEnergyEstimator` — serwis domenowy szacujący koszt energetyczny ścieżek i pełnych misji.

Źródła literaturowe (zob. literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md):
- Callender et al. (2012), Emerg. Med. J., 29(9), 753-757 (W = 80.0 kg).
- Jentjens & Jeukendrup (2003), Sports Medicine, 33(2), 117-144 (glikogen 8370.0 kJ, resynteza 24.5 kJ/min).
- Pandolf et al. (1977), J. Appl. Physiol. & Santee et al. (2001), USARIEM TN01-2 (marsz pod górę i w dół).
- Burr et al. (2010), Med. Sci. Sports Exerc., 42(7), 1345-1354 (jazda ATV = 3.46 MET).
- Baubin et al. (1996), Resuscitation, 33(1), 13-19 & Ainsworth et al. (2011) (RKO 5.5/7.0 MET, urazy 3.5 MET).
- Wu & Wang (2002), Ergonomics, 45(4), 280-289 (redukcja prędkości do 0.85x poniżej 30% energii).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import enum
from typing import Optional, Sequence, Union

from src.routing.routing_interface import AbstractRoutingService
from src.routing.terrain_geometry import EdgeGeometry
from src.routing.weather_conditions import WeatherConditions

NodeId = Union[int, str]


class RescuerActivityMode(str, enum.Enum):
    """Tryb pracy fizycznej ratownika determinujący równanie poboru mocy metabolicznej."""

    IDLE_BASE_RECOVERY = "IDLE_BASE_RECOVERY"
    FOOT_MARCH = "FOOT_MARCH"
    QUAD_RIDING = "QUAD_RIDING"
    ON_SCENE_TRAUMA_CARE = "ON_SCENE_TRAUMA_CARE"
    ON_SCENE_CPR_TEAM = "ON_SCENE_CPR_TEAM"
    ON_SCENE_CPR_SOLO = "ON_SCENE_CPR_SOLO"
    STRETCHER_EVACUATION = "STRETCHER_EVACUATION"


@dataclass(frozen=True)
class RescuerPhysiologyConfig:
    """
    Wyłącznie parametry fizjologiczne organizmu ratownika (bez mas sprzętu trzymanych w `EquipmentLoadSpec`).

    Źródła: Callender et al. (2012), Jentjens & Jeukendrup (2003), Burr et al. (2010),
    Baubin et al. (1996), Ainsworth et al. (2011), Wu & Wang (2002).
    """

    body_mass_kg: float = 80.0
    max_glycogen_kj: float = 8370.0
    base_recovery_kj_per_min: float = 24.5
    atv_riding_met: float = 3.46
    trauma_care_met: float = 3.5
    cpr_team_met: float = 5.5
    cpr_solo_met: float = 7.0
    met_to_w_per_kg: float = 1.162
    fatigue_threshold_ratio: float = 0.30
    min_fatigue_speed_modifier: float = 0.85
    min_mission_reserve_ratio: float = 0.15
    nominal_flat_speed_m_s: float = 1.333


class AbstractRescuerMetabolicModel(ABC):
    """Bezstanowy kalkulator fizjologiczny wyliczający moc [W] i wydatek energii [kJ] (SRP)."""

    @property
    @abstractmethod
    def physiology(self) -> RescuerPhysiologyConfig:
        """Zwraca parametry fizjologiczne ratownika."""
        raise NotImplementedError

    @abstractmethod
    def calculate_walking_energy_kj(
        self,
        geometry: EdgeGeometry,
        duration_min: float,
        total_load_kg: float,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Oblicza wydatek energii marszu pieszego [kJ] wg Pandolfa (1977) + poprawki zejścia Santee (2001)."""
        raise NotImplementedError

    @abstractmethod
    def calculate_atv_riding_energy_kj(
        self,
        duration_min: float,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Oblicza wydatek energii kierowania quadem ATV [kJ] wg Burr et al. (2010)."""
        raise NotImplementedError

    @abstractmethod
    def calculate_stationary_work_energy_kj(
        self,
        duration_min: float,
        activity_mode: RescuerActivityMode,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Oblicza wydatek energii pracy medycznej na miejscu [kJ] (RKO Baubin 1996 / urazy Ainsworth 2011)."""
        raise NotImplementedError


class AbstractRescuerEnergyTracker(ABC):
    """
    Stanowy licznik zapasu glikogenu pojedynczego agenta `Rescuer` (SRP / ISP).
    Nie posiada zależności od `nx.DiGraph` ani `AbstractRoutingService`.
    """

    @property
    @abstractmethod
    def physiology(self) -> RescuerPhysiologyConfig:
        """Zwraca parametry fizjologiczne przypisane do ratownika."""
        raise NotImplementedError

    @abstractmethod
    def current_energy_kj(self, now_min: float) -> float:
        """Zwraca aktualny zapas glikogenu [kJ] w chwili `now_min` (z leniwą regeneracją w `IDLE`)."""
        raise NotImplementedError

    @abstractmethod
    def energy_ratio(self, now_min: float) -> float:
        """Zwraca ułamek pozostałej energii `E(now) / E_max` w przedziale `[0.0, 1.0]`."""
        raise NotImplementedError

    @abstractmethod
    def speed_fatigue_modifier(self, now_min: float) -> float:
        """Zwraca mnożnik prędkości marszu `K_fatigue` w `[0.85, 1.0]` wg poziomu wyczerpania."""
        raise NotImplementedError

    @abstractmethod
    def mark_idle_in_base(self, now_min: float) -> None:
        """Rozpoczyna naliczanie leniwej resyntezy glikogenu w stacji macierzystej od chwili `now_min`."""
        raise NotImplementedError

    @abstractmethod
    def mark_active_departure(self, now_min: float) -> None:
        """Zatwierdza zregenerowaną energię przy wyjściu z bazy i wyłącza tryb odpoczynku."""
        raise NotImplementedError

    @abstractmethod
    def consume_kj(self, energy_kj: float, now_min: float) -> float:
        """Odejmuje `energy_kj` od bieżącego zapasu glikogenu (z ograniczeniem dolnym do 0.0) i zwraca pobraną wartość."""
        raise NotImplementedError

    @abstractmethod
    def can_afford_kj(
        self,
        now_min: float,
        required_kj: float,
        min_reserve_ratio: Optional[float] = None,
    ) -> bool:
        """
        Sprawdza, czy po zużyciu `required_kj` (zarówno nowej misji, jak i powrotu ze szlaku podczas `SEARCHING`)
        pozostanie bezpieczna rezerwa energii `>= (min_reserve_ratio or physiology.min_mission_reserve_ratio) * E_max`.
        """
        raise NotImplementedError


class AbstractMissionEnergyEstimator(ABC):
    """
    Serwis domenowy szacujący i wyliczający koszt energetyczny odcinków, tras oraz całych misji (SRP / DIP).
    Łączy bezstanowy `AbstractRescuerMetabolicModel` z serwisem trasowania `AbstractRoutingService`.
    """

    @abstractmethod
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
        """Wylicza dokładny koszt energetyczny [kJ] pokonania krawędzi `u -> v` (lub jej ułamka `fraction`)."""
        raise NotImplementedError

    @abstractmethod
    def estimate_path_kj(
        self,
        path: Sequence[NodeId],
        routing_service: AbstractRoutingService,
        speed_factor: float,
        total_load_kg: float,
        is_quad_mounted: bool = False,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Szacuje łączny wydatek energii [kJ] na zadanej ścieżce węzłów."""
        raise NotImplementedError

    @abstractmethod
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
        """Szacuje koszt energetyczny [kJ] powrotu z bieżącej pozycji (przez ew. `parked_quad_node`) do `home_base_node`."""
        raise NotImplementedError

    @abstractmethod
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
        """Szacuje całkowity koszt energetyczny [kJ] nowej misji (dojście + praca ON_SCENE + ewakuacja + powrót)."""
        raise NotImplementedError
