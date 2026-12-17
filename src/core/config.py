"""
Centralny loader konfiguracji symulacji GOPR (SimulationConfig).

Zapewnia architekturę Plug-and-Play (zgodnie z DECYZJE_ARCHITEKTONICZNE.md i PLAN_DOMKNIECIA_2_TYGODNIE.md):
- Wczytuje wszystkie parametry scenariusza z jednego pliku JSON (domyślnie config/simulation_config.json).
- Buduje z niego gotowe komponenty silnika DES/ABM:
  * StochasticIncidentGenerator (NHPP / Constant, Triage, model przestrzenny),
  * WeatherConditions (nazwane profile: default, summer, winter, winter_blizzard, ...),
  * PatrolPolicy (nazwane profile: solo_legacy, gopr_pairs, gopr_standard, ...),
  * budżet kadrowy i bazę odniesienia Status Quo (RescueBaseCatalog + walidacja budżetu),
  * ścieżki do grafu terenu (.pkl / .graphml) oraz parametry ewaluacji i funkcji celu J.
"""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np

from src.core.base import RescueBase, RescueBaseCatalog
from src.core.dispatch import DispatchEligibilityConfig, DispatchEligibilityEvaluator
from src.core.incident import Priority
from src.core.patrol import PatrolPolicy
from src.core.stochastic_generator import (
    ConstantArrivalProcess,
    GOPRHistoricalRiskModel,
    GOPRTriageSampler,
    NodeNetworkSpatialSampler,
    PoissonArrivalProcess,
    StochasticIncidentGenerator,
    TerrainSpatialSampler,
)
from src.core.stochastic_interface import (
    AbstractArrivalProcess,
    AbstractSpatialSampler,
    IncidentTypeSpec,
)
from src.routing.weather_conditions import WeatherConditions
from src.sar.search_manager import SearchConfig, SearchManager


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SIMULATION_CONFIG_PATH = PROJECT_ROOT / "config" / "simulation_config.json"


def _resolve_project_path(raw_path: Union[str, Path]) -> Path:
    """Rozwiązuje ścieżkę względną względem katalogu głównego repozytorium."""
    p = Path(raw_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _parse_priority(value: Union[str, int, Priority]) -> Priority:
    if isinstance(value, Priority):
        return value
    if isinstance(value, int):
        return Priority(value)
    if isinstance(value, str):
        key = value.strip().upper()
        if key in Priority.__members__:
            return Priority[key]
        if key.isdigit():
            return Priority(int(key))
    raise ValueError(f"Nieznany priorytet Triage w konfiguracji: {value!r}")


def _validate_triangular(params: Sequence[float], field_name: str) -> Tuple[float, float, float]:
    if len(params) != 3:
        raise ValueError(f"{field_name} musi zawierać dokładnie 3 liczby [min, mode, max], otrzymano: {params!r}")
    left, mode, right = float(params[0]), float(params[1]), float(params[2])
    if left < 0.0 or not (left <= mode <= right):
        raise ValueError(
            f"{field_name} musi spełniać 0 <= min <= mode <= max, otrzymano: ({left}, {mode}, {right})"
        )
    return (left, mode, right)


def _make_triangular_sampler(bounds: Tuple[float, float, float]) -> Callable[[np.random.Generator], float]:
    left, mode, right = bounds
    if right <= left:
        return lambda _rng, val=left: float(val)
    return lambda rng, lo=left, md=mode, hi=right: float(rng.triangular(lo, md, hi))


@dataclass(frozen=True)
class PathsConfig:
    """Ścieżki do plików wejściowych symulacji (katalog baz oraz graf DEM .pkl / .graphml)."""

    candidate_bases: str = "config/candidate_bases.json"
    terrain_graph_pkl: str = "data/graphs/gorce_terrain_grid.pkl"
    terrain_graph_graphml: str = "data/graphs/gorce_terrain_grid.graphml"
    use_terrain_graph: bool = False

    @property
    def candidate_bases_path(self) -> Path:
        return _resolve_project_path(self.candidate_bases)

    @property
    def terrain_graph_pkl_path(self) -> Path:
        return _resolve_project_path(self.terrain_graph_pkl)

    @property
    def terrain_graph_graphml_path(self) -> Path:
        return _resolve_project_path(self.terrain_graph_graphml)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_bases": self.candidate_bases,
            "terrain_graph_pkl": self.terrain_graph_pkl,
            "terrain_graph_graphml": self.terrain_graph_graphml,
            "use_terrain_graph": self.use_terrain_graph,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PathsConfig":
        return cls(
            candidate_bases=str(data.get("candidate_bases", "config/candidate_bases.json")),
            terrain_graph_pkl=str(data.get("terrain_graph_pkl", "data/graphs/gorce_terrain_grid.pkl")),
            terrain_graph_graphml=str(data.get("terrain_graph_graphml", "data/graphs/gorce_terrain_grid.graphml")),
            use_terrain_graph=bool(data.get("use_terrain_graph", False)),
        )


@dataclass(frozen=True)
class ArrivalProcessConfig:
    """Konfiguracja procesu napływu wezwań (NHPP Poissona lub stały interwał)."""

    process_type: str = "poisson_nhpp"
    start_hour: float = 8.0
    peak_start: float = 10.0
    peak_end: float = 16.0
    peak_mean_min: float = 60.0
    off_peak_mean_min: float = 240.0
    constant_interval_min: float = 30.0

    def __post_init__(self) -> None:
        if self.process_type not in ("poisson_nhpp", "constant"):
            raise ValueError(
                f"Nieobsługiwany typ procesu napływu: {self.process_type!r} "
                "(dozwolone: 'poisson_nhpp', 'constant')."
            )
        if not (0.0 <= self.start_hour < 24.0):
            raise ValueError(f"start_hour musi należeć do [0, 24), otrzymano: {self.start_hour}")
        if not (0.0 <= self.peak_start <= 24.0) or not (0.0 <= self.peak_end <= 24.0):
            raise ValueError("peak_start oraz peak_end muszą należeć do [0, 24].")
        if self.peak_mean_min <= 0.0 or self.off_peak_mean_min <= 0.0:
            raise ValueError("peak_mean_min i off_peak_mean_min muszą być dodatnie.")
        if self.constant_interval_min <= 0.0:
            raise ValueError("constant_interval_min musi być dodatnie.")

    def build(self) -> AbstractArrivalProcess:
        if self.process_type == "constant":
            return ConstantArrivalProcess(interval_minutes=self.constant_interval_min)
        return PoissonArrivalProcess(
            peak_mean=self.peak_mean_min,
            off_peak_mean=self.off_peak_mean_min,
            start_hour=self.start_hour,
            peak_start=self.peak_start,
            peak_end=self.peak_end,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.process_type,
            "start_hour": self.start_hour,
            "peak_start": self.peak_start,
            "peak_end": self.peak_end,
            "peak_mean_min": self.peak_mean_min,
            "off_peak_mean_min": self.off_peak_mean_min,
            "constant_interval_min": self.constant_interval_min,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArrivalProcessConfig":
        return cls(
            process_type=str(data.get("type", data.get("process_type", "poisson_nhpp"))).strip().lower(),
            start_hour=float(data.get("start_hour", 8.0)),
            peak_start=float(data.get("peak_start", 10.0)),
            peak_end=float(data.get("peak_end", 16.0)),
            peak_mean_min=float(data.get("peak_mean_min", 60.0)),
            off_peak_mean_min=float(data.get("off_peak_mean_min", 240.0)),
            constant_interval_min=float(data.get("constant_interval_min", 30.0)),
        )


@dataclass(frozen=True)
class IncidentTypeConfig:
    """Konfiguracja pojedynczej kategorii zdarzenia ratunkowego GOPR."""

    name: str
    category_code: str
    priority: Priority
    weight: float
    required_rescuers: int = 1
    duration_triangular_min: Tuple[float, float, float] = (10.0, 15.0, 25.0)
    report_delay_triangular_min: Optional[Tuple[float, float, float]] = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError(f"Waga kategorii '{self.name}' nie może być ujemna: {self.weight}")
        if self.required_rescuers < 1:
            raise ValueError(f"required_rescuers dla '{self.name}' musi wynosić >= 1.")
        _validate_triangular(self.duration_triangular_min, f"{self.name}.duration_triangular_min")
        if self.report_delay_triangular_min is not None:
            _validate_triangular(self.report_delay_triangular_min, f"{self.name}.report_delay_triangular_min")

    def to_spec(self) -> IncidentTypeSpec:
        delay_sampler = (
            _make_triangular_sampler(self.report_delay_triangular_min)
            if self.report_delay_triangular_min is not None
            else None
        )
        return IncidentTypeSpec(
            name=self.name,
            category_code=self.category_code,
            priority=self.priority,
            required_rescuers=self.required_rescuers,
            duration_sampler=_make_triangular_sampler(self.duration_triangular_min),
            description=self.description,
            report_delay_sampler=delay_sampler,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category_code": self.category_code,
            "priority": self.priority.name,
            "weight": self.weight,
            "required_rescuers": self.required_rescuers,
            "duration_triangular_min": list(self.duration_triangular_min),
            "report_delay_triangular_min": (
                list(self.report_delay_triangular_min)
                if self.report_delay_triangular_min is not None
                else None
            ),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IncidentTypeConfig":
        raw_dur = data["duration_triangular_min"]
        dur_tuple = _validate_triangular(raw_dur, f"{data.get('name', 'incident')}.duration_triangular_min")
        raw_delay = data.get("report_delay_triangular_min")
        delay_tuple = (
            _validate_triangular(raw_delay, f"{data.get('name', 'incident')}.report_delay_triangular_min")
            if raw_delay is not None
            else None
        )
        return cls(
            name=str(data["name"]),
            category_code=str(data.get("category_code", data["name"])),
            priority=_parse_priority(data["priority"]),
            weight=float(data["weight"]),
            required_rescuers=int(data.get("required_rescuers", 1)),
            duration_triangular_min=dur_tuple,
            report_delay_triangular_min=delay_tuple,
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class TerrainHotspotConfig:
    """Punkt podwyższonego ryzyka (hotspot GPS) do mapowania na graf terenu DEM."""

    name: str
    lat: float
    lon: float
    weight: float = 1.0
    radius_m: float = 600.0

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError(f"Waga hotspotu '{self.name}' nie może być ujemna.")
        if self.radius_m < 0.0:
            raise ValueError(f"Promień hotspotu '{self.name}' nie może być ujemny.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "lat": self.lat,
            "lon": self.lon,
            "weight": self.weight,
            "radius_m": self.radius_m,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TerrainHotspotConfig":
        return cls(
            name=str(data["name"]),
            lat=float(data["lat"]),
            lon=float(data["lon"]),
            weight=float(data.get("weight", 1.0)),
            radius_m=float(data.get("radius_m", 600.0)),
        )


@dataclass(frozen=True)
class SpatialConfig:
    """Konfiguracja rozkładu przestrzennego zdarzeń (sieć węzłów oraz hotspoty GPS dla DEM)."""

    trail_node_weights: Dict[str, float] = field(default_factory=dict)
    search_node_weights: Dict[str, float] = field(default_factory=dict)
    background_trail_probability: float = 0.15
    trail_hotspots: Tuple[TerrainHotspotConfig, ...] = field(default_factory=tuple)
    search_hotspots: Tuple[TerrainHotspotConfig, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not (0.0 <= self.background_trail_probability <= 1.0):
            raise ValueError(
                f"background_trail_probability musi należeć do [0, 1], otrzymano: {self.background_trail_probability}"
            )

    def build_risk_model(self) -> GOPRHistoricalRiskModel:
        return GOPRHistoricalRiskModel(
            trail_weights=dict(self.trail_node_weights) if self.trail_node_weights else None,
            search_weights=dict(self.search_node_weights) if self.search_node_weights else None,
        )

    def build_spatial_sampler(
        self,
        graph: Optional[nx.DiGraph] = None,
        prefer_trails: bool = True,
    ) -> AbstractSpatialSampler:
        if graph is not None:
            return TerrainSpatialSampler(
                graph=graph,
                trail_hotspots=self.trail_hotspots,
                search_hotspots=self.search_hotspots,
                background_trail_probability=self.background_trail_probability,
                prefer_trails=prefer_trails,
            )
        return NodeNetworkSpatialSampler(risk_model=self.build_risk_model())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trail_node_weights": dict(self.trail_node_weights),
            "search_node_weights": dict(self.search_node_weights),
            "terrain_hotspots": {
                "background_trail_probability": self.background_trail_probability,
                "trail_incidents": [h.to_dict() for h in self.trail_hotspots],
                "search_lkp": [h.to_dict() for h in self.search_hotspots],
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpatialConfig":
        hotspots_raw = data.get("terrain_hotspots", {}) or {}
        trail_hotspots = tuple(
            TerrainHotspotConfig.from_dict(item)
            for item in hotspots_raw.get("trail_incidents", [])
        )
        search_hotspots = tuple(
            TerrainHotspotConfig.from_dict(item)
            for item in hotspots_raw.get("search_lkp", [])
        )
        return cls(
            trail_node_weights={
                str(k): float(v) for k, v in (data.get("trail_node_weights") or {}).items()
            },
            search_node_weights={
                str(k): float(v) for k, v in (data.get("search_node_weights") or {}).items()
            },
            background_trail_probability=float(hotspots_raw.get("background_trail_probability", 0.15)),
            trail_hotspots=trail_hotspots,
            search_hotspots=search_hotspots,
        )


@dataclass(frozen=True)
class StaffingBudgetConfig:
    """Budżet kadrowo-sprzętowy, parametry tempa ratowników oraz układ odniesienia Status Quo."""

    max_active_bases: int = 4
    professionals: int = 6
    volunteers: int = 6
    quads: int = 0
    professional_speed_factor: float = 1.15
    volunteer_speed_factor: float = 1.05
    quad_speed_factor: float = 2.6
    status_quo_allocation: Dict[str, Dict[str, int]] = field(default_factory=dict)
    status_quo_quads_allocation: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_active_bases < 1:
            raise ValueError("max_active_bases musi wynosić co najmniej 1.")
        if self.professionals < 0 or self.volunteers < 0 or self.quads < 0:
            raise ValueError("Budżet ratowników i quadów nie może być ujemny.")
        if (
            self.professional_speed_factor <= 0.0
            or self.volunteer_speed_factor <= 0.0
            or self.quad_speed_factor <= 0.0
        ):
            raise ValueError("Współczynniki prędkości muszą być dodatnie.")

    @property
    def total_staff_budget(self) -> int:
        return self.professionals + self.volunteers

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_active_bases": self.max_active_bases,
            "budget": {
                "professionals": self.professionals,
                "volunteers": self.volunteers,
                "quads": self.quads,
            },
            "speeds": {
                "professional_speed_factor": self.professional_speed_factor,
                "volunteer_speed_factor": self.volunteer_speed_factor,
                "quad_speed_factor": self.quad_speed_factor,
            },
            "status_quo_allocation": {
                bid: {
                    "professionals": int(spec.get("professionals", 0)),
                    "volunteers": int(spec.get("volunteers", 0)),
                    "quads": int(spec.get("quads", 0)),
                }
                for bid, spec in self.status_quo_allocation.items()
            },
            "status_quo_quads_allocation": {
                bid: {
                    "professionals": int(spec.get("professionals", 0)),
                    "volunteers": int(spec.get("volunteers", 0)),
                    "quads": int(spec.get("quads", 0)),
                }
                for bid, spec in self.status_quo_quads_allocation.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StaffingBudgetConfig":
        budget = data.get("budget", {}) or {}
        speeds = data.get("speeds", {}) or {}
        raw_sq = data.get("status_quo_allocation", {}) or {}
        status_quo = {
            str(bid): {
                "professionals": int(spec.get("professionals", 0)),
                "volunteers": int(spec.get("volunteers", 0)),
                "quads": int(spec.get("quads", 0)),
            }
            for bid, spec in raw_sq.items()
        }
        raw_sq_quads = data.get("status_quo_quads_allocation", {}) or {}
        status_quo_quads = {
            str(bid): {
                "professionals": int(spec.get("professionals", 0)),
                "volunteers": int(spec.get("volunteers", 0)),
                "quads": int(spec.get("quads", 0)),
            }
            for bid, spec in raw_sq_quads.items()
        }
        return cls(
            max_active_bases=int(data.get("max_active_bases", 4)),
            professionals=int(budget.get("professionals", data.get("professionals", 6))),
            volunteers=int(budget.get("volunteers", data.get("volunteers", 6))),
            quads=int(budget.get("quads", data.get("quads", 0))),
            professional_speed_factor=float(speeds.get("professional_speed_factor", 1.15)),
            volunteer_speed_factor=float(speeds.get("volunteer_speed_factor", 1.05)),
            quad_speed_factor=float(speeds.get("quad_speed_factor", 2.6)),
            status_quo_allocation=status_quo,
            status_quo_quads_allocation=status_quo_quads,
        )


@dataclass(frozen=True)
class SearchParamsConfig:
    """Konfiguracja parametrów detekcji i poszukiwań WiSAR (mapowana na SearchConfig)."""

    day_detection_radius_m: float = 250.0
    unresponsive_day_radius_m: float = 120.0
    fog_detection_radius_m: float = 100.0
    flashlight_night_radius_m: float = 180.0
    flashlight_pod_bonus: float = 0.15
    visibility_threshold_m: float = 50.0
    base_pod: float = 0.85
    poa_num_samples: int = 48
    poa_seed_offset: int = 10007
    max_search_steps: int = 500

    def __post_init__(self) -> None:
        if (
            self.day_detection_radius_m <= 0.0
            or self.unresponsive_day_radius_m <= 0.0
            or self.fog_detection_radius_m <= 0.0
            or self.flashlight_night_radius_m <= 0.0
        ):
            raise ValueError("Promienie wykrywania w sekcji 'search' muszą być dodatnie.")
        if not (0.0 <= self.base_pod <= 1.0):
            raise ValueError(f"base_pod musi należeć do [0, 1], otrzymano: {self.base_pod}")
        if self.flashlight_pod_bonus < 0.0:
            raise ValueError("flashlight_pod_bonus nie może być ujemne.")
        if self.poa_num_samples < 1:
            raise ValueError("poa_num_samples musi wynosić co najmniej 1.")
        if self.max_search_steps < 1:
            raise ValueError("max_search_steps musi wynosić co najmniej 1.")

    def to_search_config(self) -> SearchConfig:
        return SearchConfig(
            day_detection_radius_m=self.day_detection_radius_m,
            unresponsive_day_radius_m=self.unresponsive_day_radius_m,
            fog_detection_radius_m=self.fog_detection_radius_m,
            flashlight_night_radius_m=self.flashlight_night_radius_m,
            flashlight_pod_bonus=self.flashlight_pod_bonus,
            visibility_threshold_m=self.visibility_threshold_m,
            base_pod=self.base_pod,
            poa_num_samples=self.poa_num_samples,
            poa_seed_offset=self.poa_seed_offset,
            max_search_steps=self.max_search_steps,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "day_detection_radius_m": self.day_detection_radius_m,
            "unresponsive_day_radius_m": self.unresponsive_day_radius_m,
            "fog_detection_radius_m": self.fog_detection_radius_m,
            "flashlight_night_radius_m": self.flashlight_night_radius_m,
            "flashlight_pod_bonus": self.flashlight_pod_bonus,
            "visibility_threshold_m": self.visibility_threshold_m,
            "base_pod": self.base_pod,
            "poa_num_samples": self.poa_num_samples,
            "poa_seed_offset": self.poa_seed_offset,
            "max_search_steps": self.max_search_steps,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchParamsConfig":
        return cls(
            day_detection_radius_m=float(data.get("day_detection_radius_m", 250.0)),
            unresponsive_day_radius_m=float(data.get("unresponsive_day_radius_m", 120.0)),
            fog_detection_radius_m=float(data.get("fog_detection_radius_m", 100.0)),
            flashlight_night_radius_m=float(data.get("flashlight_night_radius_m", 180.0)),
            flashlight_pod_bonus=float(data.get("flashlight_pod_bonus", 0.15)),
            visibility_threshold_m=float(data.get("visibility_threshold_m", 50.0)),
            base_pod=float(data.get("base_pod", 0.85)),
            poa_num_samples=int(data.get("poa_num_samples", 48)),
            poa_seed_offset=int(data.get("poa_seed_offset", 10007)),
            max_search_steps=int(data.get("max_search_steps", 500)),
        )


@dataclass(frozen=True)
class DispatchParamsConfig:
    """Konfiguracja reguł kwalifikacji patroli na szlaku (mapowana na DispatchEligibilityConfig)."""

    first_responder_min_eta_gain_min: float = 5.0
    enforce_energy_threshold: bool = True
    enforce_equipment_check: bool = True

    def __post_init__(self) -> None:
        if self.first_responder_min_eta_gain_min < 0.0:
            raise ValueError("first_responder_min_eta_gain_min nie może być ujemne.")

    def to_eligibility_config(self) -> DispatchEligibilityConfig:
        return DispatchEligibilityConfig(
            first_responder_min_eta_gain_min=self.first_responder_min_eta_gain_min,
            enforce_energy_threshold=self.enforce_energy_threshold,
            enforce_equipment_check=self.enforce_equipment_check,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "first_responder_min_eta_gain_min": self.first_responder_min_eta_gain_min,
            "enforce_energy_threshold": self.enforce_energy_threshold,
            "enforce_equipment_check": self.enforce_equipment_check,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DispatchParamsConfig":
        return cls(
            first_responder_min_eta_gain_min=float(data.get("first_responder_min_eta_gain_min", 5.0)),
            enforce_energy_threshold=bool(data.get("enforce_energy_threshold", True)),
            enforce_equipment_check=bool(data.get("enforce_equipment_check", True)),
        )


@dataclass(frozen=True)
class SimulationParamsConfig:
    """Parametry wykonania symulacji DES oraz wagi funkcji celu J."""

    default_seed: int = 42
    default_num_incidents: int = 100
    tail_buffer_min: float = 240.0
    fitness_w_critical: float = 1.5
    unresolved_penalty: float = 100.0

    def __post_init__(self) -> None:
        if self.default_num_incidents < 1:
            raise ValueError("default_num_incidents musi wynosić co najmniej 1.")
        if self.tail_buffer_min < 0.0:
            raise ValueError("tail_buffer_min nie może być ujemne.")
        if self.fitness_w_critical < 0.0 or self.unresolved_penalty < 0.0:
            raise ValueError("Wagi funkcji celu (fitness_w_critical, unresolved_penalty) nie mogą być ujemne.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "default_seed": self.default_seed,
            "default_num_incidents": self.default_num_incidents,
            "tail_buffer_min": self.tail_buffer_min,
            "fitness_w_critical": self.fitness_w_critical,
            "unresolved_penalty": self.unresolved_penalty,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationParamsConfig":
        return cls(
            default_seed=int(data.get("default_seed", 42)),
            default_num_incidents=int(data.get("default_num_incidents", 100)),
            tail_buffer_min=float(data.get("tail_buffer_min", 240.0)),
            fitness_w_critical=float(data.get("fitness_w_critical", 1.5)),
            unresolved_penalty=float(data.get("unresolved_penalty", 100.0)),
        )


def _weather_to_dict(weather: WeatherConditions) -> Dict[str, float]:
    return {
        "rain_mm_h": float(weather.rain_mm_h),
        "snow_cm": float(weather.snow_cm),
        "wind_kmh": float(weather.wind_kmh),
        "visibility_m": float(weather.visibility_m),
    }


def _weather_from_dict(data: Dict[str, Any]) -> WeatherConditions:
    return WeatherConditions(
        rain_mm_h=float(data.get("rain_mm_h", 0.0)),
        snow_cm=float(data.get("snow_cm", 0.0)),
        wind_kmh=float(data.get("wind_kmh", 0.0)),
        visibility_m=float(data.get("visibility_m", 1000.0)),
    )


def _patrol_policy_to_dict(policy: PatrolPolicy) -> Dict[str, Any]:
    return {
        "min_patrol_size": policy.min_patrol_size,
        "search_team_size": policy.search_team_size,
        "stretcher_team_size": policy.stretcher_team_size,
        "allow_solo_departure": policy.allow_solo_departure,
        "prefer_same_base": policy.prefer_same_base,
        "sync_group_departure": policy.sync_group_departure,
        "sync_group_speed": policy.sync_group_speed,
        "disable_quads": policy.disable_quads,
    }


def _patrol_policy_from_dict(data: Dict[str, Any]) -> PatrolPolicy:
    search_sz = data.get("search_team_size")
    stretcher_sz = data.get("stretcher_team_size")
    return PatrolPolicy(
        min_patrol_size=int(data.get("min_patrol_size", 1)),
        search_team_size=int(search_sz) if search_sz is not None else None,
        stretcher_team_size=int(stretcher_sz) if stretcher_sz is not None else None,
        allow_solo_departure=bool(data.get("allow_solo_departure", True)),
        prefer_same_base=bool(data.get("prefer_same_base", False)),
        sync_group_departure=bool(data.get("sync_group_departure", False)),
        sync_group_speed=bool(data.get("sync_group_speed", False)),
        disable_quads=bool(data.get("disable_quads", False)),
    )


@dataclass
class SimulationConfig:
    """
    Główny obiekt konfiguracyjny symulacji GOPR ładowany z config/simulation_config.json.
    Dostarcza fabryki budujące gotowe komponenty symulacji bez zahardcodowanych stałych.
    """

    metadata: Dict[str, Any]
    paths: PathsConfig
    arrival_process: ArrivalProcessConfig
    incident_types: List[IncidentTypeConfig]
    spatial: SpatialConfig
    default_weather_profile: str
    weather_profiles: Dict[str, WeatherConditions]
    default_patrol_profile: str
    patrol_profiles: Dict[str, PatrolPolicy]
    staffing: StaffingBudgetConfig
    simulation: SimulationParamsConfig
    search: SearchParamsConfig = field(default_factory=SearchParamsConfig)
    dispatch: DispatchParamsConfig = field(default_factory=DispatchParamsConfig)

    def __post_init__(self) -> None:
        if not self.incident_types:
            raise ValueError("Konfiguracja musi zawierać co najmniej jedną kategorię zdarzeń (incident_types).")
        if sum(t.weight for t in self.incident_types) <= 0.0:
            raise ValueError("Suma wag w incident_types musi być dodatnia.")
        if not self.weather_profiles:
            raise ValueError("Konfiguracja musi zawierać co najmniej jeden profil pogody (weather_profiles).")
        if self.default_weather_profile not in self.weather_profiles:
            raise ValueError(
                f"Domyślny profil pogody '{self.default_weather_profile}' nie istnieje w weather_profiles "
                f"({list(self.weather_profiles.keys())})."
            )
        if not self.patrol_profiles:
            raise ValueError("Konfiguracja musi zawierać co najmniej jeden profil patroli (patrol_profiles).")
        if self.default_patrol_profile not in self.patrol_profiles:
            raise ValueError(
                f"Domyślny profil patroli '{self.default_patrol_profile}' nie istnieje w patrol_profiles "
                f"({list(self.patrol_profiles.keys())})."
            )

    # ------------------------------------------------------------------
    # Ładowanie i zapis JSON
    # ------------------------------------------------------------------

    @classmethod
    def load_default(cls) -> "SimulationConfig":
        """Wczytuje domyślną konfigurację z config/simulation_config.json."""
        return cls.from_json(DEFAULT_SIMULATION_CONFIG_PATH)

    @classmethod
    def from_json(cls, filepath: Union[str, Path]) -> "SimulationConfig":
        """Wczytuje i waliduje konfigurację symulacji z pliku JSON."""
        path = Path(filepath)
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationConfig":
        """Tworzy obiekt SimulationConfig ze słownika (np. sparsowanego JSON-a)."""
        metadata = dict(data.get("metadata", {}) or {})
        paths = PathsConfig.from_dict(data.get("paths", {}) or {})
        arrival = ArrivalProcessConfig.from_dict(data.get("arrival_process", {}) or {})
        incident_types = [
            IncidentTypeConfig.from_dict(item) for item in (data.get("incident_types") or [])
        ]
        spatial = SpatialConfig.from_dict(data.get("spatial", {}) or {})

        raw_weather = data.get("weather_profiles") or {}
        weather_profiles = {str(name): _weather_from_dict(cfg) for name, cfg in raw_weather.items()}
        default_weather = str(
            data.get("default_weather_profile") or next(iter(weather_profiles.keys()), "default")
        )

        raw_patrols = data.get("patrol_profiles") or {}
        patrol_profiles = {str(name): _patrol_policy_from_dict(cfg) for name, cfg in raw_patrols.items()}
        default_patrol = str(
            data.get("default_patrol_profile") or next(iter(patrol_profiles.keys()), "gopr_standard")
        )

        staffing = StaffingBudgetConfig.from_dict(data.get("staffing", {}) or {})
        sim_params = SimulationParamsConfig.from_dict(data.get("simulation", {}) or {})
        search_params = SearchParamsConfig.from_dict(data.get("search", {}) or {})
        dispatch_params = DispatchParamsConfig.from_dict(data.get("dispatch", {}) or {})

        return cls(
            metadata=metadata,
            paths=paths,
            arrival_process=arrival,
            incident_types=incident_types,
            spatial=spatial,
            default_weather_profile=default_weather,
            weather_profiles=weather_profiles,
            default_patrol_profile=default_patrol,
            patrol_profiles=patrol_profiles,
            staffing=staffing,
            simulation=sim_params,
            search=search_params,
            dispatch=dispatch_params,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializuje pełną konfigurację do słownika zgodnego ze schematem JSON."""
        return {
            "metadata": dict(self.metadata),
            "paths": self.paths.to_dict(),
            "arrival_process": self.arrival_process.to_dict(),
            "incident_types": [t.to_dict() for t in self.incident_types],
            "spatial": self.spatial.to_dict(),
            "default_weather_profile": self.default_weather_profile,
            "weather_profiles": {
                name: _weather_to_dict(w) for name, w in self.weather_profiles.items()
            },
            "default_patrol_profile": self.default_patrol_profile,
            "patrol_profiles": {
                name: _patrol_policy_to_dict(p) for name, p in self.patrol_profiles.items()
            },
            "staffing": self.staffing.to_dict(),
            "search": self.search.to_dict(),
            "dispatch": self.dispatch.to_dict(),
            "simulation": self.simulation.to_dict(),
        }

    def save_to_json(self, filepath: Union[str, Path]) -> None:
        """Zapisuje konfigurację do pliku JSON."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Fabryki komponentów symulacji (Plug-and-Play)
    # ------------------------------------------------------------------

    def get_weather(self, profile_name: Optional[str] = None) -> WeatherConditions:
        """Zwraca kopię WeatherConditions dla zadanego lub domyślnego profilu pogody."""
        key = profile_name or self.default_weather_profile
        if key not in self.weather_profiles:
            raise KeyError(
                f"Nieznany profil pogody '{key}'. Dostępne profile: {list(self.weather_profiles.keys())}"
            )
        return replace(self.weather_profiles[key])

    def get_patrol_policy(self, profile_name: Optional[str] = None) -> PatrolPolicy:
        """Zwraca obiekt PatrolPolicy dla zadanego lub domyślnego profilu patroli."""
        key = profile_name or self.default_patrol_profile
        if key not in self.patrol_profiles:
            raise KeyError(
                f"Nieznany profil patroli '{key}'. Dostępne profile: {list(self.patrol_profiles.keys())}"
            )
        return self.patrol_profiles[key]

    def build_arrival_process(self) -> AbstractArrivalProcess:
        """Buduje strategię napływu zdarzeń (NHPP Poissona lub stały interwał)."""
        return self.arrival_process.build()

    def build_triage_sampler(self) -> GOPRTriageSampler:
        """Buduje strategię kategoryzacji urazów z wagami i rozkładami trójkątnymi z konfiguracji."""
        specs_with_weights = [(cfg.to_spec(), cfg.weight) for cfg in self.incident_types]
        return GOPRTriageSampler(specs_with_weights=specs_with_weights)

    def build_risk_model(self) -> GOPRHistoricalRiskModel:
        """Buduje model wag przestrzennych GOPR."""
        return self.spatial.build_risk_model()

    def build_spatial_sampler(
        self,
        graph: Optional[nx.DiGraph] = None,
        prefer_trails: bool = True,
    ) -> AbstractSpatialSampler:
        """
        Buduje sampler przestrzenny:
        - dla graph=None -> klasyczny NodeNetworkSpatialSampler (12 węzłów),
        - dla podanego grafu DEM (.pkl) -> TerrainSpatialSampler z hotspotami GPS z JSON-a.
        """
        return self.spatial.build_spatial_sampler(graph=graph, prefer_trails=prefer_trails)

    def build_incident_generator(
        self,
        seed: Optional[int] = None,
        spatial_sampler: Optional[AbstractSpatialSampler] = None,
        graph: Optional[nx.DiGraph] = None,
        prefer_trails: bool = True,
    ) -> StochasticIncidentGenerator:
        """
        Buduje kompletny StochasticIncidentGenerator z pliku JSON.
        Przekazanie `graph` (z pliku .pkl) automatycznie włącza TerrainSpatialSampler;
        można też wstrzyknąć własny `spatial_sampler`.
        """
        resolved_seed = self.simulation.default_seed if seed is None else seed
        return StochasticIncidentGenerator(
            arrival_process=self.build_arrival_process(),
            spatial_sampler=spatial_sampler or self.build_spatial_sampler(graph=graph, prefer_trails=prefer_trails),
            type_sampler=self.build_triage_sampler(),
            seed=resolved_seed,
        )

    def load_base_catalog(self) -> RescueBaseCatalog:
        """Wczytuje katalog baz kandydujących ze ścieżki wskazanej w konfiguracji."""
        return RescueBaseCatalog.from_json(self.paths.candidate_bases_path)

    def build_status_quo_bases(
        self,
        catalog: Optional[RescueBaseCatalog] = None,
        clamp: bool = False,
    ) -> List[RescueBase]:
        """Buduje listę obiektów RescueBase dla układu odniesienia Status Quo z konfiguracji."""
        cat = catalog or self.load_base_catalog()
        return cat.build_configuration(
            staffing_by_base=self.staffing.status_quo_allocation,
            max_active_bases=self.staffing.max_active_bases,
            clamp=clamp,
        )

    def build_status_quo_quads_bases(
        self,
        catalog: Optional[RescueBaseCatalog] = None,
        clamp: bool = False,
    ) -> List[RescueBase]:
        """
        Buduje wariant Status Quo z quadami ATV w garażach baz (do eksperymentu Park & Hike).
        Jeśli sekcja `status_quo_quads_allocation` jest pusta, kopiuje `status_quo_allocation`
        z przydziałem 1 quada na każdą bazę z `allow_quads=True`.
        """
        cat = catalog or self.load_base_catalog()
        if self.staffing.status_quo_quads_allocation:
            spec_map = self.staffing.status_quo_quads_allocation
        else:
            spec_map = {
                bid: {
                    "professionals": int(spec.get("professionals", 0)),
                    "volunteers": int(spec.get("volunteers", 0)),
                    "quads": 1 if cat[bid].allow_quads and cat[bid].max_quads >= 1 else 0,
                }
                for bid, spec in self.staffing.status_quo_allocation.items()
            }
        return cat.build_configuration(
            staffing_by_base=spec_map,
            max_active_bases=self.staffing.max_active_bases,
            clamp=clamp,
        )

    def build_search_config(self) -> SearchConfig:
        """Buduje obiekt SearchConfig z sekcji `search` w pliku JSON."""
        return self.search.to_search_config()

    def build_search_manager(self) -> SearchManager:
        """Buduje SearchManager skonfigurowany parametrami z pliku JSON."""
        return SearchManager(config=self.build_search_config())

    def build_dispatch_eligibility_config(self) -> DispatchEligibilityConfig:
        """Buduje DispatchEligibilityConfig z sekcji `dispatch` w pliku JSON."""
        return self.dispatch.to_eligibility_config()

    def build_dispatch_eligibility_evaluator(self) -> DispatchEligibilityEvaluator:
        """Buduje DispatchEligibilityEvaluator skonfigurowany parametrami z pliku JSON."""
        return DispatchEligibilityEvaluator(config=self.build_dispatch_eligibility_config())

    def validate_staffing_against_budget(self, bases: Sequence[RescueBase]) -> List[str]:
        """
        Weryfikuje zadaną konfigurację baz względem globalnego budżetu z JSON-a
        oraz lokalnych ograniczeń fizycznych każdej bazy (validate_allocation).
        Zwraca listę naruszeń (pusta lista = konfiguracja w pełni dopuszczalna).
        """
        violations: List[str] = []
        active_bases = [b for b in bases if b.is_active]

        if len(active_bases) > self.staffing.max_active_bases:
            violations.append(
                f"Przekroczono maksymalną liczbę aktywnych baz "
                f"({len(active_bases)} > max_active_bases={self.staffing.max_active_bases})."
            )

        total_pro = sum(b.professionals for b in active_bases)
        total_vol = sum(b.volunteers for b in active_bases)
        total_quads = sum(b.quads for b in active_bases)

        if total_pro > self.staffing.professionals:
            violations.append(
                f"Przekroczono budżet ratowników zawodowych ({total_pro} > {self.staffing.professionals})."
            )
        if total_vol > self.staffing.volunteers:
            violations.append(
                f"Przekroczono budżet ochotników ({total_vol} > {self.staffing.volunteers})."
            )
        if total_quads > self.staffing.quads:
            violations.append(
                f"Przekroczono budżet quadów ({total_quads} > {self.staffing.quads})."
            )

        for base in bases:
            violations.extend(base.validate_allocation())

        return violations
