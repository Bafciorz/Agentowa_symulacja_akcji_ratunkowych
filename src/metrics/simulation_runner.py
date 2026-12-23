"""
Silnik symulacji i generator benchmarku do ewaluacji optymalizacyjnej (GOPR DES).

Moduł odpowiada za:
1. Obiektową reprezentację zbioru benchmarkowego wypadków (BenchmarkDataset).
2. Elastyczną konfigurację obsady personalno-sprzętowej baz GOPR (BaseStaffing: zawodowi, ochotnicy, quady).
3. Uruchamianie symulacji w SimPy dla zadanej konfiguracji obsady baz (allocation).
4. Agregację metryk czasowych (średni czas dotarcia, 95-percentyl Triage, funkcja kosztu J dla optymalizatora).
"""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence, Union, Iterator
import networkx as nx
import numpy as np
import simpy

from src.core.base import RescueBase
from src.core.config import SimulationConfig
from src.core.incident import Incident, Priority
from src.core.patrol import PatrolPolicy
from src.core.rescuer import Rescuer
from src.core.dispatcher import Dispatcher
from src.core.stochastic_generator import (
    PoissonArrivalProcess,
    StochasticIncidentGenerator,
    TerrainSpatialSampler,
)
from src.core.stochastic_interface import AbstractSpatialSampler
from src.routing.routing_interface import AbstractRoutingService
from src.routing.gorce_trails_network import GorceTrailRoutingService, GORCE_TRAIL_NODES
from src.routing.weather_conditions import WeatherConditions
from src.sar.coordination.lost_person_spec import ISRIDLostPersonProfileSampler, LostPersonSpec
from src.sar.search_manager import SearchManager
from src.visualization.recorder import AbstractSimulationRecorder


# ==============================================================================
# ELASTYCZNA OBSADA BAZY GOPR (BASE STAFFING)
# ==============================================================================

@dataclass
class BaseStaffing:
    """
    Obsada personalno-sprzętowa pojedynczej stacji / punktu ratunkowego GOPR.
    Pozwala optymalizatorowi precyzyjnie przydzielać różne zasoby do dowolnej bazy.
    """
    professionals: int = 0      # Ratownicy zawodowi (start natychmiast, tempo standardowe)
    volunteers: int = 0         # Ochotnicy (czas mobilizacji 5 min z domu/bazy)
    quads: int = 0              # Pojazdy zmotoryzowane (skuter śnieżny / quad, wysoka prędkość)

    @property
    def total_rescuers(self) -> int:
        """Łączna liczba ratowników/pojazdów w tej bazie."""
        return self.professionals + self.volunteers + self.quads

    @classmethod
    def from_any(cls, value: Union["BaseStaffing", int, Dict[str, int]]) -> "BaseStaffing":
        """
        Uniwersalny konwerter:
        - Obiekt BaseStaffing -> zwraca bez zmian,
        - Int (np. 2) -> traktowany jako 2 zawodowców,
        - Słownik (np. {"professionals": 2, "quads": 1}) -> tworzy obiekt BaseStaffing.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, int):
            return cls(professionals=value)
        if isinstance(value, dict):
            return cls(
                professionals=value.get("professionals", 0),
                volunteers=value.get("volunteers", 0),
                quads=value.get("quads", 0)
            )
        raise TypeError(f"Nieobsługiwany typ konfiguracji bazy: {type(value)}")


# ==============================================================================
# OBIEKTOWA REPREZENTACJA ZBIORU BENCHMARKOWEGO (BENCHMARK DATASET)
# ==============================================================================

@dataclass
class BenchmarkDataset:
    """
    Obiektowa reprezentacja wzorcowego zbioru wypadków w Gorcach.
    Enkapsuluje listę zdarzeń, użyte ziarno losowości (seed) oraz statystyki.
    """
    incidents: List[Incident]
    seed: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def generate(
        cls,
        num_incidents: Optional[int] = None,
        seed: Optional[int] = None,
        start_hour: Optional[float] = None,
        peak_mean: Optional[float] = None,
        off_peak_mean: Optional[float] = None,
        generator: Optional[StochasticIncidentGenerator] = None,
        config: Optional[SimulationConfig] = None,
        graph: Optional[nx.DiGraph] = None,
        spatial_sampler: Optional[AbstractSpatialSampler] = None,
    ) -> "BenchmarkDataset":
        """
        Metoda fabryczna: wytwarza powtarzalny zbiór N wypadków
        zgodnie z niejednorodnym procesem Poissona (opcjonalnie z SimulationConfig i grafem DEM .pkl).
        Przekazanie gotowego `spatial_sampler` pozwala uniknąć wielokrotnego budowania indeksu cKDTree
        przy generowaniu wielu replikacji Monte Carlo na dużym grafie terenu.
        """
        resolved_num = (
            num_incidents
            if num_incidents is not None
            else (config.simulation.default_num_incidents if config is not None else 100)
        )
        resolved_seed = (
            seed
            if seed is not None
            else (config.simulation.default_seed if config is not None else 42)
        )
        resolved_start_hour = (
            start_hour
            if start_hour is not None
            else (config.arrival_process.start_hour if config is not None else 8.0)
        )

        if generator is not None:
            gen = generator
        elif config is not None:
            gen = config.build_incident_generator(
                seed=resolved_seed,
                spatial_sampler=spatial_sampler,
                graph=graph,
            )
            if peak_mean is not None or off_peak_mean is not None or start_hour is not None:
                gen.arrival_process = PoissonArrivalProcess(
                    peak_mean=peak_mean if peak_mean is not None else config.arrival_process.peak_mean_min,
                    off_peak_mean=(
                        off_peak_mean if off_peak_mean is not None else config.arrival_process.off_peak_mean_min
                    ),
                    start_hour=resolved_start_hour,
                    peak_start=config.arrival_process.peak_start,
                    peak_end=config.arrival_process.peak_end,
                )
        else:
            resolved_sampler = (
                spatial_sampler
                if spatial_sampler is not None
                else (TerrainSpatialSampler(graph=graph) if graph is not None else None)
            )
            gen = StochasticIncidentGenerator(
                seed=resolved_seed,
                start_hour=resolved_start_hour,
                peak_mean=60.0 if peak_mean is None else peak_mean,
                off_peak_mean=240.0 if off_peak_mean is None else off_peak_mean,
                spatial_sampler=resolved_sampler,
            )

        incidents_list: List[Incident] = []
        current_time = 0.0

        for i in range(resolved_num):
            delay = gen.get_next_delay(current_time)
            current_time += delay
            inc_id = f"BENCH_{i+1:03d}"
            incident = gen.generate_incident(sim_time_minutes=round(current_time, 2), incident_id=inc_id)
            incidents_list.append(incident)

        meta = {
            "num_incidents": resolved_num,
            "seed": resolved_seed,
            "start_hour": resolved_start_hour,
            "total_span_minutes": round(current_time, 2)
        }

        return cls(incidents=incidents_list, seed=resolved_seed, metadata=meta)

    def save_to_json(self, filepath: Union[str, Path]) -> None:
        """Zapisuje zbiór benchmarkowy wraz z metadanymi do pliku JSON."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "seed": self.seed,
            "metadata": self.metadata,
            "incidents": [
                {
                    "incident_id": inc.incident_id,
                    "target_node": inc.target_node,
                    "priority": int(inc.priority),
                    "required_rescuers": inc.required_rescuers,
                    "rescue_duration": inc.rescue_duration,
                    "created_at": inc.created_at,
                    "incident_type": inc.incident_type,
                    "description": inc.description,
                    "report_delay_min": inc.report_delay_min,
                    "lost_person_spec": (
                        inc.lost_person_spec.to_dict()
                        if isinstance(inc.lost_person_spec, LostPersonSpec)
                        else None
                    ),
                }
                for inc in self.incidents
            ]
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_from_json(cls, filepath: Union[str, Path]) -> "BenchmarkDataset":
        """Wczytuje zbiór benchmarkowy z pliku JSON (obsługuje format obiektowy i surową listę)."""
        path = Path(filepath)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            raw_incidents = data
            seed = None
            metadata = {}
        else:
            raw_incidents = data.get("incidents", [])
            seed = data.get("seed", None)
            metadata = data.get("metadata", {})

        fallback_sampler = ISRIDLostPersonProfileSampler()
        incidents: List[Incident] = []
        for item in raw_incidents:
            inc_type = item.get("incident_type", "TRAUMA")
            raw_spec = item.get("lost_person_spec")
            report_delay = float(item.get("report_delay_min", 0.0))
            if raw_spec is not None:
                lp_spec: Optional[LostPersonSpec] = LostPersonSpec.from_dict(raw_spec)
                if report_delay <= 0.0:
                    report_delay = float(lp_spec.report_delay_min)
            elif str(inc_type).upper() == "SEARCH":
                lp_spec = fallback_sampler.derive_deterministic_profile(
                    incident_key=str(item["incident_id"]),
                    dataset_seed=seed,
                    fallback_report_delay_min=report_delay if report_delay > 0.0 else 60.0,
                )
                if report_delay <= 0.0:
                    report_delay = float(lp_spec.report_delay_min)
            else:
                lp_spec = None

            inc = Incident(
                incident_id=item["incident_id"],
                target_node=item["target_node"],
                priority=Priority(item["priority"]),
                required_rescuers=item.get("required_rescuers", 1),
                rescue_duration=item.get("rescue_duration", 30.0),
                created_at=item.get("created_at", 0.0),
                incident_type=inc_type,
                description=item.get("description", ""),
                report_delay_min=report_delay,
                lost_person_spec=lp_spec,
            )
            incidents.append(inc)

        return cls(incidents=incidents, seed=seed, metadata=metadata)

    def clone(self) -> "BenchmarkDataset":
        """Tworzy czystą kopię obiektów zdarzeń do nowej symulacji."""
        cloned_incidents = [
            Incident(
                incident_id=inc.incident_id,
                target_node=inc.target_node,
                priority=inc.priority,
                required_rescuers=inc.required_rescuers,
                rescue_duration=inc.rescue_duration,
                created_at=inc.created_at,
                incident_type=inc.incident_type,
                description=inc.description,
                report_delay_min=inc.report_delay_min,
                lost_person_spec=inc.lost_person_spec,
            )
            for inc in self.incidents
        ]
        return BenchmarkDataset(incidents=cloned_incidents, seed=self.seed, metadata=dict(self.metadata))

    @property
    def total_duration_hours(self) -> float:
        """Łączny czas trwania scenariusza w godzinach."""
        if not self.incidents:
            return 0.0
        max_time = max(inc.created_at for inc in self.incidents)
        return round(max_time / 60.0, 2)

    @property
    def priority_breakdown(self) -> Dict[str, int]:
        """Rozkład liczbowy kategorii priorytetów."""
        counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for inc in self.incidents:
            counts[inc.priority.name] = counts.get(inc.priority.name, 0) + 1
        return counts

    # Protokół kolekcji Pythona
    def __len__(self) -> int:
        return len(self.incidents)

    def __iter__(self) -> Iterator[Incident]:
        return iter(self.incidents)

    def __getitem__(self, index: int) -> Incident:
        return self.incidents[index]


# ==============================================================================
# RAPORT WYNIKOWY SYMULACJI (SIMULATION RESULTS)
# ==============================================================================

@dataclass
class SimulationResults:
    """Zagregowane wyniki z przebiegu symulacji dla danej dyslokacji ratowników."""
    allocation: Dict[str, Any]
    total_incidents: int
    resolved_count: int
    unresolved_count: int

    response_times: List[float] = field(default_factory=list)
    critical_response_times: List[float] = field(default_factory=list)

    mean_response_time: float = 0.0
    median_response_time: float = 0.0
    p95_response_time: float = 0.0
    p95_critical_response_time: float = 0.0
    total_fixed_cost: float = 0.0

    # Metryki modułów WiSAR (SEARCH) oraz ewakuacji do punktu przekazania PRM (EVACUATING)
    search_total_count: int = 0
    search_found_count: int = 0
    mean_search_response_time: float = 0.0
    mean_search_duration: float = 0.0
    evacuated_count: int = 0
    mean_evacuation_time: float = 0.0

    def compute_fitness(
        self,
        w_critical: float = 1.5,
        budget_penalty: float = 0.0,
        unresolved_penalty_per_incident: float = 100.0,
    ) -> float:
        """
        Oblicza wartość funkcji celu J minimalizowanej przez optymalizator Tomasza:
        J = Mean(T_response) + w_critical * P95(Triage_Critical) + Kary_budzetowe
        """
        crit_part = self.p95_critical_response_time if self.p95_critical_response_time > 0 else self.mean_response_time
        unresolved_penalty = self.unresolved_count * unresolved_penalty_per_incident
        j_score = self.mean_response_time + (w_critical * crit_part) + budget_penalty + unresolved_penalty
        return round(j_score, 2)

    def summary_dict(self) -> Dict[str, Any]:
        """Zwraca czytelny słownik ze statystykami."""
        alloc_summary = {}
        for base, val in self.allocation.items():
            if isinstance(val, BaseStaffing):
                alloc_summary[base] = {
                    "professionals": val.professionals,
                    "volunteers": val.volunteers,
                    "quads": val.quads
                }
            else:
                alloc_summary[base] = val

        return {
            "allocation": alloc_summary,
            "total_incidents": self.total_incidents,
            "resolved_count": self.resolved_count,
            "unresolved_count": self.unresolved_count,
            "mean_response_time_min": self.mean_response_time,
            "median_response_time_min": self.median_response_time,
            "p95_response_time_min": self.p95_response_time,
            "p95_critical_response_time_min": self.p95_critical_response_time,
            "total_fixed_cost": self.total_fixed_cost,
            "search_total_count": self.search_total_count,
            "search_found_count": self.search_found_count,
            "mean_search_response_time_min": self.mean_search_response_time,
            "mean_search_duration_min": self.mean_search_duration,
            "evacuated_count": self.evacuated_count,
            "mean_evacuation_time_min": self.mean_evacuation_time,
            "fitness_score_J": self.compute_fitness()
        }


# ==============================================================================
# GŁÓWNY SILNIK SYMULACJI (EVALUATION RUNNER DLA OPTYMALIZATORA)
# ==============================================================================

def _spawn_rescuers_for_rescue_base(
    orig_base: RescueBase,
    allocation_key: str,
    env: simpy.Environment,
    routing: AbstractRoutingService,
    rescuers: List[Rescuer],
    normalized_allocation: Dict[str, BaseStaffing],
    rescuer_counter: int,
    standard_speed_factor: float,
    quad_speed_factor: float,
    volunteer_speed_factor: float = 1.05,
    verbose: bool = False,
    search_manager: Optional[SearchManager] = None,
    recorder: Optional[AbstractSimulationRecorder] = None,
) -> tuple[int, float]:
    """
    Przypina obiekt RescueBase do aktualnego grafu (jeśli node_id brakuje lub pochodzi z innego grafu),
    inicjalizuje garaż/magazyn sprzętu w SimPy i powołuje ratowników tej stacji.
    Zwraca (nowy_rescuer_counter, fixed_cost_bazy).
    """
    base_obj = replace(orig_base)
    graph = getattr(routing, "graph", None)
    if graph is not None:
        if base_obj.node_id is None or base_obj.node_id not in graph:
            base_obj.snap_to_graph(graph)

    target_base_node = base_obj.node_id if base_obj.node_id is not None else base_obj.base_id
    if graph is not None and target_base_node not in graph:
        return rescuer_counter, 0.0

    base_obj.reset_runtime_resources(env)
    normalized_allocation[allocation_key] = BaseStaffing(
        professionals=base_obj.professionals,
        volunteers=base_obj.volunteers,
        quads=base_obj.quads,
    )

    label = str(allocation_key)[:6]
    for _ in range(base_obj.professionals):
        rescuers.append(
            Rescuer(
                env=env,
                agent_id=f"GOPR_Zawodowy_{label}_{rescuer_counter}",
                base_node=target_base_node,
                routing_service=routing,
                speed_factor=standard_speed_factor,
                is_volunteer=False,
                base=base_obj,
                quad_speed_factor=quad_speed_factor,
                verbose=verbose,
                search_manager=search_manager,
                recorder=recorder,
            )
        )
        rescuer_counter += 1

    for _ in range(base_obj.volunteers):
        rescuers.append(
            Rescuer(
                env=env,
                agent_id=f"GOPR_Ochotnik_{label}_{rescuer_counter}",
                base_node=target_base_node,
                routing_service=routing,
                speed_factor=volunteer_speed_factor,
                is_volunteer=True,
                base=base_obj,
                quad_speed_factor=quad_speed_factor,
                verbose=verbose,
                search_manager=search_manager,
                recorder=recorder,
            )
        )
        rescuer_counter += 1

    # Jeśli w bazie przydzielono quada bez dodatkowej obsady pieszej -> dedykowany patrol quadowy
    if base_obj.total_staff == 0 and base_obj.quads > 0:
        for _ in range(base_obj.quads):
            rescuers.append(
                Rescuer(
                    env=env,
                    agent_id=f"GOPR_Quad_{label}_{rescuer_counter}",
                    base_node=target_base_node,
                    routing_service=routing,
                    speed_factor=quad_speed_factor,
                    foot_speed_factor=standard_speed_factor,
                    has_permanent_quad=True,
                    is_volunteer=False,
                    base=base_obj,
                    quad_speed_factor=quad_speed_factor,
                    verbose=verbose,
                    search_manager=search_manager,
                )
            )
            rescuer_counter += 1

    active_cost = float(base_obj.fixed_cost) if base_obj.is_active else 0.0
    return rescuer_counter, active_cost


def run_simulation_evaluation(
    allocation: Union[Sequence[RescueBase], Dict[str, Union[RescueBase, BaseStaffing, int, Dict[str, int]]]],
    benchmark_incidents: Union[BenchmarkDataset, List[Incident]],
    weather: Optional[WeatherConditions] = None,
    routing_service: Optional[AbstractRoutingService] = None,
    quad_speed_factor: Optional[float] = None,
    standard_speed_factor: Optional[float] = None,
    patrol_policy: Optional[PatrolPolicy] = None,
    min_group_size: Optional[int] = None,
    config: Optional[SimulationConfig] = None,
    weather_profile: Optional[str] = None,
    patrol_profile: Optional[str] = None,
    volunteer_speed_factor: Optional[float] = None,
    tail_buffer_min: Optional[float] = None,
    verbose: bool = False,
    recorder: Optional[AbstractSimulationRecorder] = None,
    scenario_name: Optional[str] = None,
    candidate_bases: Optional[Sequence[RescueBase]] = None,
) -> SimulationResults:
    """
    Uruchamia pełną symulację DES dla zadanej dyslokacji baz/ratowników i zbioru wypadków.

    :param allocation: Lista wybranych obiektów RescueBase (z katalogu kandydatów) LUB słownik bazy -> BaseStaffing/int/dict.
    :param benchmark_incidents: Obiekt BenchmarkDataset lub lista obiektów Incident.
    :param weather: Warunki atmosferyczne (nadpisują profil z config).
    :param routing_service: Opcjonalny własny serwis trasowania (domyślnie: GorceTrailRoutingService).
    :param config: Opcjonalna konfiguracja SimulationConfig (z config/simulation_config.json).
    :param weather_profile: Nazwa profilu pogody z config (np. "summer", "winter").
    :param patrol_profile: Nazwa profilu patroli z config (np. "gopr_standard", "solo_legacy").
    :return: Obiekt SimulationResults z czasem reakcji i wskaźnikiem dopasowania J.
    """
    resolved_quad_speed = (
        quad_speed_factor
        if quad_speed_factor is not None
        else (config.staffing.quad_speed_factor if config is not None else 2.6)
    )
    resolved_standard_speed = (
        standard_speed_factor
        if standard_speed_factor is not None
        else (config.staffing.professional_speed_factor if config is not None else 1.15)
    )
    resolved_volunteer_speed = (
        volunteer_speed_factor
        if volunteer_speed_factor is not None
        else (config.staffing.volunteer_speed_factor if config is not None else 1.05)
    )
    resolved_tail_buffer = (
        tail_buffer_min
        if tail_buffer_min is not None
        else (config.simulation.tail_buffer_min if config is not None else 240.0)
    )
    if weather is not None:
        resolved_weather = weather
    elif config is not None:
        resolved_weather = config.get_weather(weather_profile)
    elif weather_profile is not None:
        resolved_weather = SimulationConfig.load_default().get_weather(weather_profile)
    else:
        resolved_weather = WeatherConditions(snow_cm=5.0, wind_kmh=20.0)
    if patrol_policy is not None:
        resolved_patrol_policy: Optional[PatrolPolicy] = patrol_policy
    elif min_group_size is not None:
        resolved_patrol_policy = None
    elif config is not None:
        resolved_patrol_policy = config.get_patrol_policy(patrol_profile)
    else:
        resolved_patrol_policy = None

    # 1. Klonowanie zdarzeń (nie modyfikujemy oryginalnego zbioru benchmarkowego)
    if isinstance(benchmark_incidents, BenchmarkDataset):
        incidents = benchmark_incidents.clone().incidents
    else:
        incidents = [
            Incident(
                incident_id=orig.incident_id,
                target_node=orig.target_node,
                priority=orig.priority,
                required_rescuers=orig.required_rescuers,
                rescue_duration=orig.rescue_duration,
                created_at=orig.created_at,
                incident_type=orig.incident_type,
                description=orig.description,
                report_delay_min=orig.report_delay_min,
                lost_person_spec=orig.lost_person_spec,
            )
            for orig in benchmark_incidents
        ]

    # 2. Tworzenie środowiska SimPy i serwisu trasowania
    env = simpy.Environment()
    if routing_service is not None:
        routing = routing_service
    else:
        routing = GorceTrailRoutingService(default_weather=resolved_weather)

    # 3. Elastyczne powoływanie ratowników (obsługa listy RescueBase oraz słownika BaseStaffing)
    shared_search_manager = config.build_search_manager() if config is not None else SearchManager()
    eligibility_evaluator = config.build_dispatch_eligibility_evaluator() if config is not None else None

    rescuers: List[Rescuer] = []
    rescuer_counter = 1
    total_fixed_cost = 0.0
    normalized_allocation: Dict[str, BaseStaffing] = {}

    if isinstance(allocation, Sequence) and not isinstance(allocation, (str, bytes)):
        for orig_base in allocation:
            rescuer_counter, base_cost = _spawn_rescuers_for_rescue_base(
                orig_base=orig_base,
                allocation_key=orig_base.base_id,
                env=env,
                routing=routing,
                rescuers=rescuers,
                normalized_allocation=normalized_allocation,
                rescuer_counter=rescuer_counter,
                standard_speed_factor=resolved_standard_speed,
                quad_speed_factor=resolved_quad_speed,
                volunteer_speed_factor=resolved_volunteer_speed,
                verbose=verbose,
                search_manager=shared_search_manager,
                recorder=recorder,
            )
            total_fixed_cost += base_cost
    else:
        for base_node, spec_raw in allocation.items():
            if isinstance(spec_raw, RescueBase):
                rescuer_counter, base_cost = _spawn_rescuers_for_rescue_base(
                    orig_base=spec_raw,
                    allocation_key=str(base_node),
                    env=env,
                    routing=routing,
                    rescuers=rescuers,
                    normalized_allocation=normalized_allocation,
                    rescuer_counter=rescuer_counter,
                    standard_speed_factor=resolved_standard_speed,
                    quad_speed_factor=resolved_quad_speed,
                    volunteer_speed_factor=resolved_volunteer_speed,
                    verbose=verbose,
                    search_manager=shared_search_manager,
                    recorder=recorder,
                )
                total_fixed_cost += base_cost
                continue

            if base_node not in GORCE_TRAIL_NODES and (hasattr(routing, "graph") and base_node not in routing.graph):
                continue

            staffing = BaseStaffing.from_any(spec_raw)
            normalized_allocation[base_node] = staffing

            # A. Ratownicy zawodowi (start natychmiast, tempo standardowe)
            for _ in range(staffing.professionals):
                r = Rescuer(
                    env=env,
                    agent_id=f"GOPR_Zawodowy_{base_node[:6]}_{rescuer_counter}",
                    base_node=base_node,
                    routing_service=routing,
                    speed_factor=resolved_standard_speed,
                    is_volunteer=False,
                    verbose=verbose,
                    search_manager=shared_search_manager,
                    recorder=recorder,
                )
                rescuers.append(r)
                rescuer_counter += 1

            # B. Ochotnicy (czas mobilizacji 5 min z domu/bazy)
            for _ in range(staffing.volunteers):
                r = Rescuer(
                    env=env,
                    agent_id=f"GOPR_Ochotnik_{base_node[:6]}_{rescuer_counter}",
                    base_node=base_node,
                    routing_service=routing,
                    speed_factor=resolved_volunteer_speed,
                    is_volunteer=True,
                    verbose=verbose,
                    search_manager=shared_search_manager,
                    recorder=recorder,
                )
                rescuers.append(r)
                rescuer_counter += 1

            # C. Quady / skutery śnieżne (wysoka prędkość, brak opóźnienia)
            for _ in range(staffing.quads):
                r = Rescuer(
                    env=env,
                    agent_id=f"GOPR_Quad_{base_node[:6]}_{rescuer_counter}",
                    base_node=base_node,
                    routing_service=routing,
                    speed_factor=resolved_quad_speed,
                    foot_speed_factor=resolved_standard_speed,
                    has_permanent_quad=True,
                    is_volunteer=False,
                    verbose=verbose,
                    search_manager=shared_search_manager,
                    recorder=recorder,
                )
                rescuers.append(r)
                rescuer_counter += 1

    dispatcher = Dispatcher(
        env=env,
        rescuers=rescuers,
        routing_service=routing,
        patrol_policy=resolved_patrol_policy,
        min_group_size=min_group_size,
        verbose=verbose,
        eligibility_evaluator=eligibility_evaluator,
        recorder=recorder,
    )

    if recorder is not None and hasattr(recorder, "bind_graph"):
        recorder.bind_graph(getattr(routing, "graph", None))
    if recorder is not None and hasattr(recorder, "configure_scenario"):
        ds_seed = benchmark_incidents.seed if isinstance(benchmark_incidents, BenchmarkDataset) else None
        s_hour = config.arrival_process.start_hour if config is not None else 8.0
        recorder.configure_scenario(
            scenario_name=scenario_name,
            seed=ds_seed,
            start_hour=s_hour,
            weather_profile=weather_profile or (config.default_weather_profile if config is not None else "default"),
            patrol_profile=patrol_profile or (config.default_patrol_profile if config is not None else "solo_legacy"),
            weather=resolved_weather,
            active_bases=dispatcher.get_operating_bases(),
            candidate_bases=candidate_bases,
        )

    # 4. Proces wprowadzający zdarzenia na osi czasu DES
    def incident_scheduler():
        for inc in incidents:
            wait_time = inc.created_at - env.now
            if wait_time > 0:
                yield env.timeout(wait_time)
            dispatcher.handle_incident(inc)

    env.process(incident_scheduler())

    # 5. Czas trwania symulacji: moment ostatniego wezwania + bufor końcowy
    max_created = max((inc.created_at for inc in incidents), default=0.0)
    sim_until = max_created + resolved_tail_buffer

    # Tymczasowa podmiana pogody na przekazanym routing_service bez naruszania @lru_cache ścieżek A*
    weather_explicitly_requested = (
        weather is not None or weather_profile is not None or config is not None
    )
    restore_routing_weather = False
    prev_routing_weather = None
    if routing_service is not None and weather_explicitly_requested and hasattr(routing, "weather"):
        prev_routing_weather = routing.weather
        routing.weather = resolved_weather
        restore_routing_weather = True

    try:
        env.run(until=sim_until)
    finally:
        if restore_routing_weather:
            routing.weather = prev_routing_weather

    # 6. Agregacja metryk (z uwzględnieniem cenzurowania prawostronnego dla wezwań nieosiągniętych)
    response_times = [inc.response_time for inc in incidents if inc.response_time is not None]
    critical_times = [
        inc.response_time for inc in incidents
        if inc.priority == Priority.CRITICAL and inc.response_time is not None
    ]

    effective_times = [
        inc.response_time if inc.response_time is not None else max(sim_until - inc.created_at, resolved_tail_buffer)
        for inc in incidents
    ]
    effective_critical_times = [
        inc.response_time if inc.response_time is not None else max(sim_until - inc.created_at, resolved_tail_buffer)
        for inc in incidents
        if inc.priority == Priority.CRITICAL
    ]

    resolved_count = sum(1 for inc in incidents if inc.is_resolved)
    unresolved_count = len(incidents) - resolved_count

    mean_resp = float(np.mean(effective_times)) if effective_times else 999.0
    median_resp = float(np.median(effective_times)) if effective_times else 999.0
    p95_resp = float(np.percentile(effective_times, 95)) if effective_times else 999.0
    p95_crit = float(np.percentile(effective_critical_times, 95)) if effective_critical_times else mean_resp

    # Metryki poszukiwań WiSAR (SEARCH) oraz ewakuacji do punktu przekazania PRM (EVACUATING)
    search_incidents = [inc for inc in incidents if str(inc.incident_type).upper() == "SEARCH"]
    search_found = [inc for inc in search_incidents if inc.response_time is not None]
    search_resp_times = [float(inc.response_time) for inc in search_found if inc.response_time is not None]
    search_durations = [
        max(0.0, float(inc.first_arrival_time) - float(inc.lkp_arrival_time))
        for inc in search_found
        if inc.first_arrival_time is not None and inc.lkp_arrival_time is not None
    ]

    evacuated_incidents = [
        inc for inc in incidents if inc.is_evacuated and inc.evacuation_completed_time is not None
    ]
    evac_times = [
        max(0.0, float(inc.evacuation_completed_time) - float(inc.created_at))
        for inc in evacuated_incidents
    ]

    results = SimulationResults(
        allocation=normalized_allocation,
        total_incidents=len(incidents),
        resolved_count=resolved_count,
        unresolved_count=unresolved_count,
        response_times=response_times,
        critical_response_times=critical_times,
        mean_response_time=round(mean_resp, 2),
        median_response_time=round(median_resp, 2),
        p95_response_time=round(p95_resp, 2),
        p95_critical_response_time=round(p95_crit, 2),
        total_fixed_cost=round(total_fixed_cost, 2),
        search_total_count=len(search_incidents),
        search_found_count=len(search_found),
        mean_search_response_time=round(float(np.mean(search_resp_times)), 2) if search_resp_times else 0.0,
        mean_search_duration=round(float(np.mean(search_durations)), 2) if search_durations else 0.0,
        evacuated_count=len(evacuated_incidents),
        mean_evacuation_time=round(float(np.mean(evac_times)), 2) if evac_times else 0.0,
    )
    if recorder is not None and hasattr(recorder, "finalize"):
        recorder.finalize(sim_until_min=sim_until, incidents=incidents, results=results)
    return results
