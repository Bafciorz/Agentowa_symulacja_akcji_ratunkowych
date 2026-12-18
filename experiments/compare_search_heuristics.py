"""
Porównawczy eksperyment Monte Carlo (CRN) heurystyk poszukiwawczych WiSAR / GOPR.

Uruchamia sparowane scenariusze `SEARCH` (Common Random Numbers — ten sam punkt LKP,
profil `LostPersonSpec`, opóźnienie zgłoszenia i ziarno LPB) na domyślnym 12-węzłowym
grafie Gorców (`GorceTrailRoutingService`) z rzeczywistym obiektem `RescueBase`
(`Schronisko_Turbacz`) oraz parametrami z `config/simulation_config.json`.

Założenia metodologiczne zapewniające dokładność i uczciwość porównania:
1. **Wspólny, stały horyzont odcięcia `τ` od dotarcia do LKP** (domyślnie `480 min` = 8 h).
   Każdy przebieg SimPy trwa co najmniej `τ + 240 min` (z asercją `lkp_arrival + τ <= sim_until`),
   dzięki czemu:
   - `RMST(τ) = (1/N) * sum(min(T_search, τ))` jest dokładnym estymatorem ograniczonego
     średniego czasu przeżycia (brak zmiennego cenzurowania zależnego od odległości LKP),
   - empiryczna krzywa skumulowana `ECDF(t)` na `[0, τ]` jest dokładna (brak cenzurowania przed `τ`).
2. **Wyrównane promienie ISRID (`--mode matched-isrid`, domyślny):**
   każda taktyka bazowa dostaje dokładnie ten sam budżet kwartyli `ISRID_MOUNTAIN_QUARTILES[category]`
   i fallback `BayesianPOASearchTactic`, jakiego używa `ProfileTacticSelector` (`Q75` dla
   `TrailHasty` i `Drainage`, `(Q25, Q50)` dla `SectorSweep`). Pozwala to oddzielić efekt
   adaptacyjnego doboru taktyki od arbitralnego wyboru promienia. Dodatkowo dostępny jest
   tryb ablacji `--mode pure` (nieograniczone promienie, bez fallbacku `Bayesian POA`).
3. **Pełna przejrzystość fallbacku:** `InstrumentedTacticPipeline` zlicza dokładnie, która
   faza (`TrailHasty`, `Drainage`, `SectorSweep`, `BayesianPOA`) podjęła każdą decyzję wyboru
   kolejnego węzła — wynik jest widoczny zarówno na wykresie zbiorczym, jak i w każdej komórce
   mapy ciepła.
4. **Statystyka sparowana CRN:** obliczane są sparowane różnice `Δ RMST(τ)` względem
   `Bayesian POA` (95% CI t-Studenta dla różnic, test t dla prób zależnych, test Wilcoxona
   z poprawką Holma-Bonferroniego dla porównań wielokrotnych).
5. **Wbudowane asercje poprawności:** weryfikacja szczelności CRN (`0` rozbieżności pozycji
   zaginionego i czasu dotarcia do LKP), braku cenzurowania przed `τ`, efektywnego `POD`
   (wykrywanie saturacji przy `0,99`) oraz atrybutów grafu.

Użycie:
    PYTHONPATH=. python experiments/compare_search_heuristics.py
    PYTHONPATH=. python experiments/compare_search_heuristics.py --mode pure --no-plots
    PYTHONPATH=. python experiments/compare_search_heuristics.py --cases-per-category 100 --tau 480 --weather summer
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import simpy

from experiments.reporting import PALETTE
from src.core.base import RescueBaseCatalog
from src.core.config import PROJECT_ROOT, SimulationConfig
from src.core.dispatcher import Dispatcher
from src.core.incident import Incident, Priority
from src.core.rescuer import Rescuer
from src.routing.gorce_trails_network import GorceTrailRoutingService
from src.routing.rescuee.rescuee_state import InjurySeverity, LostPersonCategory, RescueeState
from src.sar.coordination.lost_person_spec import LostPersonSpec
from src.sar.search_manager import SearchManager
from src.sar.tactics import (
    AbstractTacticSelector,
    BayesianPOASearchTactic,
    DrainageSearchTactic,
    ISRID_MOUNTAIN_QUARTILES,
    PipelineFactory,
    ProfileTacticSelector,
    SectorSweepTactic,
    TacticPipeline,
    TrailHastySearchTactic,
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "visualizations"
DEFAULT_BASE_NODE = "Schronisko_Turbacz"
DEFAULT_PATROL_PROFILE = "gopr_standard"
DEFAULT_WEATHER_PROFILE = "summer"
DEFAULT_CASES_PER_CATEGORY = 100
DEFAULT_TAU_MIN = 480.0
DEFAULT_TRANSIT_BUFFER_MIN = 240.0
DEFAULT_SEED = 2026
UNBOUNDED_RADIUS_M = 20000.0
TIE_TOLERANCE_MIN = 0.05

ISRID_CATEGORIES: Tuple[LostPersonCategory, ...] = (
    LostPersonCategory.HIKER,
    LostPersonCategory.TRAIL_RUNNER,
    LostPersonCategory.GATHERER,
    LostPersonCategory.CHILD,
    LostPersonCategory.DEMENTIA,
    LostPersonCategory.BACKCOUNTRY_SKIER,
)

CATEGORY_LABELS_PL: Dict[LostPersonCategory, str] = {
    LostPersonCategory.HIKER: "Turysta\n(HIKER)",
    LostPersonCategory.TRAIL_RUNNER: "Biegacz górski\n(TRAIL_RUNNER)",
    LostPersonCategory.GATHERER: "Grzybiarz\n(GATHERER)",
    LostPersonCategory.CHILD: "Dziecko\n(CHILD)",
    LostPersonCategory.DEMENTIA: "Demencja\n(DEMENTIA)",
    LostPersonCategory.BACKCOUNTRY_SKIER: "Skiturowiec\n(BACKCOUNTRY_SKIER)",
}

# Spójne kolory taktyk we wszystkich panelach (oparte na PALETTE z experiments/reporting.py)
STAGE_ORDER: Tuple[str, ...] = (
    "BayesianPOASearch",
    "TrailHastySearch (SPD)",
    "DrainageSearch",
    "SectorSweep (STP)",
)
STAGE_LABELS_PL: Dict[str, str] = {
    "BayesianPOASearch": "Bayesian POA",
    "TrailHastySearch (SPD)": "Trail Hasty (SPD)",
    "DrainageSearch": "Drainage Search",
    "SectorSweep (STP)": "Sector Sweep (STP)",
}
STAGE_COLORS: Dict[str, str] = {
    "BayesianPOASearch": PALETTE[0],       # granat GOPR
    "TrailHastySearch (SPD)": PALETTE[2],  # zieleń leśna
    "DrainageSearch": PALETTE[3],          # czerwień alarmowa
    "SectorSweep (STP)": PALETTE[4],       # fiolet pomocniczy
}


class CategoryAwareSelector(AbstractTacticSelector):
    """Selektor budujący `TacticPipeline` jako funkcję `(LostPersonCategory, patrol_ordinal)`."""

    def __init__(self, builder: Callable[[LostPersonCategory, int], TacticPipeline]) -> None:
        self._builder = builder

    def register_category(self, category: LostPersonCategory, factory: PipelineFactory) -> None:
        prev = self._builder
        self._builder = lambda cat, ordinal: factory(ordinal) if cat == category else prev(cat, ordinal)

    def select_pipeline(self, category: LostPersonCategory, patrol_ordinal: int = 0) -> TacticPipeline:
        return self._builder(category, max(0, int(patrol_ordinal)))


class InstrumentedTacticPipeline(TacticPipeline):
    """
    Bezpieczny wrapper `TacticPipeline` (bez globalnego monkey-patchingu), zliczający,
    która faza potoku zwróciła każdą kolejną decyzję wyboru węzła (`chosen is not None`).
    """

    def __init__(self, inner: TacticPipeline, stage_counter: Counter[str]) -> None:
        super().__init__(inner._stages)
        self._active_index = inner._active_index
        self._stage_counter = stage_counter

    def choose_next_node(
        self,
        group_id: str,
        current_node: Any,
        context: Any,
        routing_service: Any,
        rng: Optional[np.random.Generator] = None,
    ) -> Any:
        chosen = super().choose_next_node(
            group_id=group_id,
            current_node=current_node,
            context=context,
            routing_service=routing_service,
            rng=rng,
        )
        if chosen is not None:
            self._stage_counter[self.current_stage.name] += 1
        return chosen


class InstrumentedTacticSelector(AbstractTacticSelector):
    """Opakowuje potoki zwracane przez dowolny `AbstractTacticSelector` w `InstrumentedTacticPipeline`."""

    def __init__(self, inner: AbstractTacticSelector, stage_counter: Counter[str]) -> None:
        self._inner = inner
        self._stage_counter = stage_counter

    def register_category(self, category: LostPersonCategory, factory: PipelineFactory) -> None:
        self._inner.register_category(category, factory)

    def select_pipeline(self, category: LostPersonCategory, patrol_ordinal: int = 0) -> TacticPipeline:
        return InstrumentedTacticPipeline(
            inner=self._inner.select_pipeline(category, patrol_ordinal=patrol_ordinal),
            stage_counter=self._stage_counter,
        )


@dataclass(frozen=True)
class HeuristicSpec:
    """Definicja pojedynczej porównywanej heurystyki poszukiwawczej."""

    key: str
    label: str
    short_label: str
    color: str
    linestyle: str
    selector_factory: Callable[[], AbstractTacticSelector]


@dataclass(frozen=True)
class SearchCase:
    """Pojedynczy sparowany scenariusz `SEARCH` (CRN) współdzielony między heurystykami."""

    case_id: int
    lkp_node: str
    spec: LostPersonSpec
    rescue_duration_min: float


@dataclass(frozen=True)
class SearchTrialRecord:
    """Wynik pojedynczego uruchomienia symulacji DES dla pary `(heurystyka, scenariusz)`."""

    heuristic_key: str
    case_id: int
    category: LostPersonCategory
    lkp_node: str
    lost_person_node: Optional[str]
    lkp_arrival_min: float
    found_within_tau: bool
    search_duration_min: Optional[float]
    rmst_duration_min: float
    visited_nodes_count: int
    patrol_shifts: int
    stage_decisions: Tuple[Tuple[str, int], ...]


def build_heuristics(mode: str) -> Tuple[HeuristicSpec, ...]:
    """
    Zwraca zestaw porównywanych heurystyk dla zadanego trybu:
    - `matched-isrid`: wyrównane kwartyle `ISRID_MOUNTAIN_QUARTILES[category]` + fallback `BayesianPOA`,
      identyczne z kontraktem `ProfileTacticSelector` (`Q75` dla `TrailHasty` i `Drainage`,
      `(Q25, Q50)` dla `SectorSweep`).
    - `pure`: ablacja — pojedyncze taktyki z nieograniczonym promieniem (`20 km`), bez fallbacku
      `BayesianPOA` (0% kroków fallbacku).
    """
    bayesian = HeuristicSpec(
        key="bayesian_poa",
        label="Bayesian POA",
        short_label="Bayesian\nPOA",
        color=PALETTE[0],
        linestyle="-",
        selector_factory=lambda: CategoryAwareSelector(
            lambda _cat, _ord: TacticPipeline([BayesianPOASearchTactic()])
        ),
    )
    if mode == "matched-isrid":
        return (
            bayesian,
            HeuristicSpec(
                key="isrid_adaptive",
                label="ISRID (adaptacyjna)",
                short_label="ISRID\n(adaptacyjna)",
                color=PALETTE[1],
                linestyle="--",
                selector_factory=ProfileTacticSelector,
            ),
            HeuristicSpec(
                key="trail_hasty_q75",
                label="Trail Hasty (Q75) + POA",
                short_label="Trail Hasty\n(Q75) + POA",
                color=PALETTE[2],
                linestyle="-.",
                selector_factory=lambda: CategoryAwareSelector(
                    lambda cat, _ord: TacticPipeline(
                        [
                            TrailHastySearchTactic(max_radius_m=ISRID_MOUNTAIN_QUARTILES[cat].q75_m),
                            BayesianPOASearchTactic(),
                        ]
                    )
                ),
            ),
            HeuristicSpec(
                key="drainage_q75",
                label="Drainage (Q75) + POA",
                short_label="Drainage\n(Q75) + POA",
                color=PALETTE[3],
                linestyle=":",
                selector_factory=lambda: CategoryAwareSelector(
                    lambda cat, _ord: TacticPipeline(
                        [
                            DrainageSearchTactic(max_radius_m=ISRID_MOUNTAIN_QUARTILES[cat].q75_m),
                            BayesianPOASearchTactic(),
                        ]
                    )
                ),
            ),
            HeuristicSpec(
                key="sector_sweep_q25_50",
                label="Sector Sweep (Q25/50) + POA",
                short_label="Sector Sweep\n(Q25/50) + POA",
                color=PALETTE[4],
                linestyle=(0, (5, 2, 1, 2)),
                selector_factory=lambda: CategoryAwareSelector(
                    lambda cat, _ord: TacticPipeline(
                        [
                            SectorSweepTactic(
                                ring_radii_m=(
                                    ISRID_MOUNTAIN_QUARTILES[cat].q25_m,
                                    ISRID_MOUNTAIN_QUARTILES[cat].q50_m,
                                )
                            ),
                            BayesianPOASearchTactic(),
                        ]
                    )
                ),
            ),
        )
    if mode == "pure":
        return (
            bayesian,
            HeuristicSpec(
                key="trail_hasty_pure",
                label="Trail Hasty (czysta, bez POA)",
                short_label="Trail Hasty\n(bez POA)",
                color=PALETTE[2],
                linestyle="-.",
                selector_factory=lambda: CategoryAwareSelector(
                    lambda _cat, _ord: TacticPipeline([TrailHastySearchTactic(max_radius_m=UNBOUNDED_RADIUS_M)])
                ),
            ),
            HeuristicSpec(
                key="drainage_pure",
                label="Drainage (czysta, bez POA)",
                short_label="Drainage\n(bez POA)",
                color=PALETTE[3],
                linestyle=":",
                selector_factory=lambda: CategoryAwareSelector(
                    lambda _cat, _ord: TacticPipeline([DrainageSearchTactic(max_radius_m=UNBOUNDED_RADIUS_M)])
                ),
            ),
            HeuristicSpec(
                key="sector_sweep_pure",
                label="Sector Sweep (czysta, bez POA)",
                short_label="Sector Sweep\n(bez POA)",
                color=PALETTE[4],
                linestyle=(0, (5, 2, 1, 2)),
                selector_factory=lambda: CategoryAwareSelector(
                    lambda _cat, _ord: TacticPipeline(
                        [SectorSweepTactic(ring_radii_m=(1100.0, 3100.0, 5800.0, UNBOUNDED_RADIUS_M))]
                    )
                ),
            ),
        )
    raise ValueError(f"Nieznany tryb eksperymentu: {mode!r} (dozwolone: 'matched-isrid', 'pure').")


def _extract_search_delay_bounds(cfg: SimulationConfig) -> Tuple[float, float, float]:
    for inc_cfg in cfg.incident_types:
        if inc_cfg.name.upper() == "SEARCH" and inc_cfg.report_delay_triangular_min is not None:
            return inc_cfg.report_delay_triangular_min
    return (30.0, 60.0, 120.0)


def _extract_search_lkp_pool(
    cfg: SimulationConfig,
    base_node: str,
    weighted: bool,
) -> Tuple[List[str], np.ndarray]:
    candidates = [
        (node, float(weight))
        for node, weight in cfg.spatial.search_node_weights.items()
        if float(weight) > 0.0 and node != base_node
    ]
    if not candidates:
        raise ValueError("Brak dodatnich wag w `spatial.search_node_weights` poza węzłem bazowym.")
    nodes = [node for node, _ in candidates]
    if weighted:
        raw = np.array([weight for _, weight in candidates], dtype=float)
        probs = raw / raw.sum()
    else:
        probs = np.full(len(nodes), 1.0 / len(nodes), dtype=float)
    return nodes, probs


def generate_paired_cases(
    cfg: SimulationConfig,
    cases_per_category: int,
    seed: int,
    base_node: str,
    weighted_lkp: bool = False,
) -> List[SearchCase]:
    """Generuje zbalansowany zbiór sparowanych przypadków `SEARCH` (po `cases_per_category` na kategorię ISRID)."""
    rng = np.random.default_rng(seed)
    lkp_nodes, lkp_probs = _extract_search_lkp_pool(cfg, base_node=base_node, weighted=weighted_lkp)
    d_lo, d_mode, d_hi = _extract_search_delay_bounds(cfg)

    cases: List[SearchCase] = []
    case_id = 0
    for category in ISRID_CATEGORIES:
        for _ in range(cases_per_category):
            lkp_node = str(rng.choice(lkp_nodes, p=lkp_probs))
            report_delay = round(float(rng.triangular(d_lo, d_mode, d_hi)), 2)
            has_flashlight = bool(rng.random() < 0.70)
            lpb_seed = int(rng.integers(1, 2**31 - 1))
            rescue_duration = round(float(rng.triangular(30.0, 60.0, 120.0)), 2)
            cases.append(
                SearchCase(
                    case_id=case_id,
                    lkp_node=lkp_node,
                    spec=LostPersonSpec(
                        category=category,
                        has_flashlight=has_flashlight,
                        report_delay_min=report_delay,
                        initial_energy_kj=2500.0,
                        initial_injury=InjurySeverity.NONE,
                        lpb_seed=lpb_seed,
                    ),
                    rescue_duration_min=rescue_duration,
                )
            )
            case_id += 1
    return cases


def run_single_trial(
    heuristic: HeuristicSpec,
    case: SearchCase,
    cfg: SimulationConfig,
    routing: GorceTrailRoutingService,
    search_manager: SearchManager,
    catalog: RescueBaseCatalog,
    base_node: str,
    patrol_profile: str,
    tau_min: float,
    sim_until: float,
) -> SearchTrialRecord:
    """Uruchamia pojedynczą izolowaną symulację SimPy dla jednej akcji `SEARCH` z rzeczywistym `RescueBase`."""
    env = simpy.Environment()
    patrol_policy = cfg.get_patrol_policy(patrol_profile)
    team_size = max(1, int(patrol_policy.search_team_size or patrol_policy.min_patrol_size or 3))
    speed_factor = float(cfg.staffing.professional_speed_factor)

    base_obj = replace(catalog[base_node], professionals=team_size, volunteers=0, quads=0)
    if base_obj.node_id is None or base_obj.node_id not in routing.graph:
        base_obj.snap_to_graph(routing.graph)
    base_obj.reset_runtime_resources(env)

    stage_counter: Counter[str] = Counter()
    selector = InstrumentedTacticSelector(heuristic.selector_factory(), stage_counter)

    rescuers = [
        Rescuer(
            env=env,
            agent_id=f"GOPR_STP_{idx + 1}",
            base_node=base_node,
            base=base_obj,
            routing_service=routing,
            speed_factor=speed_factor,
            is_volunteer=False,
            verbose=False,
            search_manager=search_manager,
            tactic_selector=selector,
        )
        for idx in range(team_size)
    ]
    for rescuer in rescuers:
        rescuer.disable_quads = True

    dispatcher = Dispatcher(
        env=env,
        rescuers=rescuers,
        routing_service=routing,
        patrol_policy=patrol_policy,
        verbose=False,
        eligibility_evaluator=cfg.build_dispatch_eligibility_evaluator(),
    )

    incident = Incident(
        incident_id=f"SEARCH_{case.case_id:04d}",
        target_node=case.lkp_node,
        priority=Priority.MEDIUM,
        required_rescuers=1,
        rescue_duration=case.rescue_duration_min,
        created_at=0.0,
        incident_type="SEARCH",
        description=f"CRN {case.spec.category.value}",
        report_delay_min=case.spec.report_delay_min,
        lost_person_spec=case.spec,
    )

    def _schedule() -> Generator[simpy.Event, Any, None]:
        yield env.timeout(0.0)
        dispatcher.handle_incident(incident)

    env.process(_schedule())
    env.run(until=sim_until)

    if incident.lkp_arrival_time is None:
        raise RuntimeError(
            f"Patrol nie dotarł do LKP ({case.lkp_node}) w horyzoncie {sim_until:.1f} min "
            f"(case={case.case_id}, heurystyka={heuristic.key})."
        )
    lkp_arr = float(incident.lkp_arrival_time)
    if lkp_arr + tau_min > sim_until + 1e-9:
        raise RuntimeError(
            f"Naruszenie gwarancji braku cenzurowania przed τ: lkp_arr={lkp_arr:.2f} + τ={tau_min:.2f} "
            f"> sim_until={sim_until:.2f}. Zwiększ bufor tranzytowy."
        )

    found_t = float(incident.first_arrival_time) if incident.first_arrival_time is not None else None
    raw_dur = max(0.0, found_t - lkp_arr) if found_t is not None else None
    found_within_tau = raw_dur is not None and raw_dur <= tau_min
    rmst_dur = float(raw_dur) if found_within_tau and raw_dur is not None else float(tau_min)

    ctx = incident.search_context
    lp_node = (
        str(ctx.target_rescuee_state.current_node)
        if (ctx is not None and ctx.target_rescuee_state is not None and ctx.target_rescuee_state.current_node is not None)
        else None
    )
    if ctx is not None:
        visited_set = set(ctx.visited_nodes)
        if ctx.found_at_node is not None and found_within_tau:
            visited_set.add(ctx.found_at_node)
        visited_count = len(visited_set)
        patrol_shifts = max(1, len(ctx._patrol_ordinals))
    else:
        visited_count = 0
        patrol_shifts = 0

    return SearchTrialRecord(
        heuristic_key=heuristic.key,
        case_id=case.case_id,
        category=case.spec.category,
        lkp_node=case.lkp_node,
        lost_person_node=lp_node,
        lkp_arrival_min=lkp_arr,
        found_within_tau=found_within_tau,
        search_duration_min=float(raw_dur) if found_within_tau and raw_dur is not None else None,
        rmst_duration_min=rmst_dur,
        visited_nodes_count=visited_count,
        patrol_shifts=patrol_shifts,
        stage_decisions=tuple(sorted(stage_counter.items())),
    )


def verify_experiment_integrity(
    heuristics: Sequence[HeuristicSpec],
    records_by_key: Dict[str, List[SearchTrialRecord]],
    n_total: int,
    tau_min: float,
    sim_until: float,
    routing: GorceTrailRoutingService,
    search_manager: SearchManager,
    cfg: SimulationConfig,
    base_node: str,
    patrol_profile: str,
) -> Dict[str, Any]:
    """
    Wykonuje twarde asercje poprawności CRN i wypisuje jawny audyt środowiska
    (geometria grafu, brakujące atrybuty terenowe, saturacja efektywnego POD).
    """
    lp_mismatches = 0
    lkp_mismatches = 0
    max_lkp_arr = 0.0
    min_lkp_arr = math.inf

    ref_key = heuristics[0].key
    ref_by_id = {r.case_id: r for r in records_by_key[ref_key]}
    assert len(ref_by_id) == n_total, f"Oczekiwano {n_total} wyników dla {ref_key}, jest {len(ref_by_id)}."

    for h in heuristics[1:]:
        cur_by_id = {r.case_id: r for r in records_by_key[h.key]}
        assert len(cur_by_id) == n_total
        for cid, ref_rec in ref_by_id.items():
            cur_rec = cur_by_id[cid]
            if cur_rec.lost_person_node != ref_rec.lost_person_node:
                lp_mismatches += 1
            if abs(cur_rec.lkp_arrival_min - ref_rec.lkp_arrival_min) > 1e-9:
                lkp_mismatches += 1

    for rec in ref_by_id.values():
        max_lkp_arr = max(max_lkp_arr, rec.lkp_arrival_min)
        min_lkp_arr = min(min_lkp_arr, rec.lkp_arrival_min)
        assert rec.lkp_arrival_min + tau_min <= sim_until + 1e-9

    assert lp_mismatches == 0, f"Naruszenie CRN: {lp_mismatches} rozbieżnych pozycji zaginionego!"
    assert lkp_mismatches == 0, f"Naruszenie CRN: {lkp_mismatches} rozbieżnych czasów dotarcia do LKP!"

    # Audyt grafu i najkrótszej krawędzi z LKP
    graph = routing.graph
    n_nodes = graph.number_of_nodes()
    n_undir_edges = graph.number_of_edges() // 2
    is_tree = n_undir_edges == n_nodes - 1
    off_path_edges = sum(1 for u, v, d in graph.edges(data=True) if u < v and not d.get("on_path", False))
    node_keys = {k for _, d in graph.nodes(data=True) for k in d}
    missing_attrs = [
        attr for attr in ("is_stream", "near_water", "water_proximity", "forest_density", "is_shelter", "eta_roughness")
        if attr not in node_keys
    ]
    lkp_nodes = [n for n, w in cfg.spatial.search_node_weights.items() if float(w) > 0.0 and n != base_node]
    min_lkp_edge_m = min(
        float(graph[lkp][nb].get("distance_2d", math.inf))
        for lkp in lkp_nodes
        for nb in graph.successors(lkp)
    )

    # Audyt efektywnego POD (wykrywanie saturacji przy 0.99)
    pp = cfg.get_patrol_policy(patrol_profile)
    team_size = max(1, int(pp.search_team_size or pp.min_patrol_size or 3))
    pod_mult_base = 1.30 if team_size >= 3 else (1.15 if team_size == 2 else 1.0)
    sample_state = RescueeState(
        starting_node=lkp_nodes[0],
        current_node=lkp_nodes[0],
        category=LostPersonCategory.HIKER,
        energy=2500.0,
    )
    tactic_pods: Dict[str, float] = {}
    for t_name, pm in (
        ("TrailHasty", 0.90),
        ("Drainage", 1.05),
        ("BayesianPOA", 1.10),
        ("SectorSweep", 1.10),
        ("SectorSweep(visual)", 1.20),
    ):
        _, eff_pod = search_manager.compute_effective_detection_params(
            rescuee_state=sample_state,
            graph=graph,
            weather=routing.weather,
            pod_multiplier=pod_mult_base * pm,
            respect_responsiveness=True,
        )
        tactic_pods[t_name] = eff_pod
    pod_saturated = len({round(v, 4) for v in tactic_pods.values()}) == 1 and next(iter(tactic_pods.values())) >= 0.99

    info = {
        "n_nodes": n_nodes,
        "n_undir_edges": n_undir_edges,
        "is_tree": is_tree,
        "off_path_edges": off_path_edges,
        "missing_node_attrs": missing_attrs,
        "min_lkp_edge_m": min_lkp_edge_m,
        "min_lkp_arr": min_lkp_arr,
        "max_lkp_arr": max_lkp_arr,
        "tactic_pods": tactic_pods,
        "pod_saturated": pod_saturated,
    }

    print("\n[AUDYT POPRAWNOŚCI I ŚRODOWISKA]")
    print(f"  CRN: OK (0/{n_total} rozbieżności pozycji LP, 0/{n_total} rozbieżności czasu dojścia do LKP).")
    print(
        f"  Cenzurowanie przed τ={tau_min:.0f} min: OK (0 przypadków; dojście do LKP = "
        f"{min_lkp_arr:.1f}–{max_lkp_arr:.1f} min, max+τ = {max_lkp_arr + tau_min:.1f} <= {sim_until:.1f} min)."
    )
    print(
        f"  Graf: {n_nodes} węzłów, {n_undir_edges} krawędzi ({'drzewo' if is_tree else 'z cyklami'}), "
        f"pozaszlakowe={off_path_edges}/{n_undir_edges}, min. krawędź z LKP={min_lkp_edge_m:.0f} m."
    )
    if missing_attrs:
        print(f"  [UWAGA] Brakujące atrybuty węzłów w grafie: {', '.join(missing_attrs)}.")
    if pod_saturated:
        print(
            f"  [UWAGA] Saturacja POD: wszystkie taktyki osiągają identyczne POD_eff = 0.99 "
            f"(base_pod={search_manager.config.base_pod}, szyk {team_size}-os. = {pod_mult_base:.2f}x)."
        )
    else:
        print("  Efektywne POD:", {k: round(v, 3) for k, v in tactic_pods.items()})
    return info


def mean_and_t_ci95(values: Sequence[float]) -> Tuple[float, float]:
    """Oblicza średnią arytmetyczną oraz połowę 95% przedziału ufności (rozkład t-Studenta)."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0:
        return math.nan, 0.0
    mean_val = float(np.mean(arr))
    if n == 1:
        return mean_val, 0.0
    sem = float(np.std(arr, ddof=1) / math.sqrt(n))
    return mean_val, float(stats.t.ppf(0.975, df=n - 1) * sem)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Zwraca skorygowane p-wartości metodą Holma-Bonferroniego (kontrola FWER)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        val = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _aggregate_stage_counts(records: Sequence[SearchTrialRecord]) -> Counter[str]:
    total: Counter[str] = Counter()
    for rec in records:
        for stage_name, cnt in rec.stage_decisions:
            total[stage_name] += cnt
    return total


def _format_p(p_val: float) -> str:
    if p_val < 1e-4:
        return "< 0.0001"
    if p_val < 0.001:
        return f"= {p_val:.4f}"
    return f"= {p_val:.3f}"


def compute_paired_vs_reference(
    heuristics: Sequence[HeuristicSpec],
    records_by_key: Dict[str, List[SearchTrialRecord]],
    ref_key: str,
) -> Dict[str, Dict[str, Any]]:
    """Oblicza sparowane statystyki `RMST(h) - RMST(ref)` wraz z poprawką Holma-Bonferroniego."""
    ref_map = {r.case_id: r.rmst_duration_min for r in records_by_key[ref_key]}
    case_ids = sorted(ref_map.keys())
    ref_arr = np.array([ref_map[cid] for cid in case_ids], dtype=float)

    others = [h for h in heuristics if h.key != ref_key]
    raw_entries: List[Tuple[str, Dict[str, Any]]] = []
    for h in others:
        cur_map = {r.case_id: r.rmst_duration_min for r in records_by_key[h.key]}
        cur_arr = np.array([cur_map[cid] for cid in case_ids], dtype=float)
        diff = cur_arr - ref_arr
        d_mean, d_ci = mean_and_t_ci95(diff)
        if np.any(np.abs(diff) > 1e-9):
            _, p_t = stats.ttest_rel(cur_arr, ref_arr)
            _, p_w = stats.wilcoxon(diff)
        else:
            p_t, p_w = 1.0, 1.0
        raw_entries.append(
            (
                h.key,
                {
                    "diff_mean": d_mean,
                    "diff_ci95": d_ci,
                    "p_t": float(p_t),
                    "p_w": float(p_w),
                    "slower": int(np.sum(diff > 1e-9)),
                    "tied": int(np.sum(np.abs(diff) <= 1e-9)),
                    "faster": int(np.sum(diff < -1e-9)),
                },
            )
        )

    p_t_holm = holm_bonferroni([entry["p_t"] for _, entry in raw_entries])
    p_w_holm = holm_bonferroni([entry["p_w"] for _, entry in raw_entries])
    result: Dict[str, Dict[str, Any]] = {}
    for (key, entry), pt_h, pw_h in zip(raw_entries, p_t_holm, p_w_holm):
        entry["p_t_holm"] = pt_h
        entry["p_w_holm"] = pw_h
        result[key] = entry
    return result


def plot_overview(
    heuristics: Sequence[HeuristicSpec],
    records_by_key: Dict[str, List[SearchTrialRecord]],
    paired_vs_poa: Dict[str, Dict[str, Any]],
    output_path: Path,
    n_total: int,
    cases_per_category: int,
    tau_min: float,
    weather_profile: str,
    weighted_lkp: bool,
    mode: str,
) -> Path:
    """Rysuje 4-panelowy (2×2) wykres zbiorczy z dokładnymi metrykami RMST(τ), sparowanym Δ, ECDF i udziałem etapów."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8))
    ax_rmst, ax_diff, ax_ecdf, ax_stages = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    x = np.arange(len(heuristics))
    short_labels = [h.short_label for h in heuristics]
    tau_h = tau_min / 60.0
    tau_h_str = f"{tau_h:.0f} h" if tau_h.is_integer() else f"{tau_h:.1f} h"

    # --- Panel A: RMST(τ) + skuteczność odnalezienia wewnątrz słupka ---
    means: List[float] = []
    cis: List[float] = []
    rates: List[float] = []
    counts: List[int] = []
    for h in heuristics:
        recs = records_by_key[h.key]
        m_val, ci_val = mean_and_t_ci95([r.rmst_duration_min for r in recs])
        cnt = sum(1 for r in recs if r.found_within_tau)
        means.append(m_val)
        cis.append(ci_val)
        counts.append(cnt)
        rates.append(100.0 * cnt / max(n_total, 1))

    bars = ax_rmst.bar(
        x,
        means,
        yerr=cis,
        capsize=5,
        color=[h.color for h in heuristics],
        alpha=0.92,
        edgecolor="#222222",
        linewidth=0.85,
        error_kw={"ecolor": "#222222", "elinewidth": 1.25},
    )
    y_top = max((m + c for m, c in zip(means, cis)), default=100.0) * 1.24
    ax_rmst.set_ylim(0.0, y_top)

    for bar, m_val, ci_val, r_pct, cnt in zip(bars, means, cis, rates, counts):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax_rmst.text(
            cx,
            m_val + ci_val + y_top * 0.022,
            f"{m_val:.1f}\n±{ci_val:.1f} min",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#1a1a1a",
        )
        if m_val >= y_top * 0.16:
            ax_rmst.text(
                cx,
                y_top * 0.04,
                f"{r_pct:.1f}%\n({cnt}/{n_total})",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color="white",
                linespacing=1.18,
            )

    ax_rmst.set_title(
        f"A. Średni ograniczony czas RMST(τ = {tau_min:.0f} min) [min]\n"
        f"(wąsy = 95% CI t-Studenta; w słupku skuteczność w {tau_h_str})",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_rmst.set_ylabel("RMST(τ) od dotarcia do LKP [min]", fontsize=9.6)
    ax_rmst.set_xticks(x)
    ax_rmst.set_xticklabels(short_labels, fontsize=8.7)
    ax_rmst.grid(axis="y", linestyle="--", alpha=0.4)
    ax_rmst.set_axisbelow(True)
    ax_rmst.spines["top"].set_visible(False)
    ax_rmst.spines["right"].set_visible(False)

    # --- Panel B: Sparowana różnica Δ RMST względem Bayesian POA (CRN) ---
    others = [h for h in heuristics if h.key != "bayesian_poa"]
    y_pos = np.arange(len(others))[::-1]
    d_means = [paired_vs_poa[h.key]["diff_mean"] for h in others]
    d_cis = [paired_vs_poa[h.key]["diff_ci95"] for h in others]
    pw_holms = [paired_vs_poa[h.key]["p_w_holm"] for h in others]

    ax_diff.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2, zorder=2)
    ax_diff.barh(
        y_pos,
        d_means,
        xerr=d_cis,
        height=0.56,
        capsize=4.5,
        color=[h.color for h in others],
        alpha=0.90,
        edgecolor="#222222",
        linewidth=0.85,
        error_kw={"ecolor": "#222222", "elinewidth": 1.2},
        zorder=3,
    )
    min_x = min(0.0, min((m - c for m, c in zip(d_means, d_cis)), default=0.0))
    max_x = max(5.0, max((m + c for m, c in zip(d_means, d_cis)), default=10.0))
    span = max(max_x - min_x, 10.0)
    ax_diff.set_xlim(min_x - 0.08 * span, max_x + 0.48 * span)

    for yp, dm, dc, pwh in zip(y_pos, d_means, d_cis, pw_holms):
        sig = " *" if pwh < 0.05 else ""
        text_x = dm + dc + 0.025 * span
        ax_diff.text(
            text_x,
            yp,
            f"{dm:+.1f} ± {dc:.1f} min\np_W(Holm) {_format_p(pwh)}{sig}",
            ha="left",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1a1a1a",
            linespacing=1.22,
        )

    ax_diff.set_yticks(y_pos)
    ax_diff.set_yticklabels([h.short_label for h in others], fontsize=8.8)
    ax_diff.set_xlabel("Δ RMST = RMST(heurystyka) − RMST(Bayesian POA) [min]  (← lepiej | gorzej →)", fontsize=9.2)
    ax_diff.set_title(
        "B. Sparowana różnica CRN względem Bayesian POA\n"
        "(95% sparowane CI t-Studenta; * = Wilcoxon Holm p < 0.05)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_diff.grid(axis="x", linestyle="--", alpha=0.4)
    ax_diff.set_axisbelow(True)
    ax_diff.spines["top"].set_visible(False)
    ax_diff.spines["right"].set_visible(False)

    # --- Panel C: Dokładna krzywa ECDF na [0, τ] ---
    t_grid = np.linspace(0.0, tau_min, int(tau_min) // 2 + 1)
    for h in heuristics:
        durs = np.array(
            [r.search_duration_min for r in records_by_key[h.key] if r.search_duration_min is not None],
            dtype=float,
        )
        cum_pct = np.array([100.0 * float(np.sum(durs <= t)) / n_total for t in t_grid])
        ax_ecdf.plot(
            t_grid,
            cum_pct,
            label=h.label,
            color=h.color,
            linestyle=h.linestyle,
            linewidth=2.3,
            alpha=0.95,
        )

    ax_ecdf.set_xlim(0.0, tau_min)
    ax_ecdf.set_ylim(0.0, 105.0)
    ax_ecdf.set_xticks(np.arange(0.0, tau_min + 1.0, 60.0))
    ax_ecdf.set_xlabel("Czas poszukiwań od dotarcia do LKP [min]", fontsize=9.6)
    ax_ecdf.set_ylabel("Odnalezione do chwili t [%]", fontsize=9.6)
    ax_ecdf.set_title(
        f"C. Dokładna krzywa skumulowanego odnalezienia (ECDF)\n"
        f"(wszystkie N={n_total}, zero cenzurowania przed τ={tau_min:.0f} min)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_ecdf.grid(True, linestyle="--", alpha=0.4)
    ax_ecdf.set_axisbelow(True)
    ax_ecdf.spines["top"].set_visible(False)
    ax_ecdf.spines["right"].set_visible(False)
    ax_ecdf.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=8.1)

    # --- Panel D: Rzeczywisty udział etapów decyzyjnych [%] ---
    bottoms = np.zeros(len(heuristics), dtype=float)
    stage_totals_per_h = [_aggregate_stage_counts(records_by_key[h.key]) for h in heuristics]
    denom_per_h = [max(sum(c.values()), 1) for c in stage_totals_per_h]

    for stage_name in STAGE_ORDER:
        heights = np.array(
            [100.0 * stage_totals_per_h[i].get(stage_name, 0) / denom_per_h[i] for i in range(len(heuristics))],
            dtype=float,
        )
        if np.all(heights <= 0.0):
            continue
        ax_stages.bar(
            x,
            heights,
            bottom=bottoms,
            color=STAGE_COLORS[stage_name],
            edgecolor="white",
            linewidth=1.0,
            alpha=0.93,
            label=STAGE_LABELS_PL[stage_name],
        )
        for idx, (b_val, h_val) in enumerate(zip(bottoms, heights)):
            if h_val >= 8.5:
                ax_stages.text(
                    x[idx],
                    b_val + h_val / 2.0,
                    f"{h_val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color="white",
                )
        bottoms += heights

    ax_stages.set_ylim(0.0, 119.0)
    ax_stages.set_yticks([0, 20, 40, 60, 80, 100])
    ax_stages.set_xticks(x)
    ax_stages.set_xticklabels(short_labels, fontsize=8.7)
    ax_stages.set_ylabel("Udział decyzji wyboru węzła [%]", fontsize=9.6)
    ax_stages.set_title(
        "D. Faktyczny udział etapów decyzyjnych (własna vs fallback POA)\n"
        "(zmierzony przez InstrumentedTacticPipeline dla każdego wyboru węzła)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_stages.grid(axis="y", linestyle="--", alpha=0.35)
    ax_stages.set_axisbelow(True)
    ax_stages.spines["top"].set_visible(False)
    ax_stages.spines["right"].set_visible(False)
    ax_stages.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=4,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.6,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    mode_desc = "wyrównane kwartyle ISRID + fallback POA" if mode == "matched-isrid" else "czyste taktyki bez fallbacku POA"
    lkp_desc = "ważone LKP" if weighted_lkp else "równomierne LKP (6 węzłów)"
    fig.suptitle(
        "Porównanie heurystyk poszukiwawczych WiSAR — symulacja DES/ABM (GOPR Gorce)",
        fontsize=14.0,
        fontweight="bold",
        y=0.978,
    )
    fig.text(
        0.5,
        0.938,
        f"Monte Carlo CRN: N={n_total} akcji SEARCH / heurystykę ({cases_per_category}/kategorię ISRID) | "
        f"tryb: {mode_desc} | patrol 3-os. STP bez quadów (Schronisko Turbacz) | pogoda: {weather_profile} | {lkp_desc}",
        ha="center",
        va="top",
        fontsize=9.1,
        color="#333333",
    )
    fig.text(
        0.5,
        0.011,
        "Graf domyślny 12-węzłowy (drzewo bez rzek/lasu; brak data/graphs/gorce_terrain_grid.pkl). "
        "Dla 3-os. patrolu STP w lecie POD_eff ulega saturacji do 0.99 dla wszystkich taktyk (różnice wynikają z trasowania i podmian zmian — shift handover).",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color="#555555",
        style="italic",
    )

    fig.tight_layout(rect=(0.0, 0.032, 1.0, 0.915), h_pad=2.8, w_pad=2.4)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_by_category_heatmap(
    heuristics: Sequence[HeuristicSpec],
    records_by_key: Dict[str, List[SearchTrialRecord]],
    output_path: Path,
    cases_per_category: int,
    tau_min: float,
    weather_profile: str,
    mode: str,
) -> Path:
    """
    Rysuje mapę ciepła `RMST(τ)` dla par `(Heurystyka × Kategoria ISRID)` z jawnym podaniem
    mediany, skuteczności w `τ` oraz faktycznego udziału kroków `Bayesian POA` w danej komórce.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(heuristics)
    n_cols = len(ISRID_CATEGORIES)

    rmst_matrix = np.zeros((n_rows, n_cols), dtype=float)
    median_matrix = np.zeros((n_rows, n_cols), dtype=float)
    rate_matrix = np.zeros((n_rows, n_cols), dtype=float)
    poa_share_matrix = np.zeros((n_rows, n_cols), dtype=float)

    for r_idx, h in enumerate(heuristics):
        for c_idx, cat in enumerate(ISRID_CATEGORIES):
            subset = [rec for rec in records_by_key[h.key] if rec.category == cat]
            rmsts = [rec.rmst_duration_min for rec in subset]
            found_cnt = sum(1 for rec in subset if rec.found_within_tau)
            stages = _aggregate_stage_counts(subset)
            tot_steps = sum(stages.values())
            rmst_matrix[r_idx, c_idx] = float(np.mean(rmsts))
            median_matrix[r_idx, c_idx] = float(np.median(rmsts))
            rate_matrix[r_idx, c_idx] = 100.0 * found_cnt / max(len(subset), 1)
            poa_share_matrix[r_idx, c_idx] = 100.0 * stages.get("BayesianPOASearch", 0) / max(tot_steps, 1)

    fig, ax = plt.subplots(figsize=(14.0, 6.2))
    vmin = float(np.nanmin(rmst_matrix))
    vmax = float(np.nanmax(rmst_matrix))
    im = ax.imshow(rmst_matrix, cmap=plt.get_cmap("YlOrRd"), aspect="auto", vmin=vmin, vmax=vmax)

    best_vals = np.nanmin(rmst_matrix, axis=0)
    midpoint = vmin + 0.56 * (vmax - vmin)

    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            val = rmst_matrix[r_idx, c_idx]
            med = median_matrix[r_idx, c_idx]
            rate = rate_matrix[r_idx, c_idx]
            poa_pct = poa_share_matrix[r_idx, c_idx]
            is_best = abs(val - float(best_vals[c_idx])) <= TIE_TOLERANCE_MIN

            text_color = "#ffffff" if val >= midpoint else "#1a1a1a"
            star = "★ " if is_best else ""
            cell_text = f"{star}{val:.1f} min\nmed: {med:.0f} | {rate:.0f}%\nPOA: {poa_pct:.0f}%"
            ax.text(
                c_idx,
                r_idx,
                cell_text,
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold" if is_best else "normal",
                color=text_color,
                linespacing=1.28,
            )
            if is_best:
                rect = Rectangle(
                    (c_idx - 0.47, r_idx - 0.46),
                    0.94,
                    0.92,
                    fill=False,
                    edgecolor="#111111" if val < midpoint else "#ffffff",
                    linewidth=2.4,
                    zorder=4,
                )
                ax.add_patch(rect)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([CATEGORY_LABELS_PL[c] for c in ISRID_CATEGORIES], fontsize=9.3, fontweight="bold")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([h.label for h in heuristics], fontsize=9.5, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025)
    cbar.set_label(f"Dokładny RMST(τ = {tau_min:.0f} min) [min] (mniej = lepiej)", fontsize=9.5, labelpad=10)
    cbar.outline.set_edgecolor("#444444")
    cbar.outline.set_linewidth(0.8)

    mode_desc = "wyrównane kwartyle ISRID + fallback POA" if mode == "matched-isrid" else "czyste taktyki bez fallbacku POA"
    fig.suptitle(
        "Wydajność heurystyk poszukiwawczych wg kategorii osoby zaginionej (ISRID)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.48,
        0.916,
        f"RMST(τ={tau_min:.0f} min), mediana, skuteczność oraz udział kroków Bayesian POA | "
        f"n={cases_per_category}/kategorię CRN | {mode_desc} | pogoda: {weather_profile}",
        ha="center",
        va="top",
        fontsize=9.0,
        color="#333333",
    )
    extra_note = (
        "Uwaga: dla DEMENTIA pierścień (300, 800 m) jest mniejszy niż najkrótsza krawędź z LKP (921 m), "
        "dlatego POA = 100% oznacza identyczny przebieg jak Bayesian POA."
        if mode == "matched-isrid"
        else "Tryb ablacji: pojedyncze taktyki działają bez fallbacku Bayesian POA (promień 20 km)."
    )
    fig.text(
        0.48,
        0.014,
        f"★ i ramka oznaczają najniższy wynik RMST(τ) w kategorii (ex aequo do ±{TIE_TOLERANCE_MIN:.2f} min). "
        f"{extra_note}",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color="#555555",
        style="italic",
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.88))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def print_summary_tables(
    heuristics: Sequence[HeuristicSpec],
    records_by_key: Dict[str, List[SearchTrialRecord]],
    paired_vs_poa: Dict[str, Dict[str, Any]],
    n_total: int,
    tau_min: float,
) -> None:
    """Wypisuje czytelne tabele wyników głównych, udziału fallbacku oraz testów sparowanych CRN."""
    header = (
        f"{'Heurystyka':<31} | {'Odnalezione':>15} | {f'RMST({tau_min:.0f}) śr±CI':>17} | "
        f"{'Med [m]':>7} | {'POA %':>6} | {'Zmiany':>6} | {'Węzły':>5}"
    )
    print("\n" + header)
    print("-" * len(header))
    for h in heuristics:
        recs = records_by_key[h.key]
        found_cnt = sum(1 for r in recs if r.found_within_tau)
        rmsts = [r.rmst_duration_min for r in recs]
        m_val, ci_val = mean_and_t_ci95(rmsts)
        med = float(np.median(rmsts))
        stages = _aggregate_stage_counts(recs)
        poa_pct = 100.0 * stages.get("BayesianPOASearch", 0) / max(sum(stages.values()), 1)
        shifts = sum(max(0, r.patrol_shifts - 1) for r in recs)
        nodes = float(np.mean([r.visited_nodes_count for r in recs]))
        rate = 100.0 * found_cnt / max(n_total, 1)
        print(
            f"{h.label:<31} | {found_cnt:>3}/{n_total:<3} ({rate:4.1f}%) | "
            f"{m_val:6.1f} ± {ci_val:5.1f}    | {med:7.1f} | {poa_pct:5.1f}% | {shifts:6d} | {nodes:5.2f}"
        )

    print("\n[TESTY SPAROWANE CRN: RMST(heurystyka) − RMST(Bayesian POA)]")
    for h in heuristics:
        if h.key not in paired_vs_poa:
            continue
        st = paired_vs_poa[h.key]
        print(
            f"  {h.label:<31}: Δ = {st['diff_mean']:+6.2f} ± {st['diff_ci95']:5.2f} min | "
            f"t p={st['p_t']:.4g} (Holm {st['p_t_holm']:.4g}) | "
            f"Wilcoxon p={st['p_w']:.4g} (Holm {st['p_w_holm']:.4g}) | "
            f"wolniej/remis/szybciej = {st['slower']}/{st['tied']}/{st['faster']}"
        )

    if any(h.key == "isrid_adaptive" for h in heuristics):
        paired_vs_isrid = compute_paired_vs_reference(heuristics, records_by_key, ref_key="isrid_adaptive")
        print("\n[TESTY SPAROWANE CRN: RMST(heurystyka) − RMST(ISRID adaptacyjna)]")
        for h in heuristics:
            if h.key not in paired_vs_isrid:
                continue
            st = paired_vs_isrid[h.key]
            print(
                f"  {h.label:<29}: Δ = {st['diff_mean']:+6.2f} ± {st['diff_ci95']:5.2f} min | "
                f"Wilcoxon p={st['p_w']:.4g} (Holm {st['p_w_holm']:.4g}) | "
                f"wolniej/remis/szybciej = {st['slower']}/{st['tied']}/{st['faster']}"
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Porównanie heurystyk poszukiwawczych WiSAR w symulacji DES/ABM GOPR (CRN)."
    )
    parser.add_argument(
        "--mode",
        choices=("matched-isrid", "pure"),
        default="matched-isrid",
        help="Tryb porównania: 'matched-isrid' (wyrównane kwartyle ISRID + POA) lub 'pure' (bez fallbacku POA).",
    )
    parser.add_argument(
        "--cases-per-category",
        type=int,
        default=DEFAULT_CASES_PER_CATEGORY,
        help=f"Liczba sparowanych akcji SEARCH na każdą z 6 kategorii ISRID (domyślnie: {DEFAULT_CASES_PER_CATEGORY}).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=DEFAULT_TAU_MIN,
        help=f"Stały wspólny horyzont aktywnych poszukiwań od LKP [min] dla RMST i ECDF (domyślnie: {DEFAULT_TAU_MIN}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Ziarno generatora losowego dla scenariuszy CRN (domyślnie: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--weather",
        type=str,
        default=DEFAULT_WEATHER_PROFILE,
        help=f"Nazwa profilu pogody z config/simulation_config.json (domyślnie: {DEFAULT_WEATHER_PROFILE}).",
    )
    parser.add_argument(
        "--weighted-lkp",
        action="store_true",
        help="Losuj LKP wg wag `search_node_weights` zamiast równomiernie po 6 węzłach SEARCH.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Katalog zapisu wykresów PNG (domyślnie: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Pomiń generowanie plików PNG (wypisz wyłącznie tabele i audyt poprawności).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.cases_per_category < 2:
        raise ValueError("--cases-per-category musi wynosić co najmniej 2.")
    if args.tau < 60.0:
        raise ValueError("--tau musi wynosić co najmniej 60 min.")

    cfg = SimulationConfig.load_default()
    weather = cfg.get_weather(args.weather)
    routing = GorceTrailRoutingService(default_weather=weather)
    search_manager = cfg.build_search_manager()
    catalog = cfg.load_base_catalog()

    lkp_nodes, _ = _extract_search_lkp_pool(cfg, base_node=DEFAULT_BASE_NODE, weighted=False)
    max_est_transit = max(
        float(routing.get_travel_time(DEFAULT_BASE_NODE, lkp, speed_factor=cfg.staffing.professional_speed_factor))
        for lkp in lkp_nodes
    )
    sim_until = float(args.tau) + max(DEFAULT_TRANSIT_BUFFER_MIN, math.ceil(max_est_transit * 2.0))

    heuristics = build_heuristics(mode=args.mode)
    cases = generate_paired_cases(
        cfg=cfg,
        cases_per_category=args.cases_per_category,
        seed=args.seed,
        base_node=DEFAULT_BASE_NODE,
        weighted_lkp=args.weighted_lkp,
    )
    n_total = len(cases)

    print(
        f"Uruchamianie eksperymentu CRN [{args.mode}]: {len(heuristics)} heurystyk × {n_total} scenariuszy SEARCH "
        f"({args.cases_per_category}/kategorię ISRID, pogoda='{args.weather}', τ={args.tau:.0f} min, "
        f"sim_until={sim_until:.0f} min)..."
    )

    records_by_key: Dict[str, List[SearchTrialRecord]] = {h.key: [] for h in heuristics}
    for h in heuristics:
        for case in cases:
            records_by_key[h.key].append(
                run_single_trial(
                    heuristic=h,
                    case=case,
                    cfg=cfg,
                    routing=routing,
                    search_manager=search_manager,
                    catalog=catalog,
                    base_node=DEFAULT_BASE_NODE,
                    patrol_profile=DEFAULT_PATROL_PROFILE,
                    tau_min=float(args.tau),
                    sim_until=sim_until,
                )
            )

    verify_experiment_integrity(
        heuristics=heuristics,
        records_by_key=records_by_key,
        n_total=n_total,
        tau_min=float(args.tau),
        sim_until=sim_until,
        routing=routing,
        search_manager=search_manager,
        cfg=cfg,
        base_node=DEFAULT_BASE_NODE,
        patrol_profile=DEFAULT_PATROL_PROFILE,
    )
    paired_vs_poa = compute_paired_vs_reference(heuristics, records_by_key, ref_key="bayesian_poa")
    print_summary_tables(
        heuristics=heuristics,
        records_by_key=records_by_key,
        paired_vs_poa=paired_vs_poa,
        n_total=n_total,
        tau_min=float(args.tau),
    )

    if not args.no_plots:
        suffix = "" if args.mode == "matched-isrid" else f"_{args.mode}"
        overview_path = plot_overview(
            heuristics=heuristics,
            records_by_key=records_by_key,
            paired_vs_poa=paired_vs_poa,
            output_path=args.output_dir / f"search_heuristics_overview{suffix}.png",
            n_total=n_total,
            cases_per_category=args.cases_per_category,
            tau_min=float(args.tau),
            weather_profile=args.weather,
            weighted_lkp=args.weighted_lkp,
            mode=args.mode,
        )
        heatmap_path = plot_by_category_heatmap(
            heuristics=heuristics,
            records_by_key=records_by_key,
            output_path=args.output_dir / f"search_heuristics_by_category{suffix}.png",
            cases_per_category=args.cases_per_category,
            tau_min=float(args.tau),
            weather_profile=args.weather,
            mode=args.mode,
        )
        print(f"\nZapisano wykresy:\n- {overview_path}\n- {heatmap_path}")


if __name__ == "__main__":
    main()
