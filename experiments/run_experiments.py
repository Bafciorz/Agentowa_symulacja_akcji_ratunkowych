#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Główny skrypt kampanii eksperymentalnej Monte Carlo GOPR (DES + ABM).

Realizuje 4 porównania badawcze (z PLAN_DOMKNIECIA_2_TYGODNIE.md + moduł quadów „Park & Hike”):
1. `bases`: Status Quo GOPR vs Losowe bazy (w tym samym budżecie) vs Bazy zoptymalizowane (opcjonalny JSON Tomka).
2. `bhp`: Wpływ zasady BHP chodzenia w patrolach (`solo_legacy` vs `gopr_pairs` vs `gopr_standard`).
3. `weather`: Warunki letnie vs zimowe (`summer`, `summer_rain`, `winter`, `winter_blizzard`).
4. `quads`: Pieszo (`gopr_standard`) vs Quady ATV „Park & Hike” (`gopr_standard_quads`) w lecie i zimie.

Przykłady uruchomienia:
    # Szybki test na lekkim grafie (3 replikacje po 15 wypadków):
    python experiments/run_experiments.py --light-graph --replications 3 --incidents 15

    # Pełna kampania na dużym grafie .pkl z wynikiem optymalizatora Tomka:
    python experiments/run_experiments.py --replications 30 --incidents 50 --optimized-bases results/optimized_bases.json
"""

import argparse
from pathlib import Path
import sys
from typing import List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx

from experiments.framework import (
    DefaultFitnessEvaluator,
    ExperimentResult,
    ExperimentScenario,
    ExperimentVariant,
    FitnessFunction,
    JsonAllocationProvider,
    MetricSpec,
    MonteCarloRunner,
    RandomBudgetAllocationProvider,
    StaticAllocationProvider,
)
from experiments.reporting import ExperimentExporter, ExperimentPlotter
from src.core.base import RescueBaseCatalog
from src.core.config import SimulationConfig
from src.routing.gorce_trails_network import GorceTrailRoutingService
from src.routing.rescuer.terrain_routing import TerrainRoutingService
from src.routing.routing_interface import AbstractRoutingService


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "output"
DEFAULT_EXPERIMENT_REPLAYS_DIR = PROJECT_ROOT / "data" / "replays" / "experiments"


# ==============================================================================
# FABRYKI 3 DOMYŚLNYCH SCENARIUSZY BADAWCZYCH
# ==============================================================================

def build_bases_scenario(
    catalog: RescueBaseCatalog,
    config: SimulationConfig,
    optimized_bases_path: Optional[Union[str, Path]] = None,
    patrol_profile: Optional[str] = None,
    weather_profile: Optional[str] = None,
) -> ExperimentScenario:
    """Eksperyment 1: Status Quo GOPR vs Losowe bazy vs Bazy zoptymalizowane (ten sam budżet)."""
    active_patrol = patrol_profile or config.default_patrol_profile
    active_weather = weather_profile or config.default_weather_profile

    status_quo = config.build_status_quo_bases(catalog=catalog)
    variants: List[ExperimentVariant] = [
        ExperimentVariant(
            name="Status Quo GOPR",
            allocation_provider=StaticAllocationProvider(status_quo),
            weather_profile=active_weather,
            patrol_profile=active_patrol,
            description="Obecne 4 stacje GOPR (Turbacz, Stare Wierchy, Kowaniec, Rabka).",
        ),
        ExperimentVariant(
            name="Losowe bazy (budżet)",
            allocation_provider=RandomBudgetAllocationProvider(catalog=catalog, config=config),
            weather_profile=active_weather,
            patrol_profile=active_patrol,
            description="Losowy dopuszczalny podzbiór z 14 kandydatów przy identycznym budżecie.",
        ),
    ]

    if optimized_bases_path is not None:
        opt_path = Path(optimized_bases_path)
        if not opt_path.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku z bazami zoptymalizowanymi: {opt_path}")
        variants.append(
            ExperimentVariant(
                name="Bazy zoptymalizowane",
                allocation_provider=JsonAllocationProvider(
                    filepath=opt_path,
                    catalog=catalog,
                    config=config,
                    validate_budget=True,
                ),
                weather_profile=active_weather,
                patrol_profile=active_patrol,
                description=f"Konfiguracja znaleziona przez optymalizator ({opt_path.name}).",
            )
        )

    return ExperimentScenario(
        scenario_id="exp1_bases_comparison",
        title="Eksperyment 1: Lokalizacja i obsada baz GOPR",
        description="Porównanie układu Status Quo, losowej alokacji w budżecie oraz baz zoptymalizowanych.",
        variants=variants,
        plot_filename="exp1_bases_comparison.png",
        plot_metrics=("mean_response_time", "p95_critical_response_time", "fitness_J"),
    )


def build_bhp_scenario(
    catalog: RescueBaseCatalog,
    config: SimulationConfig,
    weather_profile: str = "summer",
) -> ExperimentScenario:
    """Eksperyment 2: Wpływ zasady BHP chodzenia w patrolach (solo vs dwójki vs GOPR Standard)."""
    status_quo_provider = StaticAllocationProvider(config.build_status_quo_bases(catalog=catalog))

    profile_labels = [
        ("solo_legacy", "Solo (min=1, legacy)", "Wyjścia jednoosobowe (punkt odniesienia bez reguły BHP)."),
        ("gopr_pairs", "Dwójki BHP (min=2)", "Zakaz wyjść solo; wszystkie akcje min. w dwójce ratowniczej."),
        ("gopr_standard", "GOPR Standard (2/3/4)", "Dwójki BHP + Szybka Trójka STP (3 os.) + nosze (4 os.)."),
    ]

    variants: List[ExperimentVariant] = []
    for key, label, desc in profile_labels:
        if key in config.patrol_profiles:
            variants.append(
                ExperimentVariant(
                    name=label,
                    allocation_provider=status_quo_provider,
                    weather_profile=weather_profile if weather_profile in config.weather_profiles else config.default_weather_profile,
                    patrol_profile=key,
                    description=desc,
                )
            )

    return ExperimentScenario(
        scenario_id="exp2_patrol_policy_bhp",
        title="Eksperyment 2: Wpływ zasady BHP patroli ratowniczych",
        description="Wpływ minimalnej liczebności patrolu (solo vs dwójki vs STP/nosze) na czasy reakcji i kolejkę.",
        variants=variants,
        plot_filename="exp2_patrol_policy_bhp.png",
        plot_metrics=("mean_response_time", "p95_critical_response_time", "fitness_J"),
    )


def build_weather_scenario(
    catalog: RescueBaseCatalog,
    config: SimulationConfig,
    patrol_profile: Optional[str] = None,
) -> ExperimentScenario:
    """Eksperyment 3: Warunki letnie vs deszczowe vs zimowe vs zamieć."""
    active_patrol = patrol_profile or config.default_patrol_profile
    status_quo_provider = StaticAllocationProvider(config.build_status_quo_bases(catalog=catalog))

    weather_labels = [
        ("summer", "Lato (suche)", "Warunki letnie optymalne (env_modifier = 1.00)."),
        ("summer_rain", "Lato (ulewa)", "Intensywny deszcz i silny wiatr."),
        ("winter", "Zima (śnieg 25 cm)", "Pokrywa śnieżna 25 cm i wiatr 45 km/h."),
        ("winter_blizzard", "Zima (zamieć)", "Głęboki śnieg 40 cm, wichura 75 km/h, mgła 30 m."),
    ]

    variants: List[ExperimentVariant] = []
    for key, label, desc in weather_labels:
        if key in config.weather_profiles:
            variants.append(
                ExperimentVariant(
                    name=label,
                    allocation_provider=status_quo_provider,
                    weather_profile=key,
                    patrol_profile=active_patrol,
                    description=desc,
                )
            )

    return ExperimentScenario(
        scenario_id="exp3_weather_impact",
        title="Eksperyment 3: Wpływ warunków pogodowych (Lato vs Zima)",
        description="Porównanie czasu reakcji i funkcji celu J dla letnich i zimowych profili pogodowych.",
        variants=variants,
        plot_filename="exp3_weather_impact.png",
        plot_metrics=("mean_response_time", "p95_critical_response_time", "fitness_J"),
    )


def build_quads_scenario(
    catalog: RescueBaseCatalog,
    config: SimulationConfig,
) -> ExperimentScenario:
    """
    Eksperyment 4: Wpływ quadów ATV („Park & Hike”, quad_capacity=2) względem modelu pieszego
    w warunkach letnich i zimowych dla układu baz Status Quo.
    """
    foot_provider = StaticAllocationProvider(config.build_status_quo_bases(catalog=catalog))
    quads_provider = StaticAllocationProvider(config.build_status_quo_quads_bases(catalog=catalog))

    foot_profile = "gopr_standard" if "gopr_standard" in config.patrol_profiles else config.default_patrol_profile
    quads_profile = (
        "gopr_standard_quads"
        if "gopr_standard_quads" in config.patrol_profiles
        else foot_profile
    )

    summer_key = "summer" if "summer" in config.weather_profiles else config.default_weather_profile
    winter_key = "winter" if "winter" in config.weather_profiles else config.default_weather_profile

    variants: List[ExperimentVariant] = [
        ExperimentVariant(
            name="Pieszo (Lato)",
            allocation_provider=foot_provider,
            weather_profile=summer_key,
            patrol_profile=foot_profile,
            description="Status Quo bez quadów w warunkach letnich.",
        ),
        ExperimentVariant(
            name="Quady Park&Hike (Lato)",
            allocation_provider=quads_provider,
            weather_profile=summer_key,
            patrol_profile=quads_profile,
            description="Status Quo z quadami ATV (Park & Hike, 2 os./quad) w lecie.",
        ),
        ExperimentVariant(
            name="Pieszo (Zima)",
            allocation_provider=foot_provider,
            weather_profile=winter_key,
            patrol_profile=foot_profile,
            description="Status Quo bez quadów w warunkach zimowych (śnieg 25 cm).",
        ),
        ExperimentVariant(
            name="Quady Park&Hike (Zima)",
            allocation_provider=quads_provider,
            weather_profile=winter_key,
            patrol_profile=quads_profile,
            description="Status Quo z quadami ATV (Park & Hike, 2 os./quad) w zimie.",
        ),
    ]

    return ExperimentScenario(
        scenario_id="exp4_quads_park_and_hike",
        title="Eksperyment 4: Wpływ quadów ATV (Park & Hike) — Lato vs Zima",
        description="Porównanie modelu pieszego i dwuetapowego dojazdu quadem (Park & Hike) w lecie i zimie.",
        variants=variants,
        plot_filename="exp4_quads_park_and_hike.png",
        plot_metrics=("mean_response_time", "p95_critical_response_time", "fitness_J"),
    )


# ==============================================================================
# GŁÓWNY ORKIESTRATOR KAMPANII (API PYTHONA + CLI)
# ==============================================================================

def _resolve_routing_and_graph(
    config: SimulationConfig,
    catalog: RescueBaseCatalog,
    use_light_graph: bool = False,
    graph_pkl: Optional[Union[str, Path]] = None,
    routing_service: Optional[AbstractRoutingService] = None,
    graph: Optional[nx.DiGraph] = None,
) -> Tuple[AbstractRoutingService, Optional[nx.DiGraph]]:
    """Ładuje raz wybrany serwis trasowania (DEM .pkl lub lekki graf 12 węzłów) i przypina katalog baz."""
    if routing_service is not None:
        r_graph = getattr(routing_service, "graph", None)
        if r_graph is not None:
            catalog.snap_all_to_graph(r_graph)
        effective_graph = graph if graph is not None else (
            r_graph if isinstance(routing_service, TerrainRoutingService) else None
        )
        return routing_service, effective_graph

    if not use_light_graph:
        pkl_path = Path(graph_pkl) if graph_pkl is not None else config.paths.terrain_graph_pkl_path
        if pkl_path.exists():
            print(f"[INFO] Ładowanie dużego grafu DEM z pliku: {pkl_path}")
            routing = TerrainRoutingService(pkl_path, default_weather=config.get_weather())
            catalog.snap_all_to_graph(routing.graph)
            return routing, routing.graph
        print(
            f"[INFO] Nie znaleziono pliku grafu DEM '{pkl_path}' — używam lekkiego grafu 12 szlaków Gorców.\n"
            f"       (Aby zbudować pełny graf DEM 100 m uruchom: python data/mappers/build_terrain_graph.py --no-graphml)"
        )

    routing = GorceTrailRoutingService(default_weather=config.get_weather())
    catalog.snap_all_to_graph(routing.graph)
    return routing, None


def run_experiment_campaign(
    config: Optional[SimulationConfig] = None,
    selected_experiments: Sequence[str] = ("bases", "bhp", "weather", "quads"),
    replications: int = 20,
    num_incidents: Optional[int] = None,
    base_seed: Optional[int] = None,
    use_light_graph: bool = False,
    graph_pkl: Optional[Union[str, Path]] = None,
    optimized_bases_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    generate_plots: bool = True,
    fitness_fn: Optional[FitnessFunction] = None,
    metrics: Optional[Sequence[MetricSpec]] = None,
    routing_service: Optional[AbstractRoutingService] = None,
    graph: Optional[nx.DiGraph] = None,
    custom_scenarios: Optional[Sequence[ExperimentScenario]] = None,
    peak_mean: Optional[float] = None,
    off_peak_mean: Optional[float] = None,
    verbose: bool = False,
    show_progress: bool = True,
    save_sample_replays: bool = False,
    replays_dir: Optional[Union[str, Path]] = None,
) -> List[ExperimentResult]:
    """
    Programowy punkt wejścia kampanii Monte Carlo.
    Pozwala wstrzyknąć własną funkcję celu (`fitness_fn`), własny zestaw metryk (`metrics`)
    lub dodatkowe scenariusze (`custom_scenarios`).
    """
    cfg = config or SimulationConfig.load_default()
    catalog = cfg.load_base_catalog()

    routing, sampler_graph = _resolve_routing_and_graph(
        config=cfg,
        catalog=catalog,
        use_light_graph=use_light_graph,
        graph_pkl=graph_pkl,
        routing_service=routing_service,
        graph=graph,
    )

    if custom_scenarios is not None:
        scenarios = list(custom_scenarios)
    else:
        scenarios = []
        chosen = [s.strip().lower() for s in selected_experiments]
        if "all" in chosen:
            chosen = ["bases", "bhp", "weather", "quads"]

        if "bases" in chosen:
            if optimized_bases_path is None:
                print(
                    "[INFO] Brak --optimized-bases: Eksperyment 1 porówna Status Quo vs Losowe bazy "
                    "(po dodaniu JSON-a z optymalizatora Tomka pojawi się 3. słupek)."
                )
            scenarios.append(
                build_bases_scenario(
                    catalog=catalog,
                    config=cfg,
                    optimized_bases_path=optimized_bases_path,
                )
            )
        if "bhp" in chosen:
            scenarios.append(build_bhp_scenario(catalog=catalog, config=cfg))
        if "weather" in chosen:
            scenarios.append(build_weather_scenario(catalog=catalog, config=cfg))
        if "quads" in chosen:
            scenarios.append(build_quads_scenario(catalog=catalog, config=cfg))

    runner = MonteCarloRunner(
        config=cfg,
        routing_service=routing,
        graph=sampler_graph,
        fitness_fn=fitness_fn,
        metrics=metrics,
        verbose=verbose,
        show_progress=show_progress,
    )

    results: List[ExperimentResult] = []
    total_scenarios = len(scenarios)
    for scen_idx, scenario in enumerate(scenarios, start=1):
        if show_progress and total_scenarios > 1:
            print(
                f"\n==================== KAMPANIA: SCENARIUSZ {scen_idx}/{total_scenarios} ====================",
                flush=True,
            )
        res = runner.run_scenario(
            scenario=scenario,
            replications=replications,
            num_incidents=num_incidents,
            base_seed=base_seed,
            peak_mean=peak_mean,
            off_peak_mean=off_peak_mean,
            save_sample_replays_dir=(
                (Path(replays_dir) if replays_dir is not None else DEFAULT_EXPERIMENT_REPLAYS_DIR)
                if save_sample_replays
                else None
            ),
            candidate_bases=catalog.all_candidates(),
        )
        results.append(res)
        print(ExperimentExporter.format_console_table(res))

    if output_dir is not None:
        out_path = Path(output_dir)
        json_file = ExperimentExporter.save_json(results, out_path / "summary.json", include_raw=True)
        csv_file = ExperimentExporter.save_csv(results, out_path / "summary.csv")
        print(f"[ZAPISANO] JSON: {json_file}")
        print(f"[ZAPISANO] CSV:  {csv_file}")
        if generate_plots:
            plotter = ExperimentPlotter()
            plot_files = plotter.plot_all(results, out_path)
            for pf in plot_files:
                print(f"[ZAPISANO] PNG:  {pf}")

    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kampania eksperymentalna Monte Carlo dla symulacji akcji ratunkowych GOPR."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Ścieżka do pliku simulation_config.json (domyślnie: config/simulation_config.json).",
    )
    parser.add_argument(
        "--graph-pkl",
        type=str,
        default=None,
        help="Ścieżka do pliku grafu DEM .pkl (domyślnie z simulation_config.json).",
    )
    parser.add_argument(
        "--light-graph",
        action="store_true",
        default=False,
        help="Wymusza użycie lekkiego 12-węzłowego grafu szlaków Gorców (szybkie testy).",
    )
    parser.add_argument(
        "--optimized-bases",
        type=str,
        default=None,
        help="Opcjonalna ścieżka do JSON z optymalnym układem baz z optymalizatora Tomka.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["all"],
        choices=["all", "bases", "bhp", "weather", "quads"],
        help="Lista eksperymentów do uruchomienia (domyślnie: all = bases, bhp, weather, quads).",
    )
    parser.add_argument(
        "--replications",
        type=int,
        default=20,
        help="Liczba replikacji Monte Carlo CRN dla każdego scenariusza (domyślnie: 20).",
    )
    parser.add_argument(
        "--incidents",
        type=int,
        default=None,
        help="Liczba wypadków na replikację (domyślnie z simulation_config.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Bazowe ziarno losowości CRN (domyślnie z simulation_config.json).",
    )
    parser.add_argument(
        "--fixed-cost-weight",
        type=float,
        default=0.0,
        help="Opcjonalna waga kosztu stałego baz dodawana do funkcji celu J (domyślnie: 0.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Katalog wyjściowy na summary.json, summary.csv i wykresy PNG.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        default=False,
        help="Pomija generowanie wykresów PNG (zapisuje tylko JSON i CSV).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Włącza szczegółowe logi przebiegu SimPy (uwaga: dużo tekstu przy wielu replikacjach).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Wycisza bieżące komunikaty postępu replikacji w terminalu.",
    )
    parser.add_argument(
        "--save-sample-replays",
        action="store_true",
        default=False,
        help="Nagrywa pierwszą replikację każdego badanego wariantu do pliku *.replay.json dla odtwarzacza 3D.",
    )
    parser.add_argument(
        "--replays-dir",
        type=str,
        default=str(DEFAULT_EXPERIMENT_REPLAYS_DIR),
        help="Katalog wyjściowy na próbki *.replay.json (domyślnie: data/replays/experiments).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    cfg = SimulationConfig.from_json(args.config) if args.config else SimulationConfig.load_default()
    fitness_fn = DefaultFitnessEvaluator(fixed_cost_weight=args.fixed_cost_weight)

    run_experiment_campaign(
        config=cfg,
        selected_experiments=args.experiments,
        replications=args.replications,
        num_incidents=args.incidents,
        base_seed=args.seed,
        use_light_graph=args.light_graph,
        graph_pkl=args.graph_pkl,
        optimized_bases_path=args.optimized_bases,
        output_dir=args.output_dir,
        generate_plots=not args.no_plots,
        fitness_fn=fitness_fn,
        verbose=args.verbose,
        show_progress=not args.quiet,
        save_sample_replays=args.save_sample_replays,
        replays_dir=args.replays_dir,
    )


if __name__ == "__main__":
    main()
