"""
Interfejs linii poleceń (CLI) dla optymalizatora lokalizacji i obsady baz ratunkowych GOPR.

Przykłady użycia:
    # Szybki przebieg testowy na lekkim grafie 12 węzłów:
    python experiments/run_optimization.py --light-graph --iterations 40 --train-replications 3 --incidents 25

    # Pełna optymalizacja na dużym grafie DEM .pkl i zapis wyniku do results/optimized_bases.json:
    python experiments/run_optimization.py --iterations 120 --train-replications 4 --incidents 40 --output-json results/optimized_bases.json

    # Równoważne uruchomienie jako moduł Pythona:
    python -m src.optimization --light-graph --iterations 40
"""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from src.core.config import SimulationConfig
from src.optimization.base_optimizer import SimulatedAnnealingOptimizer
from src.optimization.models import OptimizationResult, SAConfig
from src.optimization.reporting import OptimizationExporter


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OPTIMIZATION_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "output" / "optimization"


def parse_optimization_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optymalizacja lokalizacji i obsady baz GOPR metodą Symulowanego Wyżarzania (SA)."
    )

    # 1. Konfiguracja środowiska i grafu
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
        "--weather-profile",
        type=str,
        default=None,
        help="Profil pogodowy z simulation_config.json (np. default, summer, winter).",
    )
    parser.add_argument(
        "--patrol-profile",
        type=str,
        default=None,
        help="Profil patroli z simulation_config.json (np. gopr_standard, gopr_pairs, gopr_standard_quads).",
    )
    parser.add_argument(
        "--fixed-cost-weight",
        type=float,
        default=0.0,
        help="Opcjonalna waga kosztu stałego otwartych baz dodawana do funkcji celu J (domyślnie: 0.0).",
    )

    # 2. Hiperparametry Symulowanego Wyżarzania i CRN
    parser.add_argument(
        "--iterations",
        type=int,
        default=120,
        help="Liczba iteracji Symulowanego Wyżarzania (domyślnie: 120).",
    )
    parser.add_argument(
        "--initial-temp",
        type=float,
        default=15.0,
        help="Temperatura początkowa T_0 (domyślnie: 15.0).",
    )
    parser.add_argument(
        "--final-temp",
        type=float,
        default=0.30,
        help="Temperatura końcowa T_end (domyślnie: 0.30).",
    )
    parser.add_argument(
        "--stagnation-limit",
        type=int,
        default=25,
        help="Liczba kroków bez poprawy best_J powodująca powrót kursora do najlepszego stanu (0 = wyłącz).",
    )
    parser.add_argument(
        "--start-mode",
        type=str,
        default="warm_random",
        choices=["warm_random", "random", "status_quo"],
        help="Sposób wyboru rozwiązania początkowego SA (domyślnie: warm_random).",
    )
    parser.add_argument(
        "--initial-candidates",
        type=int,
        default=3,
        help="Liczba losowych kandydatów ocenianych na starcie w trybie warm_random (domyślnie: 3).",
    )
    parser.add_argument(
        "--train-replications",
        type=int,
        default=4,
        help="Liczba replikacji treningowych Common Random Numbers (domyślnie: 4).",
    )
    parser.add_argument(
        "--incidents",
        type=int,
        default=40,
        help="Liczba wypadków na jedną replikację treningową (domyślnie: 40).",
    )
    parser.add_argument(
        "--train-seed",
        type=int,
        default=1000,
        help="Bazowe ziarno losowości zbioru treningowego CRN (domyślnie: 1000, rozłączne z seed=42 w experiments).",
    )
    parser.add_argument(
        "--optimizer-seed",
        type=int,
        default=2026,
        help="Ziarno generatora losowego dla kroków optymalizatora SA (domyślnie: 2026).",
    )
    parser.add_argument(
        "--peak-mean",
        type=float,
        default=None,
        help="Opcjonalne nadpisanie średniego odstępu między wypadkami w szczycie [min].",
    )
    parser.add_argument(
        "--off-peak-mean",
        type=float,
        default=None,
        help="Opcjonalne nadpisanie średniego odstępu między wypadkami poza szczytem [min].",
    )

    # 3. Opcjonalne nadpisanie budżetu zasobów
    parser.add_argument(
        "--min-bases",
        type=int,
        default=2,
        help="Minimalna liczba aktywnych baz (domyślnie: 2).",
    )
    parser.add_argument(
        "--max-bases",
        type=int,
        default=None,
        help="Opcjonalne nadpisanie maksymalnej liczby aktywnych baz P_max (domyślnie z simulation_config.json).",
    )
    parser.add_argument(
        "--professionals",
        type=int,
        default=None,
        help="Opcjonalne nadpisanie budżetu ratowników zawodowych.",
    )
    parser.add_argument(
        "--volunteers",
        type=int,
        default=None,
        help="Opcjonalne nadpisanie budżetu ratowników ochotników.",
    )
    parser.add_argument(
        "--quads",
        type=int,
        default=None,
        help="Opcjonalne nadpisanie budżetu quadów ATV.",
    )

    # 4. Zapis wyników i sterowanie wyjściem
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OPTIMIZATION_OUTPUT_DIR),
        help="Katalog wyjściowy na optimized_bases.json, convergence_history.csv i convergence.png.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Opcjonalna jawna ścieżka zapisu pliku JSON z najlepszą alokacją (np. results/optimized_bases.json).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        default=False,
        help="Pomija generowanie wykresu PNG (zapisuje wyłącznie JSON i CSV).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Wycisza logi pośrednich iteracji SA (wypisuje tylko podsumowanie końcowe).",
    )

    return parser.parse_args(argv)


def run_optimization_cli(argv: Optional[Sequence[str]] = None) -> OptimizationResult:
    """Buduje konfigurację z argumentów CLI, uruchamia SA i zapisuje artefakty."""
    args = parse_optimization_args(argv)
    cfg = SimulationConfig.from_json(args.config) if args.config else SimulationConfig.load_default()

    sa_cfg = SAConfig(
        iterations=args.iterations,
        initial_temp=args.initial_temp,
        final_temp=args.final_temp,
        train_replications=args.train_replications,
        num_incidents=args.incidents,
        train_base_seed=args.train_seed,
        optimizer_seed=args.optimizer_seed,
        stagnation_limit=args.stagnation_limit,
        min_active_bases=args.min_bases,
        max_active_bases=args.max_bases,
        professionals_budget=args.professionals,
        volunteers_budget=args.volunteers,
        quads_budget=args.quads,
        weather_profile=args.weather_profile,
        patrol_profile=args.patrol_profile,
        fixed_cost_weight=args.fixed_cost_weight,
        start_mode=args.start_mode,
        initial_random_candidates=args.initial_candidates,
        peak_mean_min=args.peak_mean,
        off_peak_mean_min=args.off_peak_mean,
    )

    optimizer = SimulatedAnnealingOptimizer(
        config=cfg,
        sa_config=sa_cfg,
        use_light_graph=args.light_graph,
        graph_pkl=args.graph_pkl,
        verbose=not args.quiet,
    )
    result = optimizer.optimize()

    print("\n" + OptimizationExporter.format_console_summary(result, catalog=optimizer.catalog))

    saved_paths = OptimizationExporter.save_artifacts(
        result=result,
        output_dir=args.output_dir,
        output_json=args.output_json,
        generate_plot=not args.no_plot,
    )

    print(f"[ZAPISANO] JSON (alokacja): {saved_paths['json']}")
    print(f"[ZAPISANO] CSV  (historia): {saved_paths['csv']}")
    if "png" in saved_paths:
        print(f"[ZAPISANO] PNG  (wykres):   {saved_paths['png']}")

    light_flag = " --light-graph" if args.light_graph else ""
    print(
        "\n[WALIDACJA MONTE CARLO] Aby porównać wynik ze Status Quo i losowymi bazami uruchom:\n"
        f"    python experiments/run_experiments.py --experiments bases{light_flag} "
        f"--optimized-bases \"{saved_paths['json']}\""
    )

    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    run_optimization_cli(argv)


if __name__ == "__main__":
    main()
