#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Uruchamianie pojedynczego dyżuru symulacji GOPR bezpośrednio na pełnym grafie terenu
`data/graphs/gorce_terrain_grid.pkl` wraz z automatycznym nagraniem przebiegu `*.replay.json`
pod interaktywny odtwarzacz 3D WebGL (`data/visualizations/gorce_replay_3d.html`).

Uwaga: Oryginalny plik `run_simulation.py` pozostaje nienaruszony dla zachowania pełnej kompatybilności.

Przykłady użycia:
    # 1. Domyślny dyżur na siatce DEM 100 m (Status Quo, 25 wypadków) + zapis *.replay.json:
    python run_terrain_simulation.py

    # 2. Dyżur z quadami ATV (Park & Hike) w zimie i jednoczesnym wygenerowaniem odtwarzacza 3D:
    python run_terrain_simulation.py --bases status_quo_quads --patrol-profile gopr_standard_quads --weather-profile winter --incidents 30 --build-viewer

    # 3. Odtworzenie dyżuru dla baz zoptymalizowanych z pliku JSON i sklejenie pokazowego pliku HTML:
    python run_terrain_simulation.py --bases results/optimized_bases.json --incidents 30 --seed 42 --bundle-html data/visualizations/optimized_demo_3d.html
"""

import argparse
from pathlib import Path
import re
import sys
import time
from typing import List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.framework import JsonAllocationProvider
from src.core.base import RescueBase, RescueBaseCatalog
from src.core.config import SimulationConfig
from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation
from src.routing.rescuer.terrain_routing import TerrainRoutingService
from src.visualization.recorder import SimulationRecorder
from src.visualization.replay_3d_builder import (
    bundle_replay_into_existing_viewer_html,
    export_3d_replay_viewer_html,
)


DEFAULT_REPLAYS_DIR = PROJECT_ROOT / "data" / "replays"
DEFAULT_VIEWER_HTML = PROJECT_ROOT / "data" / "visualizations" / "gorce_replay_3d.html"


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip())
    return cleaned.strip("_").lower() or "run"


def _resolve_bases_allocation(
    bases_spec: str,
    cfg: SimulationConfig,
    catalog: RescueBaseCatalog,
) -> Tuple[List[RescueBase], str]:
    key = bases_spec.strip()
    lower = key.lower()
    if lower == "status_quo":
        return cfg.build_status_quo_bases(catalog=catalog), "Status_Quo"
    if lower in ("status_quo_quads", "quads"):
        return cfg.build_status_quo_quads_bases(catalog=catalog), "Status_Quo_Quads"

    json_path = Path(key)
    if not json_path.is_file():
        candidate_rel = PROJECT_ROOT / key
        if candidate_rel.is_file():
            json_path = candidate_rel
        else:
            raise FileNotFoundError(
                f"Nieznana specyfikacja baz '{bases_spec}'. Podaj 'status_quo', 'status_quo_quads' "
                "lub ścieżkę do pliku JSON (np. results/optimized_bases.json)."
            )

    provider = JsonAllocationProvider(
        filepath=json_path,
        catalog=catalog,
        config=cfg,
        validate_budget=False,
    )
    return list(provider.bases), json_path.stem


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Symulacja dyżuru GOPR na pełnym grafie gorce_terrain_grid.pkl z eksportem *.replay.json (3D WebGL)."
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
        help="Ścieżka do pliku grafu DEM .pkl (domyślnie: data/graphs/gorce_terrain_grid.pkl).",
    )
    parser.add_argument(
        "--bases",
        type=str,
        default="status_quo",
        help="Układ baz: 'status_quo', 'status_quo_quads' lub ścieżka do JSON (np. results/optimized_bases.json).",
    )
    parser.add_argument(
        "--weather-profile",
        type=str,
        default=None,
        help="Profil pogodowy z simulation_config.json (np. default, summer, winter, winter_blizzard).",
    )
    parser.add_argument(
        "--patrol-profile",
        type=str,
        default=None,
        help="Profil patroli z simulation_config.json (np. gopr_standard, gopr_standard_quads, gopr_pairs, solo_legacy).",
    )
    parser.add_argument(
        "--incidents",
        type=int,
        default=25,
        help="Liczba wypadków do wygenerowania na siatce DEM (domyślnie: 25).",
    )
    parser.add_argument(
        "--benchmark-json",
        type=str,
        default=None,
        help="Opcjonalna ścieżka do gotowego zbioru wypadków BenchmarkDataset (.json) zamiast losowania nowego.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno generatora losowego (domyślnie: 42).",
    )
    parser.add_argument(
        "--peak-mean",
        type=float,
        default=None,
        help="Opcjonalne nadpisanie średniego odstępu między zgłoszeniami w szczycie [min].",
    )
    parser.add_argument(
        "--off-peak-mean",
        type=float,
        default=None,
        help="Opcjonalne nadpisanie średniego odstępu poza szczytem [min].",
    )
    parser.add_argument(
        "--output-replay",
        type=str,
        default=None,
        help="Ścieżka zapisu pliku *.replay.json (domyślnie w katalogu data/replays/).",
    )
    parser.add_argument(
        "--build-viewer",
        action="store_true",
        default=False,
        help="Generuje odtwarzacz data/visualizations/gorce_replay_3d.html, jeśli jeszcze nie istnieje.",
    )
    parser.add_argument(
        "--viewer-path",
        type=str,
        default=str(DEFAULT_VIEWER_HTML),
        help="Ścieżka bazowego odtwarzacza 3D HTML (domyślnie: data/visualizations/gorce_replay_3d.html).",
    )
    parser.add_argument(
        "--bundle-html",
        type=str,
        default=None,
        help="Opcjonalna ścieżka do pojedynczego pliku HTML z wbudowaną siatką 3D i nagranym przebiegiem.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Wypisuje szczegółowe logi tekstowe przebiegu SimPy w terminalu.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    cfg = SimulationConfig.from_json(args.config) if args.config else SimulationConfig.load_default()

    pkl_path = Path(args.graph_pkl) if args.graph_pkl else cfg.paths.terrain_graph_pkl_path
    if not pkl_path.is_file():
        raise FileNotFoundError(
            f"Nie znaleziono pełnego grafu terenu: {pkl_path}. "
            "Zbuduj go poleceniem: python data/mappers/build_terrain_graph.py --no-graphml"
        )

    weather_profile = args.weather_profile or cfg.default_weather_profile
    patrol_profile = args.patrol_profile
    if patrol_profile is None:
        if args.bases.strip().lower() in ("status_quo_quads", "quads") and "gopr_standard_quads" in cfg.patrol_profiles:
            patrol_profile = "gopr_standard_quads"
        else:
            patrol_profile = cfg.default_patrol_profile

    print("=" * 88)
    print("   SYMULACJA GOPR NA SIATCE TERENU DEM 100 m (gorce_terrain_grid.pkl + REPLAY 3D)")
    print("=" * 88)
    t_load = time.perf_counter()
    routing = TerrainRoutingService(pkl_path, default_weather=cfg.get_weather(weather_profile))
    catalog = cfg.load_base_catalog()
    catalog.snap_all_to_graph(routing.graph)
    print(
        f"[*] Wczytano graf DEM ({routing.graph.number_of_nodes():,} węzłów, "
        f"{routing.graph.number_of_edges():,} krawędzi) w {time.perf_counter() - t_load:.2f}s."
    )

    active_bases, bases_tag = _resolve_bases_allocation(args.bases, cfg=cfg, catalog=catalog)
    for b in active_bases:
        if b.node_id is None or b.node_id not in routing.graph:
            b.snap_to_graph(routing.graph)

    if args.benchmark_json:
        dataset = BenchmarkDataset.load_from_json(args.benchmark_json)
        print(f"[*] Wczytano zbiór {len(dataset)} wypadków z pliku: {args.benchmark_json}")
    else:
        t_gen = time.perf_counter()
        dataset = BenchmarkDataset.generate(
            num_incidents=args.incidents,
            seed=args.seed,
            peak_mean=args.peak_mean,
            off_peak_mean=args.off_peak_mean,
            config=cfg,
            graph=routing.graph,
        )
        print(
            f"[*] Wygenerowano {len(dataset)} wypadków na siatce DEM (seed={args.seed}, "
            f"rozpiętość={dataset.total_duration_hours:.1f} h) w {time.perf_counter() - t_gen:.2f}s."
        )

    scenario_title = f"Gorce DEM — {bases_tag} | pogoda={weather_profile} | patrole={patrol_profile}"
    recorder = SimulationRecorder(scenario_name=scenario_title, graph=routing.graph)

    print(f"[*] Uruchamianie symulacji DES ({scenario_title}) ...")
    t_sim = time.perf_counter()
    results = run_simulation_evaluation(
        allocation=active_bases,
        benchmark_incidents=dataset,
        routing_service=routing,
        config=cfg,
        weather_profile=weather_profile,
        patrol_profile=patrol_profile,
        verbose=args.verbose,
        recorder=recorder,
        scenario_name=scenario_title,
        candidate_bases=catalog.all_candidates(),
    )
    dt_sim = time.perf_counter() - t_sim

    if args.output_replay:
        replay_path = Path(args.output_replay)
    else:
        fname = f"replay_{_slugify(bases_tag)}_{_slugify(weather_profile)}_{_slugify(patrol_profile)}_n{len(dataset)}_seed{dataset.seed}.replay.json"
        replay_path = DEFAULT_REPLAYS_DIR / fname

    saved_replay = recorder.save_to_json(replay_path, compact=True)
    replay_kb = saved_replay.stat().st_size / 1024.0

    print("\n" + "-" * 88)
    print(f" PODSUMOWANIE SYMULACJI (czas obliczeń DES: {dt_sim:.2f}s)")
    print("-" * 88)
    print(f" Zgłoszenia ogółem:     {results.total_incidents} (rozwiązane: {results.resolved_count}, nieobsłużone: {results.unresolved_count})")
    print(f" Czas reakcji Mean/Med: {results.mean_response_time:.1f} min / {results.median_response_time:.1f} min")
    print(f" Czas reakcji P95/Crit: {results.p95_response_time:.1f} min / {results.p95_critical_response_time:.1f} min")
    print(f" Poszukiwania WiSAR:    odnaleziono {results.search_found_count}/{results.search_total_count} (śr. czas szukania: {results.mean_search_duration:.1f} min)")
    print(f" Ewakuacje do PRM:      {results.evacuated_count} (śr. czas całkowity: {results.mean_evacuation_time:.1f} min)")
    print(f" Funkcja celu J:        {results.compute_fitness(w_critical=cfg.simulation.fitness_w_critical, unresolved_penalty_per_incident=cfg.simulation.unresolved_penalty):.2f}")
    print("-" * 88)
    print(f"[REPLAY] Zapisano przebieg symulacji ({replay_kb:.1f} KB):\n -> {saved_replay}")

    viewer_path = Path(args.viewer_path)
    if args.build_viewer or (args.bundle_html and not viewer_path.is_file()):
        if not viewer_path.is_file():
            print(f"[*] Generowanie bazowego odtwarzacza 3D WebGL -> {viewer_path} ...")
            export_3d_replay_viewer_html(graph=routing.graph, output_html_path=viewer_path)
            print(f"[VIEWER] Odtwarzacz 3D gotowy: {viewer_path}")
        else:
            print(f"[VIEWER] Odtwarzacz 3D już istnieje: {viewer_path}")

    if args.bundle_html:
        bundled = bundle_replay_into_existing_viewer_html(
            base_viewer_html_path=viewer_path,
            replay_source=saved_replay,
            output_html_path=Path(args.bundle_html),
        )
        print(f"[BUNDLE] Samowystarczalny plik pokazowy 3D HTML:\n -> {bundled}")
    elif viewer_path.is_file():
        print(f"[INFO] Otwórz {viewer_path} w przeglądarce i przeciągnij na niego plik {saved_replay.name}.")
    else:
        print("[INFO] Aby wygenerować odtwarzacz 3D HTML (jednorazowo), uruchom: python data/visualizers/visualize_replay_3d.py")
    print("=" * 88)


if __name__ == "__main__":
    main()
