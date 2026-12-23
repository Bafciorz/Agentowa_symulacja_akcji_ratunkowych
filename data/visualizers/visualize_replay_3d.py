#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Skrypt CLI budujący statyczny odtwarzacz 3D WebGL (`gorce_replay_3d.html`) na bazie
pełnego grafu `gorce_terrain_grid.pkl` oraz opcjonalnie sklejający wskazany plik `*.replay.json`
w pojedynczy pokazowy plik HTML (`--bundle-html`).

Przykłady użycia:
    # 1. Jednorazowe wygenerowanie odtwarzacza 3D (do wczytywania dowolnych *.replay.json w przeglądarce):
    python data/visualizers/visualize_replay_3d.py

    # 2. Błyskawiczne sklejenie istniejącego odtwarzacza 3D z wybranym plikiem replaya (< 0.2 s):
    python data/visualizers/visualize_replay_3d.py --replay data/replays/latest.replay.json --bundle-html data/visualizations/pokaz_3d.html
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.mappers.terrain_mapper import TerrainGraphMapper
from src.visualization.replay_3d_builder import (
    bundle_replay_into_existing_viewer_html,
    export_3d_replay_viewer_html,
)


DEFAULT_GRAPH_PKL = PROJECT_ROOT / "data" / "graphs" / "gorce_terrain_grid.pkl"
DEFAULT_GRAPH_GRAPHML = PROJECT_ROOT / "data" / "graphs" / "gorce_terrain_grid.graphml"
DEFAULT_VIEWER_HTML = PROJECT_ROOT / "data" / "visualizations" / "gorce_replay_3d.html"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generator odtwarzacza 3D WebGL (Three.js) dla symulacji GOPR na grafie gorce_terrain_grid."
    )
    parser.add_argument(
        "--graph",
        type=str,
        default=None,
        help="Ścieżka do pliku grafu .pkl lub .graphml (domyślnie: data/graphs/gorce_terrain_grid.pkl).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_VIEWER_HTML),
        help="Ścieżka do wyjściowego pliku czystego odtwarzacza 3D HTML (domyślnie: data/visualizations/gorce_replay_3d.html).",
    )
    parser.add_argument(
        "--replay",
        type=str,
        default=None,
        help="Opcjonalna ścieżka do pliku *.replay.json, który ma zostać osadzony w pliku HTML.",
    )
    parser.add_argument(
        "--bundle-html",
        type=str,
        default=None,
        help="Ścieżka do samowystarczalnego pliku HTML z osadzonym replayem (wymaga --replay).",
    )
    parser.add_argument(
        "--rebuild-viewer",
        action="store_true",
        default=False,
        help="Wymusza ponowną triangulację siatki 3D z grafu nawet wtedy, gdy bazowy plik odtwarzacza już istnieje.",
    )
    return parser.parse_args(argv)


def _load_terrain_graph(graph_arg: Optional[str]):
    if graph_arg:
        graph_path = Path(graph_arg)
    else:
        graph_path = DEFAULT_GRAPH_PKL if DEFAULT_GRAPH_PKL.is_file() else DEFAULT_GRAPH_GRAPHML

    if not graph_path.is_file():
        raise FileNotFoundError(
            f"Nie znaleziono pliku grafu terenu: {graph_path}. "
            "Zbuduj go poleceniem: python data/mappers/build_terrain_graph.py --no-graphml"
        )

    print(f"[*] Wczytywanie grafu terenu z: {graph_path} ...")
    t0 = time.perf_counter()
    if graph_path.suffix.lower() in (".pkl", ".pickle"):
        graph = TerrainGraphMapper.load_pickle(graph_path)
    else:
        graph = TerrainGraphMapper(metric_crs="EPSG:2180").load_graph(str(graph_path))
    print(
        f"[+] Wczytano graf ({graph.number_of_nodes():,} węzłów, {graph.number_of_edges():,} krawędzi) "
        f"w {time.perf_counter() - t0:.2f}s."
    )
    return graph


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    viewer_out = Path(args.output)

    # Szybka ścieżka sklejania (< 0.2 s), gdy odtwarzacz bazowy już istnieje na dysku
    if args.replay and args.bundle_html and viewer_out.is_file() and not args.rebuild_viewer:
        t0 = time.perf_counter()
        bundled = bundle_replay_into_existing_viewer_html(
            base_viewer_html_path=viewer_out,
            replay_source=Path(args.replay),
            output_html_path=Path(args.bundle_html),
        )
        print(f"[GOTOWE] Sklejono pokazowy plik 3D HTML w {time.perf_counter() - t0:.2f}s:\n -> {bundled}")
        return

    graph = _load_terrain_graph(args.graph)
    area_name = graph.graph.get("area_name", "Rejon Operacyjny Grupy Podhalańskiej GOPR - Gorce")
    title = f"GOPR Gorce 3D Replay — {area_name}"

    if args.replay and args.bundle_html and not viewer_out.is_file():
        print(f"[*] Budowanie bazowego odtwarzacza 3D: {viewer_out} ...")
        export_3d_replay_viewer_html(graph=graph, output_html_path=viewer_out, title=title)
        bundled = bundle_replay_into_existing_viewer_html(
            base_viewer_html_path=viewer_out,
            replay_source=Path(args.replay),
            output_html_path=Path(args.bundle_html),
        )
        print(f"[GOTOWE] Odtwarzacz bazowy: {viewer_out}\n[GOTOWE] Pokazowy bundle HTML: {bundled}")
        return

    target_out = Path(args.bundle_html) if (args.replay and args.bundle_html) else viewer_out
    print(f"[*] Generowanie sceny 3D WebGL (Delaunay + warstwy GIS + Player UI) -> {target_out} ...")
    t0 = time.perf_counter()
    saved = export_3d_replay_viewer_html(
        graph=graph,
        output_html_path=target_out,
        title=title,
        embedded_replay=Path(args.replay) if args.replay else None,
    )
    print(f"[GOTOWE] Zapisano interaktywny odtwarzacz 3D w {time.perf_counter() - t0:.2f}s:\n -> {saved}")


if __name__ == "__main__":
    main()
