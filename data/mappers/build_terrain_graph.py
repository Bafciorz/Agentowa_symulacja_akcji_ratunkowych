#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Skrypt budujący graf rzeźby terenu z lokalnych punktów pomiarowych (OFFLINE)
z integracją szlaków turystycznych i wag czasowych Toblera.
Lokalizacja: data/mappers/build_terrain_graph.py
Uruchomienie:
    python data/mappers/build_terrain_graph.py
"""

import sys
import argparse
from pathlib import Path

# Dołączenie głównego folderu projektu do sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.mappers.terrain_mapper import TerrainGraphMapper


def main():
    parser = argparse.ArgumentParser(
        description="Budowa grafu rzeźby terenu z punktów wysokościowych i szlaków (.pkl / GraphML)."
    )
    parser.add_argument(
        "--points-file",
        type=str,
        default=None,
        help="Ścieżka do pliku JSON z punktami (domyślnie: data/dem/terrain_points.json)"
    )
    parser.add_argument(
        "--trails-file",
        type=str,
        default=None,
        help="Ścieżka do pliku GeoJSON ze szlakami (domyślnie: data/trails/gorce_trails.geojson)"
    )
    parser.add_argument(
        "--water-file",
        type=str,
        default=None,
        help="Ścieżka do pliku GeoJSON z rzekami/potokami/mostami (domyślnie: data/water/gorce_water.geojson)"
    )
    parser.add_argument(
        "--water-connect-k",
        type=int,
        default=4,
        help="Liczba najbliższych węzłów siatki łączonych z każdym punktem potoku (domyślnie: 4)"
    )
    parser.add_argument(
        "--water-simplify",
        type=float,
        default=25.0,
        help="Tolerancja uproszczenia geometrii cieków wodnych w metrach (domyślnie: 25.0; 0.0 = wszystkie punkty)"
    )
    parser.add_argument(
        "--dem-file",
        type=str,
        default=None,
        help="Ścieżka do pliku rastra DEM GeoTIFF (domyślnie: data/dem/gorce_dem.tif)"
    )
    parser.add_argument(
        "--landcover-file",
        type=str,
        default=None,
        help="Ścieżka do rastra pokrycia terenu ESA WorldCover 10m (domyślnie: data/dem/gorce_worldcover.tif)"
    )
    parser.add_argument(
        "--landcover-window",
        type=float,
        default=50.0,
        help="Promień okna próbkowania zalesienia wokół węzła w metrach (domyślnie: 50.0)"
    )
    parser.add_argument(
        "--trail-connect-k",
        type=int,
        default=4,
        help="Liczba najbliższych węzłów siatki terenu łączonych z każdym punktem szlaku (domyślnie: 4)"
    )
    parser.add_argument(
        "--trail-simplify",
        type=float,
        default=15.0,
        help="Tolerancja uproszczenia geometrii szlaków w metrach (domyślnie: 15.0; 0.0 = wszystkie oryginalne punkty)"
    )
    parser.add_argument(
        "--keep-isolated-trails",
        action="store_true",
        default=False,
        help="Wyłącza domyślne odfiltrowywanie odizolowanych fragmentów ścieżek niepołączonych z główną siecią szlaków"
    )
    parser.add_argument(
        "--min-border-trail-length",
        type=float,
        default=500.0,
        help="Minimalna długość [m] szlaku przyciętego na granicy mapy, aby go zachować (domyślnie: 500.0)"
    )
    parser.add_argument(
        "--off-trail-friction",
        type=float,
        default=4.0,
        help="Współczynnik oporu poruszania się poza szlakiem (domyślnie: 4.0)"
    )
    parser.add_argument(
        "--output-pickle",
        type=str,
        default=None,
        help="Ścieżka do wyjściowego pliku binarnego .pkl (domyślnie: data/trails/gorce_terrain_grid.pkl)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Ścieżka do wyjściowego pliku grafu (.pkl lub .graphml; domyślnie: data/trails/gorce_terrain_grid.graphml)"
    )
    parser.add_argument(
        "--no-graphml",
        action="store_true",
        default=False,
        help="Pomija zapis pliku GraphML i zapisuje wyłącznie binarny plik .pkl"
    )

    args = parser.parse_args()

    points_path = Path(args.points_file) if args.points_file else PROJECT_ROOT / "data" / "dem" / "terrain_points.json"
    trails_path = Path(args.trails_file) if args.trails_file else PROJECT_ROOT / "data" / "trails" / "gorce_trails.geojson"
    water_path = Path(args.water_file) if args.water_file else PROJECT_ROOT / "data" / "water" / "gorce_water.geojson"
    landcover_path = Path(args.landcover_file) if args.landcover_file else PROJECT_ROOT / "data" / "dem" / "gorce_worldcover.tif"

    default_pickle_path = PROJECT_ROOT / "data" / "trails" / "gorce_terrain_grid.pkl"
    default_graphml_path = PROJECT_ROOT / "data" / "trails" / "gorce_terrain_grid.graphml"

    if args.output and Path(args.output).suffix.lower() in (".pkl", ".pickle"):
        output_pickle_path = Path(args.output_pickle) if args.output_pickle else Path(args.output)
        output_graph_path = None
    else:
        output_pickle_path = Path(args.output_pickle) if args.output_pickle else default_pickle_path
        output_graph_path = None if args.no_graphml else (Path(args.output) if args.output else default_graphml_path)

    print("=" * 80)
    print(" BUDOWA GRAFU TERENU ZE SZLAKAMI I WODAMI (MAPPER - 100% OFFLINE)")
    print("=" * 80)
    print(f" Plik wejściowy z punktami:  {points_path}")
    print(f" Plik wejściowy szlaków:     {trails_path}")
    print(f" Plik wejściowy wód:         {water_path}")
    print(f" Plik pokrycia WorldCover:   {landcover_path}")
    print(f" Plik docelowy grafu (.pkl): {output_pickle_path}")
    if output_graph_path is not None:
        print(f" Plik docelowy GraphML:      {output_graph_path}")
    print(f" Tryb szlaków:               oryginalne węzły + łączniki do {args.trail_connect_k} najbliższych węzłów siatki")
    print(f" Tryb wód:                   oryginalne węzły + łączniki potoków (k={args.water_connect_k}) + nieprzekraczalne rzeki")
    print(f" Filtrowanie odizolowanych:  {'NIE (zachowaj wszystkie)' if args.keep_isolated_trails else f'TAK (główna sieć + brzegowe >= {args.min_border_trail_length:.0f} m)'}")
    print(f" Uproszczenie szlaków / wód: {args.trail_simplify} m / {args.water_simplify} m")
    print(f" Opór poza szlakiem:         {args.off_trail_friction}x")
    print("=" * 80)

    if not points_path.is_file():
        print(f"\n [BŁĄD] Nie znaleziono pliku: {points_path}")
        print(" Najpierw uruchom pobieranie danych wysokościowych:")
        print(" -> python data/downloaders/download_terrain_data.py --step 100")
        sys.exit(1)

    trails_file_arg = None
    if trails_path.is_file():
        trails_file_arg = str(trails_path)
    else:
        print(f"\n[!] Nie odnaleziono pliku szlaków: {trails_path}")
        print("    Graf zostanie utworzony bez warstwy szlaków (wszystkie krawędzie jako teren pozaszlakowy).")
        print("    Aby uwzględnić szlaki turystyczne, uruchom najpierw:")
        print("    -> python data/downloaders/download_trails_data.py\n")

    water_file_arg = None
    if water_path.is_file():
        water_file_arg = str(water_path)
    else:
        print(f"\n[!] Nie odnaleziono pliku danych wodnych: {water_path}")
        print("    Graf zostanie utworzony bez rzek/potoków (is_stream=False, near_water=False, water_proximity=0.0).")
        print("    Aby uwzględnić wody i mosty, uruchom najpierw:")
        print("    -> python data/downloaders/download_water_data.py\n")

    landcover_file_arg = None
    if landcover_path.is_file():
        landcover_file_arg = str(landcover_path)
    else:
        print(f"\n[!] Nie odnaleziono rastra pokrycia terenu ESA WorldCover 10m: {landcover_path}")
        print("    Graf zostanie utworzony ze stałym oporem pozaszlakowym (bez gęstości zalesienia).")
        print("    Aby uwzględnić lasy, zarośla i polany górskie, uruchom najpierw:")
        print("    -> python data/downloaders/download_landcover_raster.py\n")

    mapper = TerrainGraphMapper(metric_crs="EPSG:2180")

    # 1. Odczyt punktów
    points, metadata = mapper.load_terrain_points(str(points_path))

    # 2. Budowa topologii z węzłami szlaków, wód, mostów i oporem terenu
    G = mapper.build_network_graph(
        points,
        metadata=metadata,
        trails_path=trails_file_arg,
        off_trail_friction=args.off_trail_friction,
        dem_raster_path=args.dem_file,
        trail_connect_k=args.trail_connect_k,
        trail_simplify_tolerance=args.trail_simplify,
        filter_isolated_trails=not args.keep_isolated_trails,
        min_border_trail_meters=args.min_border_trail_length,
        water_path=water_file_arg,
        water_connect_k=args.water_connect_k,
        water_simplify_tolerance=args.water_simplify,
        landcover_raster_path=landcover_file_arg,
        landcover_window_meters=args.landcover_window,
    )

    # 3. Zapis do pliku binarnego .pkl (domyślnie data/trails/gorce_terrain_grid.pkl) oraz opcjonalnie GraphML
    mapper.save_pickle(G, str(output_pickle_path))
    if output_graph_path is not None:
        mapper.save_graph(G, str(output_graph_path))

    # 4. Zestawienie statystyk
    nodes = list(G.nodes(data=True))
    edges = list(G.edges(data=True))
    elevations = [d["z"] for _, d in nodes]
    slopes = [d["slope_degrees"] for _, _, d in edges]
    dists_3d = [d["distance_3d"] for _, _, d in edges]
    terrain_nodes = sum(1 for _, d in nodes if d.get("node_type", "terrain") == "terrain")
    trail_nodes = sum(1 for _, d in nodes if d.get("node_type") == "trail")
    water_nodes = sum(1 for _, d in nodes if d.get("node_type") == "water")
    bridge_nodes = sum(1 for _, d in nodes if d.get("node_type") == "bridge")
    near_water_nodes = sum(1 for _, d in nodes if d.get("near_water"))
    wooded_nodes = sum(1 for _, d in nodes if float(d.get("forest_density", 0.0)) >= 0.5)
    mean_forest_density = sum(float(d.get("forest_density", 0.0)) for _, d in nodes) / max(1, len(nodes))
    terrain_edges = sum(1 for _, _, d in edges if d.get("edge_type") == "terrain")
    trail_edges = sum(1 for _, _, d in edges if d.get("edge_type") == "trail")
    stream_edges = sum(1 for _, _, d in edges if d.get("edge_type") == "stream")
    river_edges = sum(1 for _, _, d in edges if d.get("edge_type") in ("river", "water_body"))
    bridge_edges = sum(1 for _, _, d in edges if d.get("edge_type") == "bridge")
    connector_edges = sum(1 for _, _, d in edges if d.get("edge_type") == "connector")
    quad_edges = sum(1 for _, _, d in edges if d.get("quad_accessible"))
    edge_constants = [
        d.get("edge_time_constant_min", 0.0)
        for _, _, d in edges
        if d.get("edge_type") not in ("river", "water_body")
    ]

    print("\n" + "=" * 80)
    print(" STATYSTYKI WYGENEROWANEGO GRAFU:")
    print("=" * 80)
    print(f" Liczba węzłów ogółem:              {len(nodes):,}")
    print(f"  * Węzły siatki terenu:            {terrain_nodes:,}")
    print(f"  * Węzły szlaków (oryginalne):     {trail_nodes:,}")
    print(f"  * Węzły wodne (potoki/rzeki/zb.): {water_nodes:,}")
    print(f"  * Węzły mostów / brodów:          {bridge_nodes:,}")
    print(f"  * Węzły blisko wody (<= 50 m):    {near_water_nodes:,}")
    if G.graph.get("has_landcover"):
        print(f"  * Węzły zalesione (density>=0.5): {wooded_nodes:,} (średnie zalesienie: {mean_forest_density * 100.0:.1f}%)")
    print(f" Liczba krawędzi ogółem:            {len(edges):,}")
    print(f"  * Krawędzie siatki terenu:        {terrain_edges:,}")
    print(f"  * Krawędzie szlaków:              {trail_edges:,}")
    print(f"  * Krawędzie potoków (is_stream):  {stream_edges:,}")
    print(f"  * Krawędzie rzek / zbiorników:    {river_edges:,}")
    print(f"  * Krawędzie mostów / brodów:      {bridge_edges:,}")
    print(f"  * Krawędzie łącznikowe:           {connector_edges:,}")
    print(f"  * Krawędzie przejezdne dla quada: {quad_edges:,}")
    print(f" Średnia łączność węzła:            {len(edges)/len(nodes):.2f} krawędzi/węzeł")
    print(f" Zakres wysokości terenu n.p.m.:    min = {min(elevations):.1f} m, max = {max(elevations):.1f} m")
    print(f" Różnica wysokości (deniwelacja):   {max(elevations) - min(elevations):.1f} m")
    print(f" Maksymalne podejście pod górę:     +{max(slopes):.1f}°")
    print(f" Maksymalne zejście w dół:          {min(slopes):.1f}°")
    print(f" Średnia długość krawędzi 3D:       {sum(dists_3d)/len(dists_3d):.1f} m")
    if edge_constants:
        print(f" Średnia stała czasowa krawędzi:    {sum(edge_constants)/len(edge_constants):.2f} min (Campbell & Sullivan)")
    print(f"\n Plik binarny grafu (.pkl) zapisany w: {output_pickle_path}")
    if output_graph_path is not None:
        print(f" Plik GraphML zapisany w:              {output_graph_path}")
    print(" Następny krok: uruchom wizualizację mapy 3D (szlaki na czerwono, wody na niebiesko):")
    print(" -> python data/visualizers/visualize_terrain_3d.py")
    print("=" * 80)


if __name__ == "__main__":
    main()
