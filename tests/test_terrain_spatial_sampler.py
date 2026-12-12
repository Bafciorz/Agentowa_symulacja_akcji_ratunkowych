import math

import networkx as nx
import numpy as np
import pytest

from src.core import SimulationConfig, TerrainSpatialSampler, wgs84_to_epsg2180
from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation
from src.routing.rescuer.terrain_routing import TerrainRoutingService
from src.routing.weather_conditions import WeatherConditions


def _add_bidir_edge(G: nx.DiGraph, u, v, on_path: bool = True, edge_type: str = "trail") -> None:
    ux, uy, uz = G.nodes[u]["x_metric"], G.nodes[u]["y_metric"], G.nodes[u]["z"]
    vx, vy, vz = G.nodes[v]["x_metric"], G.nodes[v]["y_metric"], G.nodes[v]["z"]
    dist_2d = math.hypot(vx - ux, vy - uy)
    dh = vz - uz
    dist_3d = math.hypot(dist_2d, dh)
    eta = 1.0 if on_path else 2.0
    G.add_edge(
        u,
        v,
        distance_2d=dist_2d,
        distance_3d=dist_3d,
        elevation_change=dh,
        on_path=on_path,
        edge_type=edge_type,
        eta_roughness=eta,
    )
    G.add_edge(
        v,
        u,
        distance_2d=dist_2d,
        distance_3d=dist_3d,
        elevation_change=-dh,
        on_path=on_path,
        edge_type=edge_type,
        eta_roughness=eta,
    )


def _build_synthetic_dem_graph() -> nx.DiGraph:
    """
    Buduje mały, ale realistyczny metrycznie graf DEM w EPSG:2180 (rejon Turbacza -> Kowańca):
    - główny ciąg szlakowy T_0..T_9 (on_path=True, node_type="trail") co ~200 m,
    - węzły lasu N_0..N_3 (on_path=False, node_type="terrain"),
    - nieprzekraczalną rzekę W_RIVER_0 <-> W_RIVER_1 (node_type="water", edge_type="river"),
    - odizolowaną wyspę szlakową T_ISLAND_0 <-> T_ISLAND_1 odciętą od głównej sieci.
    """
    G = nx.DiGraph()
    base_x, base_y = wgs84_to_epsg2180(20.1116, 49.5428)  # Schronisko Turbacz

    for i in range(10):
        G.add_node(
            f"T_{i}",
            x_metric=base_x + i * 200.0,
            y_metric=base_y - i * 100.0,
            z=1280.0 - i * 20.0,
            on_path=True,
            node_type="trail",
            water_type="",
        )
        if i > 0:
            _add_bidir_edge(G, f"T_{i - 1}", f"T_{i}", on_path=True, edge_type="trail")

    for i in range(4):
        nid = f"N_{i}"
        G.add_node(
            nid,
            x_metric=base_x + i * 200.0,
            y_metric=base_y + 150.0,
            z=1250.0,
            on_path=False,
            node_type="terrain",
            water_type="",
        )
        _add_bidir_edge(G, nid, f"T_{i}", on_path=False, edge_type="connector")

    # Rzeka (nieprzechodnia)
    G.add_node("W_RIVER_0", x_metric=base_x + 500.0, y_metric=base_y + 50.0, z=900.0, on_path=False, node_type="water", water_type="river")
    G.add_node("W_RIVER_1", x_metric=base_x + 600.0, y_metric=base_y + 50.0, z=895.0, on_path=False, node_type="water", water_type="river")
    _add_bidir_edge(G, "W_RIVER_0", "W_RIVER_1", on_path=False, edge_type="river")

    # Odcięta wyspa szlakowa (brak połączenia z głównym grafem)
    G.add_node("T_ISLAND_0", x_metric=base_x + 3000.0, y_metric=base_y + 3000.0, z=1000.0, on_path=True, node_type="trail", water_type="")
    G.add_node("T_ISLAND_1", x_metric=base_x + 3100.0, y_metric=base_y + 3000.0, z=1005.0, on_path=True, node_type="trail", water_type="")
    _add_bidir_edge(G, "T_ISLAND_0", "T_ISLAND_1", on_path=True, edge_type="trail")

    return G


def test_terrain_spatial_sampler_filters_water_offpath_and_disconnected_islands():
    """Sampler wybiera wyłącznie węzły szlakowe z głównej spójnej składowej."""
    G = _build_synthetic_dem_graph()
    sampler = TerrainSpatialSampler(graph=G)

    expected_trails = {f"T_{i}" for i in range(10)}
    assert set(sampler.candidate_nodes) == expected_trails

    probs = sampler.get_probabilities("MINOR_INJURY")
    assert set(probs.keys()) == expected_trails
    assert sum(probs.values()) == pytest.approx(1.0)

    rng = np.random.default_rng(123)
    samples = {sampler.sample_location("MINOR_INJURY", rng=rng) for _ in range(300)}
    assert samples.issubset(expected_trails)
    assert "W_RIVER_0" not in samples
    assert "T_ISLAND_0" not in samples
    assert "N_0" not in samples


def test_terrain_spatial_sampler_hotspots_vs_search_and_background():
    """
    Hotspoty koncentrują losowania w swoich strefach (osobno dla urazów i SEARCH),
    a background_trail_probability zapewnia niezerowe prawdopodobieństwo dla reszty szlaków.
    """
    G = _build_synthetic_dem_graph()
    t0 = G.nodes["T_0"]
    t9 = G.nodes["T_9"]

    sampler = TerrainSpatialSampler(
        graph=G,
        trail_hotspots=[{"name": "Start", "x_metric": t0["x_metric"], "y_metric": t0["y_metric"], "weight": 100.0, "radius_m": 250.0}],
        search_hotspots=[{"name": "End", "x_metric": t9["x_metric"], "y_metric": t9["y_metric"], "weight": 100.0, "radius_m": 250.0}],
        background_trail_probability=0.20,
    )

    trauma_probs = sampler.get_probabilities("MAJOR_TRAUMA")
    search_probs = sampler.get_probabilities("SEARCH")

    # Dla urazów centrum T_0 (+ sąsiad T_1 w promieniu 250 m) zbiera ponad 80% masy
    assert trauma_probs["T_0"] > trauma_probs["T_1"] > trauma_probs["T_5"]
    assert (trauma_probs["T_0"] + trauma_probs["T_1"]) > 0.80
    # Tło (20% rozłożone na 10 węzłów -> 0.02 na odległy węzeł)
    assert trauma_probs["T_5"] == pytest.approx(0.02, abs=1e-6)

    # Dla SEARCH masa przesuwa się na drugi koniec grafu (T_9 + T_8)
    assert search_probs["T_9"] > search_probs["T_8"] > search_probs["T_0"]
    assert (search_probs["T_9"] + search_probs["T_8"]) > 0.80


def test_terrain_spatial_sampler_fallback_nearest_and_int_node_ids():
    """Gdy w promieniu radius_m nie ma węzła, używa najbliższego oraz zachowuje int ID węzłów."""
    G = nx.DiGraph()
    G.add_node(101, x_metric=0.0, y_metric=0.0, z=800.0, on_path=True, node_type="trail")
    G.add_node(102, x_metric=1000.0, y_metric=0.0, z=810.0, on_path=True, node_type="trail")
    _add_bidir_edge(G, 101, 102, on_path=True, edge_type="trail")

    sampler = TerrainSpatialSampler(
        graph=G,
        trail_hotspots=[{"name": "FarSpot", "x_metric": 5000.0, "y_metric": 0.0, "weight": 1.0, "radius_m": 50.0}],
        background_trail_probability=0.0,
    )

    rng = np.random.default_rng(7)
    chosen = sampler.sample_location("MINOR_INJURY", rng=rng)
    assert chosen == 102
    assert isinstance(chosen, int)


def test_end_to_end_simulation_config_on_dem_graph_with_terrain_routing():
    """
    Integracja end-to-end na grafie DEM (bez 12-węzłowego mocka):
    SimulationConfig -> BenchmarkDataset.generate(config=cfg, graph=G)
    -> TerrainRoutingService(G) + RescueBaseCatalog.snap_all_to_graph(G)
    -> run_simulation_evaluation().
    """
    G = _build_synthetic_dem_graph()
    routing = TerrainRoutingService(G)
    routing.precompute_all_edges()

    cfg = SimulationConfig.load_default()
    dataset1 = BenchmarkDataset.generate(num_incidents=6, seed=42, peak_mean=25.0, config=cfg, graph=G)
    dataset2 = BenchmarkDataset.generate(num_incidents=6, seed=42, peak_mean=25.0, config=cfg, graph=G)

    assert len(dataset1) == 6
    assert [inc.target_node for inc in dataset1] == [inc.target_node for inc in dataset2]
    assert all(inc.target_node in G and G.nodes[inc.target_node]["on_path"] for inc in dataset1)

    catalog = cfg.load_base_catalog()
    catalog.snap_all_to_graph(G)
    bases = catalog.build_configuration(
        {
            "Schronisko_Turbacz": {"professionals": 4},
            "Hala_Dluga": {"professionals": 2},
        }
    )

    results = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset1,
        routing_service=routing,
        config=cfg,
        patrol_profile="gopr_pairs",
    )

    assert results.total_incidents == 6
    assert results.resolved_count == 6
    assert results.unresolved_count == 0
    assert results.mean_response_time > 0.0


def test_terrain_routing_weather_profiles_reuse_cache_and_restore_state():
    """
    Weryfikuje poprawkę pogody na TerrainRoutingService w run_simulation_evaluation:
    1. Profil 'winter' daje wyraźnie dłuższy średni czas reakcji niż 'summer' na tym samym obiekcie routing.
    2. Ścieżki A* w @lru_cache są reużywane pomiędzy przebiegami dla różnych pogód (rosną hits, nie misses).
    3. Po powrocie z run_simulation_evaluation oryginalne routing.weather zostaje przywrócone.
    4. Wywołanie bez weather/weather_profile/config szanuje default_weather ustawione na routing_service.
    """
    G = _build_synthetic_dem_graph()
    sentinel_weather = WeatherConditions(rain_mm_h=3.0, snow_cm=0.0, wind_kmh=5.0, visibility_m=800.0)
    routing = TerrainRoutingService(G, default_weather=sentinel_weather)
    routing.precompute_all_edges()

    cfg = SimulationConfig.load_default()
    dataset = BenchmarkDataset.generate(num_incidents=6, seed=42, peak_mean=25.0, config=cfg, graph=G)

    catalog = cfg.load_base_catalog()
    catalog.snap_all_to_graph(G)
    bases = catalog.build_configuration({"Schronisko_Turbacz": {"professionals": 4}})

    res_summer = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        routing_service=routing,
        config=cfg,
        weather_profile="summer",
        patrol_profile="gopr_pairs",
    )
    assert routing.weather is sentinel_weather

    hits_after_summer = routing._find_path_cached.cache_info().hits
    misses_after_summer = routing._find_path_cached.cache_info().misses

    res_winter = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        routing_service=routing,
        config=cfg,
        weather_profile="winter",
        patrol_profile="gopr_pairs",
    )
    assert routing.weather is sentinel_weather
    assert res_winter.mean_response_time > res_summer.mean_response_time

    # Drugi przebieg reużywa cache A* (nie jest czyszczony, rosną trafienia hits;
    # dodatkowe misses mogą pojawić się tylko jeśli wolniejszy powrót w zimie wymusi przekierowanie z innego węzła)
    assert routing._find_path_cached.cache_info().hits > hits_after_summer
    assert routing._find_path_cached.cache_info().currsize >= misses_after_summer

    # Ta sama para węzłów w różnych pogodach nigdy nie powoduje nowego miss w cache A*
    misses_before_direct = routing._find_path_cached.cache_info().misses
    t_sum = routing.get_total_time("T_0", "T_9", weather=cfg.get_weather("summer"))
    misses_after_first = routing._find_path_cached.cache_info().misses
    t_win = routing.get_total_time("T_0", "T_9", weather=cfg.get_weather("winter"))
    assert t_win > t_sum
    assert routing._find_path_cached.cache_info().misses == misses_after_first
    assert misses_after_first >= misses_before_direct

    # Wywołanie bez weather / weather_profile / config zachowuje default_weather serwisu
    routing_blizzard = TerrainRoutingService(G, default_weather=cfg.get_weather("winter_blizzard"))
    routing_blizzard.precompute_all_edges()
    res_blizzard = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        routing_service=routing_blizzard,
        patrol_policy=cfg.get_patrol_policy("gopr_pairs"),
    )
    assert res_blizzard.mean_response_time > res_winter.mean_response_time
