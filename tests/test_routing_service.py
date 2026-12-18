import pytest
import networkx as nx

from src.routing import (
    WeatherConditions,
    AbstractRoutingService,
    MockRoutingService,
    TerrainRoutingService
)


def test_weather_conditions_modifier():
    # Idealne warunki
    w_ideal = WeatherConditions()
    assert w_ideal.env_modifier == 1.0

    # Lekki deszcz
    w_light_rain = WeatherConditions(rain_mm_h=5.0)
    assert abs(w_light_rain.env_modifier - 0.92) < 1e-4

    # Ulewa
    w_heavy_rain = WeatherConditions(rain_mm_h=20.0)
    assert abs(w_heavy_rain.env_modifier - 0.65) < 1e-4

    # Śnieg 20 cm
    w_snow = WeatherConditions(snow_cm=20.0)
    assert abs(w_snow.env_modifier - 0.50) < 1e-4

    # Głęboki śnieg (> 30 cm)
    w_deep_snow = WeatherConditions(snow_cm=45.0)
    assert abs(w_deep_snow.env_modifier - 0.30) < 1e-4

    # Wichura (> 70 km/h)
    w_storm = WeatherConditions(wind_kmh=80.0)
    assert abs(w_storm.env_modifier - 0.50) < 1e-4

    # Mgła (< 50 m)
    w_fog = WeatherConditions(visibility_m=30.0)
    assert abs(w_fog.env_modifier - 0.75) < 1e-4


def test_get_edge_travel_time_adjacent_nodes_validation():
    # Budujemy mały graf testowy: A -> B -> C (A i C NIE leżą obok siebie)
    G = nx.DiGraph()
    G.add_node("A", x_metric=0.0, y_metric=0.0, z=800.0)
    G.add_node("B", x_metric=100.0, y_metric=0.0, z=800.0)
    G.add_node("C", x_metric=200.0, y_metric=0.0, z=800.0)

    G.add_edge("A", "B", distance_2d=100.0, elevation_change=0.0, distance_3d=100.0)
    G.add_edge("B", "C", distance_2d=100.0, elevation_change=0.0, distance_3d=100.0)

    routing = TerrainRoutingService(G)

    # 1. Krawędź bezpośrednia (A -> B) - działa poprawnie
    time_ab = routing.get_edge_travel_time("A", "B")
    assert time_ab > 0.0

    # 2. Węzły nie leżące obok siebie (A -> C) - rzuca ValueError
    with pytest.raises(ValueError, match="nie leżą obok siebie"):
        routing.get_edge_travel_time("A", "C")

    # 3. Krawędź w przeciwnym kierunku (B -> A) nie istnieje w grafie skierowanym - rzuca ValueError
    with pytest.raises(ValueError, match="nie leżą obok siebie"):
        routing.get_edge_travel_time("B", "A")

    # 4. Węzeł nieistniejący - rzuca KeyError
    with pytest.raises(KeyError):
        routing.get_edge_travel_time("A", "NON_EXISTING")


def test_get_edge_travel_time_physics_and_math():
    G = nx.DiGraph()
    G.add_node("Start", x_metric=0.0, y_metric=0.0, z=800.0)
    G.add_node("Flat", x_metric=100.0, y_metric=0.0, z=800.0)
    G.add_node("Uphill", x_metric=100.0, y_metric=100.0, z=830.0)      # 30m podejścia na 141m
    G.add_node("SteepUp", x_metric=0.0, y_metric=100.0, z=850.0)       # 50m podejścia na 100m (S=0.5 > 0.27)
    G.add_node("Downhill", x_metric=100.0, y_metric=-100.0, z=780.0)   # 20m w dół na 141m

    G.add_edge("Start", "Flat", distance_2d=100.0, elevation_change=0.0, distance_3d=100.0, on_path=True, eta_roughness=1.0)
    G.add_edge("Start", "FlatOffPath", distance_2d=100.0, elevation_change=0.0, distance_3d=100.0, on_path=False, eta_roughness=1.5)
    G.add_edge("Start", "Uphill", distance_2d=141.42, elevation_change=30.0, distance_3d=144.57)
    G.add_edge("Start", "SteepUp", distance_2d=100.0, elevation_change=50.0, distance_3d=111.80)
    G.add_edge("Start", "Downhill", distance_2d=141.42, elevation_change=-20.0, distance_3d=142.83)

    routing = TerrainRoutingService(G)

    # 1. Teren płaski: v_base na płaskim to ok. 1.33 m/s -> 100m / 1.33 = ~75s = ~1.25 min
    t_flat = routing.get_edge_travel_time("Start", "Flat")
    assert abs(t_flat - 1.25) < 0.1

    # 2. Podejście pod górę trwa dłużej na metr niż marsz po płaskim
    t_uphill = routing.get_edge_travel_time("Start", "Uphill")
    speed_flat = 100.0 / (t_flat * 60.0)
    speed_uphill = 144.57 / (t_uphill * 60.0)
    assert speed_uphill < speed_flat

    # 3. Wpływ zejścia ze szlaku i szorstkości podłoża zapisanych na krawędzi (on_path=False, eta=1.5)
    t_flat_off_path = routing.get_edge_travel_time("Start", "FlatOffPath")
    assert t_flat_off_path > t_flat

    # 4. Wpływ pogody (śnieg i mgła)
    bad_weather = WeatherConditions(snow_cm=20.0, visibility_m=30.0)
    t_bad_weather = routing.get_edge_travel_time("Start", "Flat", weather=bad_weather)
    assert t_bad_weather > t_flat


def test_astar_get_path_optimality_and_total_time():
    """
    Weryfikuje, że A* z heurystyką w minutach wybiera szybszy czasowo objazd szlakiem
    zamiast krótszego geometrycznie skrótu poza szlakiem (zgodność z Dijkstrą)
    oraz że działa @lru_cache i skalowanie czasu przez pogodę i speed_factor.
    """
    G = nx.DiGraph()
    G.add_node("Start", x_metric=0.0, y_metric=0.0, z=800.0)
    G.add_node("MidTrail", x_metric=120.0, y_metric=90.0, z=805.0)
    G.add_node("Goal", x_metric=240.0, y_metric=0.0, z=810.0)

    # Bezpośredni skrót na azymut poza szlakiem (240 m, ale duży opór eta_roughness=2.5)
    G.add_edge("Start", "Goal", distance_2d=240.0, elevation_change=10.0, on_path=False, eta_roughness=2.5)
    # Dłuższy geometrycznie szlak (150 m + 150 m = 300 m), ale po szlaku (on_path=True, eta=1.0)
    G.add_edge("Start", "MidTrail", distance_2d=150.0, elevation_change=5.0, on_path=True, eta_roughness=1.0)
    G.add_edge("MidTrail", "Goal", distance_2d=150.0, elevation_change=5.0, on_path=True, eta_roughness=1.0)

    routing = TerrainRoutingService(G)
    routing.precompute_all_edges()

    path = routing.get_path("Start", "Goal")
    assert path == ["Start", "MidTrail", "Goal"]
    assert routing.get_path("Start", "Start") == ["Start"]
    assert routing.get_total_time("Start", "Start") == 0.0

    # Sprawdzenie działania @lru_cache
    hits_before = routing._find_path_cached.cache_info().hits
    assert routing.get_path("Start", "Goal") == ["Start", "MidTrail", "Goal"]
    assert routing._find_path_cached.cache_info().hits == hits_before + 1

    expected_time = (
        routing.get_edge_travel_time("Start", "MidTrail")
        + routing.get_edge_travel_time("MidTrail", "Goal")
    )
    assert routing.get_total_time("Start", "Goal") == pytest.approx(expected_time)
    assert routing.get_travel_time("Start", "Goal", 2.0) == pytest.approx(expected_time / 2.0)

    snow_weather = WeatherConditions(snow_cm=20.0)  # env_modifier = 0.5
    assert routing.get_total_time("Start", "Goal", weather=snow_weather) == pytest.approx(expected_time / 0.5)


def test_astar_quad_restrictions_trails_off_path_slopes_and_water():
    """
    Weryfikuje regułę quad_accessible:
    - szlaki i mosty (on_path=True): zawsze True (nawet strome odcinki),
    - poza szlakiem (on_path=False): True dla łagodnego nachylenia <= 15°, False powyżej 15°,
    - wody i potoki (stream / river / water_body): zawsze False.
    """
    G = nx.DiGraph()
    G.add_node("Base", x_metric=0.0, y_metric=0.0, z=700.0)
    G.add_node("PeakTrail", x_metric=100.0, y_metric=0.0, z=760.0)
    G.add_node("GentleMeadow", x_metric=170.0, y_metric=0.0, z=768.0)
    G.add_node("SteepRavine", x_metric=170.0, y_metric=60.0, z=805.0)
    G.add_node("StreamBed", x_metric=170.0, y_metric=-60.0, z=758.0)
    G.add_node("OneWayTrap", x_metric=230.0, y_metric=0.0, z=762.0)

    # Stromy szlak (~31°), ale on_path=True -> quad_accessible=True (dwukierunkowy)
    G.add_edge("Base", "PeakTrail", distance_2d=100.0, elevation_change=60.0, slope_degrees=30.96, on_path=True, edge_type="trail", eta_roughness=1.0)
    G.add_edge("PeakTrail", "Base", distance_2d=100.0, elevation_change=-60.0, slope_degrees=-30.96, on_path=True, edge_type="trail", eta_roughness=1.0)
    # Łagodna polana poza szlakiem (~6.5° <= 15°) -> quad_accessible=True (ślepa polana, ale z powrotem!)
    G.add_edge("PeakTrail", "GentleMeadow", distance_2d=70.0, elevation_change=8.0, slope_degrees=6.52, on_path=False, edge_type="connector", eta_roughness=2.0)
    G.add_edge("GentleMeadow", "PeakTrail", distance_2d=70.0, elevation_change=-8.0, slope_degrees=-6.52, on_path=False, edge_type="connector", eta_roughness=2.0)
    # Stromy żleb poza szlakiem (~26° > 15°) -> quad_accessible=False
    G.add_edge("PeakTrail", "SteepRavine", distance_2d=92.0, elevation_change=45.0, slope_degrees=26.06, on_path=False, edge_type="terrain", eta_roughness=2.5)
    G.add_edge("SteepRavine", "PeakTrail", distance_2d=92.0, elevation_change=-45.0, slope_degrees=-26.06, on_path=False, edge_type="terrain", eta_roughness=2.5)
    # Koryto potoku mimo łagodnego kąta (~1.2°) -> quad_accessible=False
    G.add_edge("PeakTrail", "StreamBed", distance_2d=92.0, elevation_change=-2.0, slope_degrees=-1.25, on_path=False, edge_type="stream", is_stream=True, eta_roughness=2.5)
    G.add_edge("StreamBed", "PeakTrail", distance_2d=92.0, elevation_change=2.0, slope_degrees=1.25, on_path=False, edge_type="stream", is_stream=True, eta_roughness=2.5)
    # Jednostronna pułapka (da się zjechać GentleMeadow -> OneWayTrap, brak krawędzi powrotnej!) -> węzeł ma quad_accessible=False
    G.add_edge("GentleMeadow", "OneWayTrap", distance_2d=60.0, elevation_change=-6.0, slope_degrees=-5.71, on_path=False, edge_type="terrain", eta_roughness=2.0)

    routing = TerrainRoutingService(G)

    # 1. Szlak (nawet stromy) oraz dwukierunkowa ślepa polana (<= 15°) mają flagę węzła quad_accessible=True
    assert routing.is_quad_accessible("Base", "PeakTrail") is True
    assert routing.get_path("Base", "PeakTrail", is_quad=True) == ["Base", "PeakTrail"]
    assert routing.is_quad_accessible("Base", "GentleMeadow") is True
    assert routing.get_path("Base", "GentleMeadow", is_quad=True) == ["Base", "PeakTrail", "GentleMeadow"]
    assert G.nodes["Base"]["quad_accessible"] is True
    assert G.nodes["PeakTrail"]["quad_accessible"] is True
    assert G.nodes["GentleMeadow"]["quad_accessible"] is True

    # 2. Stromy teren poza szlakiem (> 15°) jest dostępny pieszo, ale zablokowany dla quada
    assert routing.get_path("Base", "SteepRavine", is_quad=False) == ["Base", "PeakTrail", "SteepRavine"]
    assert routing.is_quad_accessible("Base", "SteepRavine") is False
    assert G.nodes["SteepRavine"]["quad_accessible"] is False
    with pytest.raises(nx.NetworkXNoPath):
        routing.get_path("Base", "SteepRavine", is_quad=True)

    # 3. Koryto potoku (is_stream=True) jest dostępne pieszo, ale zablokowane dla quada
    assert routing.get_path("Base", "StreamBed", is_quad=False) == ["Base", "PeakTrail", "StreamBed"]
    assert routing.is_quad_accessible("Base", "StreamBed") is False
    assert G.nodes["StreamBed"]["quad_accessible"] is False
    with pytest.raises(nx.NetworkXNoPath):
        routing.get_path("Base", "StreamBed", is_quad=True)

    # 4. Jednostronna pułapka bez wyjazdu jest odrzucana przez flagę węzła (brak uwięzienia quada), ale dostępna pieszo
    assert G.nodes["OneWayTrap"]["quad_accessible"] is False
    assert routing.is_quad_accessible("Base", "OneWayTrap") is False
    with pytest.raises(nx.NetworkXNoPath):
        routing.get_path("Base", "OneWayTrap", is_quad=True)
    assert routing.get_path("Base", "OneWayTrap", is_quad=False) == [
        "Base",
        "PeakTrail",
        "GentleMeadow",
        "OneWayTrap",
    ]


def test_precompute_edge_constant_and_legacy_equivalence():
    G = nx.DiGraph()
    G.add_node("A", x_metric=0.0, y_metric=0.0, z=800.0)
    G.add_node("B", x_metric=100.0, y_metric=0.0, z=800.0)
    G.add_node("C", x_metric=200.0, y_metric=0.0, z=845.0)    # strome podejście (S = 0.45 > 0.27)
    G.add_node("D", x_metric=300.0, y_metric=0.0, z=815.0)    # zejście (S = -0.30)

    G.add_edge("A", "B", distance_2d=100.0, elevation_change=0.0, on_path=True, eta_roughness=1.0)
    G.add_edge("B", "C", distance_2d=100.0, elevation_change=45.0, on_path=False, eta_roughness=2.0, steep_slope_factor=0.35)
    G.add_edge("C", "D", distance_2d=100.0, elevation_change=-30.0, on_path=True, eta_roughness=1.0, steep_slope_factor=0.85)

    routing = TerrainRoutingService(G)

    # 1. Przed wyliczeniem stałej nie ma jej na krawędzi
    assert routing.EDGE_CONSTANT_ATTR not in G["A"]["B"]

    # 2. Wyliczenie stałej dla pary wierzchołków zapisuje wartość na krawędzi
    const_ab = routing.precompute_edge_constant("A", "B")
    assert const_ab > 0.0
    assert G["A"]["B"][routing.EDGE_CONSTANT_ATTR] == const_ab

    # 3. Wyliczenie stałych dla wszystkich krawędzi
    count = routing.precompute_all_edges()
    assert count == 3
    for u, v in G.edges():
        assert routing.EDGE_CONSTANT_ATTR in G[u][v]

    # 4. Nowa metoda zwraca dokładnie taki sam czas jak wersja legacy dla różnych warunków dynamicznych
    bad_weather = WeatherConditions(rain_mm_h=12.0, snow_cm=25.0, wind_kmh=60.0, visibility_m=30.0)
    extreme_weather = WeatherConditions(snow_cm=50.0, wind_kmh=80.0)

    scenarios = [
        ("A", "B", dict(weather=None, speed_factor=1.0)),
        ("A", "B", dict(weather=bad_weather, speed_factor=0.75)),
        ("B", "C", dict(weather=bad_weather, speed_factor=0.5)),
        ("C", "D", dict(weather=bad_weather, speed_factor=1.2)),
        # Skrajnie wolne warunki (clamping v_eff do 0.05 m/s)
        ("B", "C", dict(weather=extreme_weather, speed_factor=0.2)),
    ]

    for u, v, params in scenarios:
        t_new = routing.get_edge_travel_time(u, v, **params)
        t_legacy = routing.get_edge_travel_time_legacy(u, v, **params)
        assert t_new == pytest.approx(t_legacy, rel=1e-12)


def test_get_edge_travel_time_uses_stored_edge_constant():
    G = nx.DiGraph()
    G.add_edge("X", "Y", distance_2d=100.0, elevation_change=0.0)

    routing = TerrainRoutingService(G)
    routing.precompute_edge_constant("X", "Y")

    # Nadpisujemy stałą na krawędzi, aby zweryfikować że nowa metoda faktycznie z niej korzysta
    G["X"]["Y"][routing.EDGE_CONSTANT_ATTR] = 5.0
    assert routing.get_edge_travel_time("X", "Y") == pytest.approx(5.0)
    assert routing.get_edge_travel_time("X", "Y", speed_factor=2.0) == pytest.approx(2.5)
    assert routing.get_edge_travel_time("X", "Y", weather=WeatherConditions(snow_cm=20.0)) == pytest.approx(10.0)
    assert routing.get_edge_travel_time("X", "Y", edge_constant=4.0, speed_factor=2.0) == pytest.approx(2.0)


def test_graph_terrain_attributes_in_edge_constant():
    G = nx.DiGraph()
    G.add_edge("Trail_A", "Trail_B", distance_2d=100.0, elevation_change=0.0, on_path=True, eta_roughness=1.0)
    G.add_edge("Off_A", "Off_B", distance_2d=100.0, elevation_change=0.0, on_path=False, eta_roughness=2.68)
    G.add_edge(
        "Steep_A", "Steep_B",
        distance_2d=100.0, elevation_change=40.0,
        on_path=False, eta_roughness=2.2, steep_slope_factor=0.55,
    )

    routing = TerrainRoutingService(G)
    routing.precompute_all_edges()

    const_trail = G["Trail_A"]["Trail_B"][routing.EDGE_CONSTANT_ATTR]
    const_off = G["Off_A"]["Off_B"][routing.EDGE_CONSTANT_ATTR]
    assert const_off == pytest.approx(4.0 * const_trail, rel=1e-12)

    weather = WeatherConditions(snow_cm=20.0, wind_kmh=40.0)
    for u, v in [("Trail_A", "Trail_B"), ("Off_A", "Off_B"), ("Steep_A", "Steep_B")]:
        t_new = routing.get_edge_travel_time(u, v, weather=weather, speed_factor=1.15)
        t_legacy = routing.get_edge_travel_time_legacy(u, v, weather=weather, speed_factor=1.15)
        assert t_new == pytest.approx(t_legacy, rel=1e-12)


def test_pickle_save_load_and_routing_service_init(tmp_path):
    import pickle
    from data.mappers.terrain_mapper import TerrainGraphMapper

    mapper = TerrainGraphMapper(metric_crs="EPSG:2180")
    sample_points = [
        {"grid_i": 0, "grid_j": 0, "x": 20.0, "y": 49.5, "z": 800.0, "x_metric": 560000.0, "y_metric": 190000.0},
        {"grid_i": 0, "grid_j": 1, "x": 20.0, "y": 49.51, "z": 810.0, "x_metric": 560000.0, "y_metric": 190100.0},
        {"grid_i": 1, "grid_j": 0, "x": 20.01, "y": 49.5, "z": 850.0, "x_metric": 560100.0, "y_metric": 190000.0},
    ]
    G = mapper.build_network_graph(sample_points, metadata={"area_name": "Gorce Test", "step_meters": 100.0})

    # Sprawdzenie prekomputacji quad_accessible przy budowie grafu (10m/100m = 5.7° <= 15° -> True; 50m/100m = 26.6° > 15° -> False)
    assert G["N_0_0"]["N_0_1"]["quad_accessible"] is True
    assert G["N_0_0"]["N_1_0"]["quad_accessible"] is False

    pkl_file = tmp_path / "gorce_terrain_grid.pkl"
    mapper.save_pickle(G, pkl_file)
    assert pkl_file.is_file()

    # Odczyt bezpośredni przez TerrainGraphMapper.load_pickle
    loaded_G = TerrainGraphMapper.load_pickle(pkl_file)
    assert loaded_G.number_of_nodes() == G.number_of_nodes()
    assert loaded_G.number_of_edges() == G.number_of_edges()
    assert loaded_G.graph["area_name"] == "Gorce Test"

    # Bezpośrednie wczytywanie .pkl w TerrainRoutingService.__init__ (zarówno Path, jak i str)
    routing_from_path = TerrainRoutingService(pkl_file)
    routing_from_str = TerrainRoutingService(str(pkl_file))
    u, v = next(iter(G.edges()))
    assert routing_from_path.get_edge_travel_time(u, v) == pytest.approx(
        routing_from_str.get_edge_travel_time(u, v)
    )
    assert routing_from_path.get_edge_travel_time(u, v) > 0.0

    # Obsługa błędów dla nieistniejącego i niepoprawnego pliku .pkl
    with pytest.raises(FileNotFoundError):
        TerrainRoutingService(tmp_path / "missing.pkl")

    invalid_pkl = tmp_path / "not_a_graph.pkl"
    with open(invalid_pkl, "wb") as f:
        pickle.dump({"not": "a_graph"}, f)
    with pytest.raises(TypeError):
        TerrainRoutingService(invalid_pkl)


def test_prune_disconnected_quad_islands_from_trail_network():
    """
    Weryfikuje, że odizolowane płaskie polany otoczone barierą leśną / stromym żlebem
    (niepołączone z główną siecią szlaków i baz GOPR) otrzymują quad_accessible=False
    i są odrzucane w O(1) przez TerrainRoutingService.
    """
    from data.mappers.terrain_mapper import TerrainGraphMapper

    G = nx.DiGraph()
    # Główna sieć szlaków (z bazą) + przyległa łagodna polana M_Near
    G.add_node("T0", x_metric=0.0, y_metric=0.0, z=800.0, on_path=True, node_type="trail")
    G.add_node("T1", x_metric=100.0, y_metric=0.0, z=805.0, on_path=True, node_type="trail")
    G.add_node("M_Near", x_metric=200.0, y_metric=0.0, z=810.0, on_path=False, node_type="terrain")
    # Bariera gęstego lasu / stromego stoku oddzielająca śródleśną polanę Island_A <-> Island_B
    G.add_node("Island_A", x_metric=300.0, y_metric=0.0, z=860.0, on_path=False, node_type="terrain")
    G.add_node("Island_B", x_metric=400.0, y_metric=0.0, z=862.0, on_path=False, node_type="terrain")

    def add_bi_edge(u, v, dist, dz, on_path, qa):
        G.add_edge(u, v, distance_2d=dist, elevation_change=dz, on_path=on_path, quad_accessible=qa)
        G.add_edge(v, u, distance_2d=dist, elevation_change=-dz, on_path=on_path, quad_accessible=qa)

    add_bi_edge("T0", "T1", 100.0, 5.0, on_path=True, qa=True)
    add_bi_edge("T1", "M_Near", 100.0, 5.0, on_path=False, qa=True)
    # Bariera nieprzejezdna dla quada (stromy stok / gęsty las)
    add_bi_edge("M_Near", "Island_A", 100.0, 50.0, on_path=False, qa=False)
    # Odcięta wyspa płaskiego terenu - lokalnie miała True przed filtrem spójności
    add_bi_edge("Island_A", "Island_B", 100.0, 2.0, on_path=False, qa=True)

    pruned = TerrainGraphMapper._prune_disconnected_quad_edges(G)
    assert pruned == 2

    # Szlak oraz połączona z nim polana zachowują quad_accessible=True
    assert G["T0"]["T1"]["quad_accessible"] is True
    assert G["T1"]["M_Near"]["quad_accessible"] is True
    # Odcięta wyspa ma teraz wyzerowane quad_accessible=False na krawędziach i węzłach
    assert G["Island_A"]["Island_B"]["quad_accessible"] is False
    assert G["Island_B"]["Island_A"]["quad_accessible"] is False
    assert G.nodes["T0"]["quad_accessible"] is True
    assert G.nodes["M_Near"]["quad_accessible"] is True
    assert G.nodes["Island_A"]["quad_accessible"] is False
    assert G.nodes["Island_B"]["quad_accessible"] is False

    routing = TerrainRoutingService(G)
    assert G.graph.get("quad_single_component") is True
    assert routing.is_quad_accessible("T0", "M_Near") is True
    assert routing.is_quad_accessible("T0", "Island_B") is False
    # O(1): oba sprawdzenia is_quad_accessible wykonały się bez ani jednego uruchomienia A*!
    assert routing._find_path_cached.cache_info().currsize == 0
    with pytest.raises(nx.NetworkXNoPath):
        routing.get_path("T0", "Island_B", is_quad=True)
    # Pieszy ratownik nadal dociera na śródleśną polanę bez problemu
    assert routing.get_path("T0", "Island_B", is_quad=False) == ["T0", "T1", "M_Near", "Island_A", "Island_B"]


def test_terrain_routing_default_weather_and_explicit_override():
    """
    Weryfikuje obsługę default_weather (self.weather) w TerrainRoutingService:
    - gdy weather=None, get_edge_travel_time / get_total_time / legacy używają self.weather,
    - jawnie przekazany argument weather=... nadpisuje self.weather.
    """
    G = nx.DiGraph()
    G.add_node("A", x_metric=0.0, y_metric=0.0, z=900.0)
    G.add_node("B", x_metric=100.0, y_metric=0.0, z=900.0)
    G.add_edge("A", "B", distance_2d=100.0, elevation_change=0.0, on_path=True, eta_roughness=1.0)

    ideal = WeatherConditions()
    snow = WeatherConditions(snow_cm=20.0)  # env_modifier = 0.5

    routing_ideal = TerrainRoutingService(G, default_weather=ideal)
    routing_snow = TerrainRoutingService(G, default_weather=snow)

    t_ideal = routing_ideal.get_edge_travel_time("A", "B")
    t_snow_default = routing_snow.get_edge_travel_time("A", "B")
    assert t_snow_default == pytest.approx(t_ideal / 0.5)
    assert routing_snow.get_total_time("A", "B") == pytest.approx(t_snow_default)
    assert routing_snow.get_edge_travel_time_legacy("A", "B") == pytest.approx(t_snow_default)

    # Jawny argument weather nadpisuje domyślną pogodę serwisu
    assert routing_snow.get_edge_travel_time("A", "B", weather=ideal) == pytest.approx(t_ideal)
    assert routing_snow.get_total_time("A", "B", weather=ideal) == pytest.approx(t_ideal)
