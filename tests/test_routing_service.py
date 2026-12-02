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


def test_empty_methods_stubs():
    G = nx.DiGraph()
    G.add_edge("A", "B", distance_2d=100.0, elevation_change=0.0)
    routing = TerrainRoutingService(G)

    # get_path i get_total_time są obecnie puste (zgodnie z poleceniem)
    assert routing.get_path("A", "B") is None
    assert routing.get_total_time("A", "B") is None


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
