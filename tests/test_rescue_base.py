import networkx as nx
import pytest
import simpy

from src.core import (
    Dispatcher,
    Incident,
    Priority,
    RescueBase,
    RescueBaseCatalog,
    Rescuer,
    RescuerState,
    wgs84_to_epsg2180,
)
from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation
from src.routing import (
    GorceTrailRoutingService,
    MockRoutingService,
    QuadRouteConfig,
    QuadRoutePlanner,
    build_gorce_trails_graph,
)


def test_default_candidate_bases_catalog_and_subset_selection():
    """
    Weryfikacja katalogu lokalizacji kandydujących w Gorcach:
    - poprawne wczytanie 14 realnych punktów z config/candidate_bases.json,
    - podział na obecne stacje GOPR (Status Quo) i punkty z dojazdem karetki PRM,
    - wybór podzbioru K <= P_max baz dla optymalizatora oraz blokada spoza katalogu.
    """
    catalog = RescueBaseCatalog.load_default()
    assert len(catalog) == 14
    assert "Schronisko_Turbacz" in catalog
    assert "Przelecz_Knurowska" in catalog
    assert "Gorc_Wieza" in catalog

    status_quo = catalog.current_gopr_bases()
    assert {b.base_id for b in status_quo} == {
        "Schronisko_Turbacz",
        "CSR_Rabka",
        "Stare_Wierchy",
        "Kowaniec_NowyTarg",
    }

    handoff_ids = {b.base_id for b in catalog.ambulance_handoff_bases()}
    assert "Przelecz_Knurowska" in handoff_ids
    assert "Schronisko_Turbacz" not in handoff_ids

    chosen = catalog.select_bases(
        ["Schronisko_Turbacz", "Przelecz_Knurowska", "Koninki_Poreba"],
        max_active_bases=3,
    )
    assert [b.base_id for b in chosen] == [
        "Schronisko_Turbacz",
        "Przelecz_Knurowska",
        "Koninki_Poreba",
    ]

    with pytest.raises(ValueError):
        catalog.select_bases(
            ["Schronisko_Turbacz", "CSR_Rabka", "Kowaniec_NowyTarg", "Gorc_Wieza"],
            max_active_bases=3,
        )

    with pytest.raises(KeyError):
        catalog.select_bases(["Losowy_Krzak_W_Lesie"])


def test_base_constraints_validation_and_clamping():
    """
    Weryfikacja ograniczeń fizycznych lokalizacji wysokogórskich (brak ochotników z domu,
    limity max_staff i max_quads) oraz rzutowania clamp_allocation() dla operatorów mutacji.
    """
    catalog = RescueBaseCatalog.load_default()
    turbacz = catalog["Schronisko_Turbacz"]
    assert turbacz.allow_volunteers is False

    invalid_turbacz = turbacz.with_staffing(professionals=5, volunteers=3, quads=4, clamp=False)
    violations = invalid_turbacz.validate_allocation()
    assert len(violations) == 3  # ochotnicy na szczycie + przekroczenie max_staff + przekroczenie max_quads

    with pytest.raises(ValueError):
        catalog.build_configuration({"Schronisko_Turbacz": {"professionals": 2, "volunteers": 2}})

    clamped = catalog.build_configuration(
        {"Schronisko_Turbacz": {"professionals": 5, "volunteers": 3, "quads": 4}},
        clamp=True,
    )[0]
    assert clamped.volunteers == 0
    assert clamped.professionals == 5
    assert clamped.quads == turbacz.max_quads
    assert clamped.validate_allocation() == []


def test_kdtree_snapping_to_metric_dem_grid_prefers_trails():
    """
    Weryfikacja przypinania bazy po GPS (EPSG:2180) do siatki 100 m:
    baza powinna przykleić się do najbliższego węzła leżącego na szlaku (on_path=True),
    omijając bliższy węzeł leśny bez szlaku.
    """
    tx, ty = wgs84_to_epsg2180(20.1116, 49.5428)

    G = nx.DiGraph()
    # Węzeł w lesie bardzo blisko (10 m), ale poza szlakiem
    G.add_node("N_forest", x_metric=tx + 10.0, y_metric=ty, z=1280.0, is_trail=False)
    # Węzeł szlakowy nieco dalej (65 m), ale z krawędzią on_path=True
    G.add_node("N_trail_1", x_metric=tx + 65.0, y_metric=ty, z=1283.0)
    G.add_node("N_trail_2", x_metric=tx + 165.0, y_metric=ty, z=1275.0)
    G.add_edge("N_trail_1", "N_trail_2", on_path=True, distance_2d=100.0)
    G.add_edge("N_forest", "N_trail_1", on_path=False, distance_2d=55.0)

    base = RescueBase(
        base_id="Test_Turbacz",
        name="Test Turbacz",
        lat=49.5428,
        lon=20.1116,
    )
    snapped_node = base.snap_to_graph(G, prefer_trails=True)
    assert snapped_node == "N_trail_1"
    assert base.snap_distance_m == pytest.approx(65.0, abs=1.0)


def test_shared_garage_quad_checkout_and_return_in_simpy():
    """
    Weryfikacja współdzielonego sprzętu w garażu bazy (SimPy DES):
    - W bazie stacjonuje 2 ratowników pieszych (speed=1.0) oraz 1 quad w garażu (quad_speed=3.0).
    - Do 1. wypadku pierwszy ratownik pobiera quada (jedzie 3x szybciej, garaż pusty: available_quads=0).
    - Do 2. wypadku (chwilę później) drugi ratownik z tej samej bazy musi iść pieszo (speed=1.0).
    - Po powrocie pierwszego ratownika do bazy quad wraca do garażu (available_quads=1).
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)

    base = RescueBase(
        base_id="Kowaniec",
        name="Kowaniec",
        lat=49.5080,
        lon=20.0610,
        node_id=0,
        professionals=2,
        quads=1,
    )
    base.reset_runtime_resources(env)

    r1 = Rescuer(env, "GOPR_1", routing_service=routing, speed_factor=1.0, base=base, quad_speed_factor=3.0)
    r2 = Rescuer(env, "GOPR_2", routing_service=routing, speed_factor=1.0, base=base, quad_speed_factor=3.0)
    dispatcher = Dispatcher(env, [r1, r2], routing_service=routing)

    inc1 = Incident("W_1", target_node=3, priority=Priority.MEDIUM, rescue_duration=5.0)
    inc2 = Incident("W_2", target_node=3, priority=Priority.MEDIUM, rescue_duration=5.0)

    def scenario():
        dispatcher.handle_incident(inc1)
        yield env.timeout(0.5)
        dispatcher.handle_incident(inc2)

    env.process(scenario())

    # W t=1.0: r1 jedzie quadem (0->3: 3 krawędzie * (3.0 / 3.0) = 3.0 min), r2 idzie pieszo (9.0 min)
    env.run(until=1.0)
    assert base.available_quads == 0
    assert r1.is_using_quad is True
    assert r2.is_using_quad is False

    # W t=3.1: r1 jest już na miejscu wypadku (dotarł w 3.0 min), a r2 wciąż idzie pieszo!
    env.run(until=3.1)
    assert r1.state == RescuerState.ON_SCENE
    assert r2.state == RescuerState.EN_ROUTE

    # r1 kończy w 3.0 + 5.0 = 8.0 min i wraca quadem 3.0 min -> w t=11.1 jest w bazie i oddał quada!
    env.run(until=11.2)
    assert r1.state == RescuerState.IDLE
    assert r1.is_using_quad is False
    assert base.available_quads == 1


def test_simulation_runner_with_selected_candidate_bases():
    """
    Weryfikacja uruchomienia ewaluatora optymalizacyjnego bezpośrednio na liście
    wybranych obiektów RescueBase z katalogu kandydatów.
    """
    catalog = RescueBaseCatalog.load_default()
    catalog.snap_all_to_graph(build_gorce_trails_graph())

    selected_bases = catalog.build_configuration(
        {
            "Schronisko_Turbacz": {"professionals": 2, "quads": 1},
            "Przelecz_Knurowska": {"professionals": 1, "volunteers": 1},
            "Kowaniec_NowyTarg": {"professionals": 1, "quads": 1},
        },
        max_active_bases=3,
    )

    dataset = BenchmarkDataset.generate(num_incidents=6, seed=21, peak_mean=12.0)
    results = run_simulation_evaluation(allocation=selected_bases, benchmark_incidents=dataset)

    assert results.total_incidents == 6
    assert results.resolved_count >= 1
    assert set(results.allocation.keys()) == {
        "Schronisko_Turbacz",
        "Przelecz_Knurowska",
        "Kowaniec_NowyTarg",
    }
    expected_fixed_cost = sum(b.fixed_cost for b in selected_bases if b.is_active)
    assert results.total_fixed_cost == pytest.approx(expected_fixed_cost)


def test_stretcher_and_aed_checkout_and_return_in_simpy():
    """
    Weryfikacja pobierania i zwrotu noszy alpejskich (HIGH / 2 ratowników) oraz defibrylatora AED (CRITICAL):
    - Dla wypadku HIGH zespół 2 ratowników z tej samej bazy pobiera 1 komplet noszy i oddaje po powrocie.
    - Dla wypadku CRITICAL ratownik pobiera 1 defibrylator AED i oddaje po powrocie do bazy.
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=2.0)

    base = RescueBase(
        base_id="Turbacz_Test",
        name="Turbacz Test",
        lat=49.5428,
        lon=20.1116,
        node_id=0,
        professionals=3,
        quads=0,
        stretchers=2,
        aed_units=1,
    )
    assert base.aed == 1
    base.reset_runtime_resources(env)

    r1 = Rescuer(env, "GOPR_1", routing_service=routing, speed_factor=1.0, base=base)
    r2 = Rescuer(env, "GOPR_2", routing_service=routing, speed_factor=1.0, base=base)
    r3 = Rescuer(env, "GOPR_3", routing_service=routing, speed_factor=1.0, base=base)
    dispatcher = Dispatcher(env, [r1, r2, r3], routing_service=routing)

    inc_high = Incident("W_HIGH", target_node=2, priority=Priority.HIGH, required_rescuers=2, rescue_duration=6.0)
    inc_crit = Incident("W_CRIT", target_node=2, priority=Priority.CRITICAL, required_rescuers=1, rescue_duration=4.0)

    dispatcher.handle_incident(inc_high)
    dispatcher.handle_incident(inc_crit)

    # W t=1.0: zespół HIGH pobrał dokładnie 1 nosze (zostało 1), ratownik CRITICAL pobrał 1 AED (zostało 0)
    env.run(until=1.0)
    assert base.available_stretchers == 1
    assert base.available_aed == 0
    assert sum(1 for r in (r1, r2, r3) if r.has_stretcher) == 1
    assert sum(1 for r in (r1, r2, r3) if r.has_aed) == 1

    # Po zakończeniu obu akcji i powrocie do bazy cały sprzęt wraca do magazynu
    env.run(until=25.0)
    assert inc_high.is_resolved is True
    assert inc_crit.is_resolved is True
    assert base.available_stretchers == 2
    assert base.available_aed == 1
    assert all(not r.has_stretcher and not r.has_aed for r in (r1, r2, r3))


def test_quad_not_checked_out_for_non_quad_accessible_destination():
    """
    Weryfikacja reguły z DECYZJE_ARCHITEKTONICZNE.md:
    - Ratownik pobiera quada z garażu tylko wtedy, gdy cel jest osiągalny po krawędziach quad_accessible / on_path.
    - Dla wypadku poza szlakiem (Dolina_Kamienicy_Wiatrolomy, on_path=False) quad pozostaje w garażu.
    - Dla wypadku na szlaku (Hala_Dluga, on_path=True) ratownik pobiera quada.
    """
    env = simpy.Environment()
    routing = GorceTrailRoutingService()

    base = RescueBase(
        base_id="Schronisko_Turbacz",
        name="Schronisko PTTK Turbacz",
        lat=49.5428,
        lon=20.1116,
        node_id="Schronisko_Turbacz",
        professionals=2,
        quads=1,
    )
    base.reset_runtime_resources(env)

    # Tryb bez Park & Hike (strict quad_accessible do samego celu; Park & Hike testowany osobno w test_quad_park_and_hike.py)
    strict_planner = QuadRoutePlanner(QuadRouteConfig(allow_park_and_hike=False))
    r_offtrail = Rescuer(
        env,
        "GOPR_Offtrail",
        routing_service=routing,
        speed_factor=1.0,
        base=base,
        quad_speed_factor=2.6,
        quad_route_planner=strict_planner,
    )
    r_trail = Rescuer(
        env,
        "GOPR_Trail",
        routing_service=routing,
        speed_factor=1.0,
        base=base,
        quad_speed_factor=2.6,
        quad_route_planner=strict_planner,
    )

    # 1. Wypadek poza szlakiem -> quad nie może zostać pobrany
    inc_offtrail = Incident(
        "W_OFFTRAIL",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        priority=Priority.MEDIUM,
        rescue_duration=5.0,
    )
    r_offtrail.assign_incident(inc_offtrail)
    env.run(until=1.0)
    assert r_offtrail.is_using_quad is False
    assert base.available_quads == 1

    # 2. Wypadek na szlaku -> drugi ratownik pobiera wolnego quada z garażu
    inc_trail = Incident(
        "W_TRAIL",
        target_node="Hala_Dluga",
        priority=Priority.MEDIUM,
        rescue_duration=5.0,
    )
    r_trail.assign_incident(inc_trail)
    env.run(until=2.0)
    assert r_trail.is_using_quad is True
    assert base.available_quads == 0


def test_simulation_runner_resnaps_bases_from_foreign_graph():
    """
    Weryfikacja, że run_simulation_evaluation automatycznie ponownie przypina bazę RescueBase,
    jeśli jej dotychczasowe node_id pochodziło z innego grafu (np. siatki DEM 100 m).
    """
    catalog = RescueBaseCatalog.load_default()
    selected_bases = catalog.build_configuration(
        {"Schronisko_Turbacz": {"professionals": 2, "quads": 1}},
        max_active_bases=1,
    )
    # Symulujemy node_id z innego grafu (np. siatki DEM 100 m)
    selected_bases[0].node_id = "N_999_999"

    dataset = BenchmarkDataset.generate(num_incidents=3, seed=7, peak_mean=10.0)
    results = run_simulation_evaluation(allocation=selected_bases, benchmark_incidents=dataset)

    assert results.total_incidents == 3
    assert results.resolved_count >= 1
    assert "Schronisko_Turbacz" in results.allocation
    assert results.total_fixed_cost == pytest.approx(selected_bases[0].fixed_cost)
