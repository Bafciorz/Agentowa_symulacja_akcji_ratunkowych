"""
Testy jednostkowe i integracyjne Fazy 4:
- `EvacuationPolicy`: klasyfikacja trybu (`NONE` / `STRETCHER` / `ASSISTED_WALK`),
- ścisła reguła 7.2: wybór najbliższej **działającej (`is_active == True`)** placówki z `has_ambulance_access == True`,
  pomijanie nieaktywnych stacji z karetką oraz bezpieczny fallback do `home_base_node`,
- redukcja prędkości Campbell-Sullivan (`0.47x` płasko, `0.35x` dla `|slope| > 0.27`),
- cykl SimPy: `is_resolved` ustawiane przed `EVACUATING`, brak zwrotu noszy/AED w obcej bazie przekazania PRM
  (zwrot dopiero po powrocie do `home_base_node`) oraz wspólny `incident.evacuation_plan` dla podgrup (`M1`).
"""

import networkx as nx
import pytest
import simpy

from src.core import (
    Dispatcher,
    EvacuationMode,
    EvacuationPolicy,
    Incident,
    PatrolPolicy,
    Priority,
    RescueBase,
    Rescuer,
    RescuerState,
)
from src.routing import GorceTrailRoutingService, InjurySeverity, LostPersonCategory, MockRoutingService
from src.sar import LostPerson


def test_evacuation_policy_mode_classification_and_steep_slope_speed():
    policy = EvacuationPolicy()

    inc_minor = Incident("W_MIN", target_node="Hala_Dluga", priority=Priority.LOW, incident_type="MINOR_INJURY")
    inc_major = Incident("W_MAJ", target_node="Hala_Dluga", priority=Priority.HIGH, incident_type="MAJOR_TRAUMA")
    inc_cardiac = Incident("W_CAR", target_node="Hala_Dluga", priority=Priority.CRITICAL, incident_type="CRITICAL_CARDIAC")

    lp_mobile = LostPerson("Hala_Dluga", category=LostPersonCategory.HIKER, injury=InjurySeverity.NONE, energy=1500.0)
    inc_search_walk = Incident("W_SW", target_node="Hala_Dluga", priority=Priority.MEDIUM, incident_type="SEARCH", lost_person=lp_mobile)

    lp_severe = LostPerson("Hala_Dluga", category=LostPersonCategory.HIKER, injury=InjurySeverity.SEVERE, energy=1500.0)
    inc_search_stretcher = Incident("W_SS", target_node="Hala_Dluga", priority=Priority.MEDIUM, incident_type="SEARCH", lost_person=lp_severe)

    routing = GorceTrailRoutingService()
    assert policy.build_evacuation_plan(inc_minor, "Hala_Dluga", "Schronisko_Turbacz", 2, 1.0, [], routing).mode == EvacuationMode.NONE
    assert policy.build_evacuation_plan(inc_major, "Hala_Dluga", "Schronisko_Turbacz", 4, 1.0, [], routing).mode == EvacuationMode.STRETCHER
    assert policy.build_evacuation_plan(inc_cardiac, "Hala_Dluga", "Schronisko_Turbacz", 2, 1.0, [], routing).mode == EvacuationMode.STRETCHER
    assert policy.build_evacuation_plan(inc_search_walk, "Hala_Dluga", "Schronisko_Turbacz", 3, 1.0, [], routing).mode == EvacuationMode.ASSISTED_WALK
    assert policy.build_evacuation_plan(inc_search_stretcher, "Hala_Dluga", "Schronisko_Turbacz", 3, 1.0, [], routing).mode == EvacuationMode.STRETCHER

    # Kinematyka nachylenia Campbell & Sullivan: płasko 0.47x vs stromo (|S| > 0.27) 0.35x
    G = nx.DiGraph()
    G.add_node("A", x_metric=0.0, y_metric=0.0, z=1000.0)
    G.add_node("Flat", x_metric=100.0, y_metric=0.0, z=1005.0)
    G.add_node("Steep", x_metric=100.0, y_metric=0.0, z=1040.0)  # slope = 0.40 > 0.27
    G.add_edge("A", "Flat", distance_2d=100.0, elevation_change=5.0, on_path=True)
    G.add_edge("A", "Steep", distance_2d=100.0, elevation_change=40.0, on_path=True)
    slope_routing = GorceTrailRoutingService(graph=G)

    plan = policy.build_evacuation_plan(inc_major, "A", "A", 4, 1.0, [], slope_routing)
    assert policy.edge_evacuation_speed_factor("A", "Flat", 1.0, plan, slope_routing) == pytest.approx(0.47)
    assert policy.edge_evacuation_speed_factor("A", "Steep", 1.0, plan, slope_routing) == pytest.approx(0.35)


def test_evacuation_selects_only_operating_ambulance_bases_rule_7_2():
    routing = GorceTrailRoutingService()
    policy = EvacuationPolicy()

    # Przelecz_Knurowska jest bliżej Kiczory, ale ma 0 obsady i 0 quadów (is_active == False)!
    inactive_knurowska = RescueBase(
        "Przelecz_Knurowska", "Przełęcz Knurowska", 49.5165, 20.1870,
        node_id="Przelecz_Knurowska", professionals=0, volunteers=0, quads=0, has_ambulance_access=True,
    )
    assert inactive_knurowska.is_active is False

    # Kowaniec jest aktywny i ma dojazd karetki -> to on musi zostać wybrany!
    active_kowaniec = RescueBase(
        "Kowaniec_NowyTarg", "Kowaniec", 49.5080, 20.0610,
        node_id="Kowaniec_NowyTarg", professionals=2, has_ambulance_access=True,
    )
    active_turbacz = RescueBase(
        "Schronisko_Turbacz", "Turbacz", 49.5428, 20.1116,
        node_id="Schronisko_Turbacz", professionals=2, has_ambulance_access=False,
    )

    inc = Incident("W_EVAC", target_node="Kiczora", priority=Priority.HIGH, incident_type="MAJOR_TRAUMA")
    plan = policy.build_evacuation_plan(
        incident=inc,
        current_node="Kiczora",
        home_base_node="Schronisko_Turbacz",
        team_size=2,
        base_team_speed_factor=1.0,
        operating_bases=[inactive_knurowska, active_turbacz, active_kowaniec],
        routing_service=routing,
    )
    assert plan.destination_node == "Kowaniec_NowyTarg"
    assert plan.destination_base_id == "Kowaniec_NowyTarg"

    # Gdy żadna działająca baza nie ma karetki -> fallback do home_base_node
    plan_fallback = policy.build_evacuation_plan(
        incident=inc,
        current_node="Kiczora",
        home_base_node="Schronisko_Turbacz",
        team_size=2,
        base_team_speed_factor=1.0,
        operating_bases=[inactive_knurowska, active_turbacz],
        routing_service=routing,
    )
    assert plan_fallback.destination_node == "Schronisko_Turbacz"
    assert plan_fallback.destination_base_id is None


def test_simpy_foreign_handoff_base_keeps_stretcher_until_home_return():
    """
    Zespół z bazy na Turbaczu (brak dojazdu karetki) zabiera nosze do wypadku na Hali Długiej,
    ewakuuje pacjenta do działającej stacji Przełęcz Knurowska (has_ambulance_access=True),
    NIE oddaje tam noszy (obca stacja) i zwraca nosze dopiero po fizycznym powrocie na Turbacz!
    """
    env = simpy.Environment()
    routing = GorceTrailRoutingService()

    base_turbacz = RescueBase(
        "Schronisko_Turbacz", "Turbacz", 49.5428, 20.1116,
        node_id="Schronisko_Turbacz", professionals=2, stretchers=1, has_ambulance_access=False,
    )
    base_knurowska = RescueBase(
        "Przelecz_Knurowska", "Przełęcz Knurowska", 49.5165, 20.1870,
        node_id="Przelecz_Knurowska", professionals=1, stretchers=1, has_ambulance_access=True,
    )
    base_turbacz.reset_runtime_resources(env)
    base_knurowska.reset_runtime_resources(env)

    r1 = Rescuer(env, "T1", routing_service=routing, base=base_turbacz)
    r2 = Rescuer(env, "T2", routing_service=routing, base=base_turbacz)
    # Jeden dyżurny w Knurowskiej, aby placówka była działająca (ale 1 os. < min_patrol_size=2, więc jedzie Turbacz)
    k1 = Rescuer(env, "K1", routing_service=routing, base=base_knurowska)

    disp = Dispatcher(env, [r1, r2, k1], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs())
    assert {b.base_id for b in disp.get_operating_bases()} == {"Schronisko_Turbacz", "Przelecz_Knurowska"}

    inc = Incident(
        "W_HALA",
        target_node="Hala_Dluga",
        priority=Priority.HIGH,
        incident_type="MAJOR_TRAUMA",
        rescue_duration=5.0,
    )
    disp.handle_incident(inc)

    # Czekamy aż ewakuacja zakończy się na Przełęczy Knurowskiej (is_evacuated=True), zanim wrócą na Turbacz
    while not inc.is_evacuated and env.now < 500.0:
        env.step()

    assert inc.is_resolved is True
    assert inc.resolved_time is not None
    assert inc.evacuation_completed_time is not None
    assert inc.evacuation_completed_time > inc.resolved_time
    assert inc.evacuation_plan.destination_node == "Przelecz_Knurowska"
    # Na Przełęczy Knurowskiej nosze z Turbacza wciąż pozostają przy zespole (nie zostały oddane do obcej bazy!)
    assert base_turbacz.available_stretchers == 0
    assert base_knurowska.available_stretchers == 1

    # Po pełnym powrocie do bazy macierzystej Turbacz nosze wracają na stan magazynu
    env.run(until=1000.0)
    assert r1.state == RescuerState.IDLE and r2.state == RescuerState.IDLE
    assert r1.current_node == "Schronisko_Turbacz"
    assert base_turbacz.available_stretchers == 1
    assert base_knurowska.available_stretchers == 1


def test_simpy_multi_group_stretcher_evacuation_syncs_speed_and_completion():
    """
    Regresja M2: dwie oddzielne dwójki (`2 + 2`) z różnych baz o różnym tempie (1.5x vs 1.0x)
    niosą wspólne nosze w fazie `EVACUATING` z równym tempem najwolniejszego członka (`1.0 * 0.47`)
    i kończą ewakuację w tym samym punkcie czasu, a `is_evacuated` zapala się po dotarciu wszystkich 4 osób.
    """
    from src.routing import MockRoutingService

    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=2.0)

    base_a = RescueBase("B_A", "Baza A", 49.54, 20.11, node_id=0, professionals=2, stretchers=1, has_ambulance_access=True)
    base_b = RescueBase("B_B", "Baza B", 49.55, 20.12, node_id=4, professionals=2, stretchers=1, has_ambulance_access=False)
    base_a.reset_runtime_resources(env)
    base_b.reset_runtime_resources(env)

    # Baza A: szybka para (1.5x); Baza B: wolniejsza para (1.0x)
    a1 = Rescuer(env, "A1", routing_service=routing, base=base_a, speed_factor=1.5)
    a2 = Rescuer(env, "A2", routing_service=routing, base=base_a, speed_factor=1.5)
    b1 = Rescuer(env, "B1", routing_service=routing, base=base_b, speed_factor=1.0)
    b2 = Rescuer(env, "B2", routing_service=routing, base=base_b, speed_factor=1.0)

    disp = Dispatcher(
        env,
        [a1, a2, b1, b2],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_standard(min_patrol_size=2, stretcher_team_size=4, disable_quads=True),
    )

    inc = Incident("W_4OS", target_node=2, priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=5.0)
    disp.handle_incident(inc)

    # Osobne PatrolGroup z obu baz (2 + 2)
    assert set(inc.assigned_rescuers) == {"A1", "A2", "B1", "B2"}
    assert a1.patrol_group is not b1.patrol_group

    # Przechodzimy krok po kroku do momentu is_evacuated == True
    while not inc.is_evacuated and env.now < 200.0:
        env.step()

    assert inc.is_evacuated is True
    assert inc._evacuated_rescuers == {"A1", "A2", "B1", "B2"}
    # Wszystkie 4 osoby dotarły dokładnie do węzła PRM (node 0) z tempem najwolniejszego (1.0 * 0.47):
    # 2 krawędzie * 2.0 min / 0.47 = 8.5106 min po zakończeniu ON_SCENE
    expected_evac_dur = (2 * 2.0) / 0.47
    assert (inc.evacuation_completed_time - inc.resolved_time) == pytest.approx(expected_evac_dur, rel=1e-2)
    assert all(r.current_node == 0 for r in (a1, a2, b1, b2))

    # Po przekazaniu pacjenta obie pary wracają bezpiecznie do własnych baz i oddają nosze
    env.run(until=200.0)
    assert all(r.state == RescuerState.IDLE for r in (a1, a2, b1, b2))
    assert base_a.available_stretchers == 1
    assert base_b.available_stretchers == 1
