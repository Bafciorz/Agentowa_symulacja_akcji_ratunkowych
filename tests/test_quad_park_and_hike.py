"""
Testy jednostkowe i integracyjne Fazy 2:
- filtrowanie krawędzi `quad_accessible == True` w `GorceTrailRoutingService`,
- dwuetapowe planowanie „Park & Hike” w `QuadRoutePlanner` (`dismount_node`, cache `cKDTree`, próg zysku 2.0 min),
- współdzielony `QuadMobilityController` (`quad_capacity = 2`, atomowe pobieranie dla grupy, parkowanie, odbiór i zwrot w bazie),
- integracja SimPy: dojazd quadem do `Kudlon`, parkowanie, podejście piesze do `Dolina_Kamienicy_Wiatrolomy`,
  powrót pieszo po quada, ponowne wsiadanie i zwrot do garażu,
- poprawki `H1` (`PatrolGroup.estimate_eta` z quadem w `Dispatcher`) oraz `M4` (para mieszana ze stałym quadem).
"""

import networkx as nx
import pytest
import simpy

from src.core import (
    Dispatcher,
    Incident,
    PatrolGroup,
    PatrolPolicy,
    Priority,
    QuadMobilityController,
    RescueBase,
    Rescuer,
    RescuerState,
)
from src.routing import (
    GorceTrailRoutingService,
    QuadRouteConfig,
    QuadRoutePlanner,
)


def test_gorce_quad_accessibility_and_path_filtering():
    routing = GorceTrailRoutingService()

    assert routing.is_quad_accessible("Schronisko_Turbacz", "Hala_Dluga") is True
    assert routing.is_quad_accessible("Schronisko_Turbacz", "Kudlon") is True
    assert routing.is_quad_accessible("Schronisko_Turbacz", "Dolina_Kamienicy_Wiatrolomy") is False

    # Ścieżka quadem na szlaku istnieje i ma wyłącznie krawędzie quad_accessible=True
    quad_path = routing.get_path("Schronisko_Turbacz", "Kudlon", is_quad=True)
    assert quad_path[0] == "Schronisko_Turbacz" and quad_path[-1] == "Kudlon"
    for u, v in zip(quad_path[:-1], quad_path[1:]):
        assert routing.graph[u][v]["quad_accessible"] is True

    # Ścieżka quadem poza szlak musi rzucić NetworkXNoPath (spójnie z TerrainRoutingService)
    with pytest.raises(nx.NetworkXNoPath):
        routing.get_path("Schronisko_Turbacz", "Dolina_Kamienicy_Wiatrolomy", is_quad=True)


def test_quad_route_planner_park_and_hike_dismount_at_kudlon():
    routing = GorceTrailRoutingService()
    planner = QuadRoutePlanner()

    # Dojazd do Doliny Kamienicy (poza szlakiem) -> optymalny dismount_node = Kudlon + wyraźny zysk czasowy
    plan = planner.plan_route(
        origin="Schronisko_Turbacz",
        destination="Dolina_Kamienicy_Wiatrolomy",
        routing_service=routing,
        quad_speed_factor=2.6,
        foot_speed_factor=1.0,
    )
    t_foot_only = routing.get_total_time("Schronisko_Turbacz", "Dolina_Kamienicy_Wiatrolomy", speed_factor=1.0)
    assert plan.use_quad is True
    assert plan.dismount_node == "Kudlon"
    assert plan.quad_leg_time_min > 0.0
    assert plan.foot_leg_time_min > 0.0
    assert plan.estimated_total_time_min < t_foot_only - 2.0

    # Z wyłączonym Park & Hike -> brak użycia quada do celu pozaszlakowego
    strict_planner = QuadRoutePlanner(QuadRouteConfig(allow_park_and_hike=False))
    strict_plan = strict_planner.plan_route(
        origin="Schronisko_Turbacz",
        destination="Dolina_Kamienicy_Wiatrolomy",
        routing_service=routing,
        quad_speed_factor=2.6,
        foot_speed_factor=1.0,
    )
    assert strict_plan.use_quad is False
    assert strict_plan.dismount_node is None


def test_quad_mobility_controller_atomic_group_checkout_and_home_return():
    env = simpy.Environment()
    base = RescueBase("Turbacz", "Turbacz", 49.5428, 20.1116, node_id="Schronisko_Turbacz", professionals=4, quads=1)
    base.reset_runtime_resources(env)

    routing = GorceTrailRoutingService()
    planner = QuadRoutePlanner()
    plan = planner.plan_route("Schronisko_Turbacz", "Kudlon", routing, quad_speed_factor=2.6, foot_speed_factor=1.0)

    # 3-osobowa STP wymaga 2 quadów (ceil(3/2)=2); baza ma tylko 1 -> atomowa odmowa bez rozrywania grupy!
    ctrl_stp = QuadMobilityController()
    assert ctrl_stp.required_quads_for_group(1) == 1
    assert ctrl_stp.required_quads_for_group(2) == 1
    assert ctrl_stp.required_quads_for_group(3) == 2
    assert ctrl_stp.required_quads_for_group(4) == 2
    assert ctrl_stp.try_checkout_for_group(base, group_size=3, route_plan=plan) is False
    assert base.available_quads == 1
    assert ctrl_stp.checked_out_quads == 0

    # 2-osobowa dwójka wymaga 1 quada -> sukces!
    ctrl_pair = QuadMobilityController()
    assert ctrl_pair.try_checkout_for_group(base, group_size=2, route_plan=plan) is True
    assert base.available_quads == 0
    assert ctrl_pair.is_mounted is True

    # Parkowanie, brak zwrotu w obcej bazie lub przy zaparkowanym pojeździe, ponowne wsiadanie i zwrot w domu
    ctrl_pair.park_quad("Kudlon")
    assert ctrl_pair.is_mounted is False
    assert ctrl_pair.parked_at_node == "Kudlon"
    assert ctrl_pair.return_quads_to_home_base(base, "Schronisko_Turbacz", "Schronisko_Turbacz") == 0
    assert ctrl_pair.remount_quad("Hala_Dluga") is False
    assert ctrl_pair.remount_quad("Kudlon") is True
    assert ctrl_pair.is_mounted is True
    assert ctrl_pair.parked_at_node is None

    assert ctrl_pair.return_quads_to_home_base(base, "Hala_Dluga", "Schronisko_Turbacz") == 0
    assert ctrl_pair.return_quads_to_home_base(base, "Schronisko_Turbacz", "Schronisko_Turbacz") == 1
    assert base.available_quads == 1


def test_simpy_park_and_hike_full_roundtrip_parks_and_recovers_quad():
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

    r1 = Rescuer(env, "GOPR_1", routing_service=routing, speed_factor=1.0, base=base, quad_speed_factor=2.6)
    r2 = Rescuer(env, "GOPR_2", routing_service=routing, speed_factor=1.0, base=base, quad_speed_factor=2.6)
    dispatcher = Dispatcher(env, [r1, r2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs(disable_quads=False))

    inc = Incident(
        "W_PARK_HIKE",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        priority=Priority.LOW,
        incident_type="MINOR_INJURY",
        rescue_duration=5.0,
    )
    dispatcher.handle_incident(inc)

    # Po 1 min: grupa jedzie razem na 1 wspólnym quadzie
    env.run(until=1.0)
    assert base.available_quads == 0
    assert r1.is_using_quad is True and r2.is_using_quad is True
    assert r1.patrol_group is r2.patrol_group

    # W chwili dotarcia do Doliny (poza szlakiem) quad musi być zaparkowany w Kudłoniu!
    t_quad_leg = routing.get_total_time("Schronisko_Turbacz", "Kudlon", speed_factor=2.6, is_quad=True)
    env.run(until=t_quad_leg + 2.0)
    assert r1.active_quad_controller.parked_at_node == "Kudlon"
    assert r1.is_using_quad is False

    # Po całej akcji para wraca pieszo do Kudłonia, wsiada na quada i oddaje go do garażu w Turbaczu
    env.run(until=300.0)
    assert inc.is_resolved is True
    assert r1.state == RescuerState.IDLE and r2.state == RescuerState.IDLE
    assert r1.current_node == "Schronisko_Turbacz"
    assert base.available_quads == 1


def test_dispatcher_prefers_base_with_quad_in_group_mode_and_preserves_mixed_permanent_quad():
    # Test poprawki H1: Dispatcher w trybie grupowym uwzględnia quada przy porównywaniu ETA baz!
    env = simpy.Environment()
    routing = GorceTrailRoutingService()

    # Stare_Wierchy z quadem vs Przelecz_Knurowska pieszo do celu Hala_Dluga
    base_quad = RescueBase(
        "Stare_Wierchy", "Stare Wierchy", 49.5600, 20.0240, node_id="Stare_Wierchy", professionals=2, quads=1
    )
    base_foot = RescueBase(
        "Przelecz_Knurowska", "Przełęcz Knurowska", 49.5165, 20.1870, node_id="Przelecz_Knurowska", professionals=2, quads=0
    )
    base_quad.reset_runtime_resources(env)
    base_foot.reset_runtime_resources(env)

    q1 = Rescuer(env, "Q1", routing_service=routing, base=base_quad, quad_speed_factor=3.0)
    q2 = Rescuer(env, "Q2", routing_service=routing, base=base_quad, quad_speed_factor=3.0)
    f1 = Rescuer(env, "F1", routing_service=routing, base=base_foot)
    f2 = Rescuer(env, "F2", routing_service=routing, base=base_foot)

    disp = Dispatcher(env, [q1, q2, f1, f2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs(disable_quads=False))
    eta_quad_group = PatrolGroup("P_Q", [q1, q2]).estimate_eta("Hala_Dluga")
    eta_foot_group = PatrolGroup("P_F", [f1, f2]).estimate_eta("Hala_Dluga")
    assert eta_quad_group < eta_foot_group

    inc = Incident("W_QUAD_CHOICE", target_node="Hala_Dluga", priority=Priority.LOW, incident_type="MINOR_INJURY", rescue_duration=5.0)
    disp.handle_incident(inc)
    assert set(inc.assigned_rescuers) == {"Q1", "Q2"}

    # Test poprawki M4: para mieszana (1 permanent quad + 1 pieszy) zachowuje stałego quada (quad_capacity=2)
    env2 = simpy.Environment()
    r_perm = Rescuer(env2, "PERM", base_node="Schronisko_Turbacz", routing_service=routing, has_permanent_quad=True)
    r_foot = Rescuer(env2, "FOOT", base_node="Schronisko_Turbacz", routing_service=routing, has_permanent_quad=False)
    disp2 = Dispatcher(env2, [r_perm, r_foot], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs(disable_quads=False))
    inc2 = Incident("W_MIX", target_node="Hala_Dluga", priority=Priority.LOW, incident_type="MINOR_INJURY", rescue_duration=5.0)
    disp2.handle_incident(inc2)
    env2.run(until=1.0)
    assert r_perm.is_using_quad is True and r_foot.is_using_quad is True


def test_park_and_hike_recovers_quad_even_after_foot_evacuation_to_home_base():
    """
    Regresja wycieku quada: patrol jedzie Park & Hike do Doliny Kamienicy (parkuje quada w Kudłoniu),
    a następnie ewakuuje poszkodowanego w noszach pieszo prosto do własnej bazy macierzystej Turbacz.
    Mimo fizycznego dotarcia do `base_node` patrol musi wrócić po zaparkowanego quada i oddać go do garażu.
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
        stretchers=1,
        has_ambulance_access=True,
    )
    base.reset_runtime_resources(env)

    r1 = Rescuer(env, "GOPR_1", routing_service=routing, base=base, quad_speed_factor=2.6)
    r2 = Rescuer(env, "GOPR_2", routing_service=routing, base=base, quad_speed_factor=2.6)
    disp = Dispatcher(env, [r1, r2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs(disable_quads=False))

    inc = Incident(
        "W_PH_EVAC_HOME",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        priority=Priority.HIGH,
        incident_type="MAJOR_TRAUMA",
        rescue_duration=5.0,
    )
    disp.handle_incident(inc)
    env.run(until=600.0)

    assert inc.is_resolved is True
    assert inc.is_evacuated is True
    assert r1.state == RescuerState.IDLE and r2.state == RescuerState.IDLE
    assert base.available_quads == 1
    assert base.available_stretchers == 1


def test_park_and_hike_home_evacuation_does_not_split_patrol_before_quad_recovery():
    """
    Regresja HIGH #1: gdy patrol (R1, R2) po Park & Hike ewakuuje poszkodowanego pieszo prosto do własnej
    bazy (z quadem zaparkowanym w Kudłoniu), a w bazie czeka R3 i zgłoszenie W2 w kolejce, dyspozytor
    nie rozrywa patrolu ani nie wysyła R2 samotnie po quada — najpierw razem odbierają pojazd!
    """
    env = simpy.Environment()
    routing = GorceTrailRoutingService()
    base = RescueBase(
        "Schronisko_Turbacz", "Turbacz", 49.5428, 20.1116,
        node_id="Schronisko_Turbacz", professionals=3, quads=1, stretchers=1, has_ambulance_access=True,
    )
    base.reset_runtime_resources(env)
    r1 = Rescuer(env, "R1", routing_service=routing, base=base, quad_speed_factor=2.6)
    r2 = Rescuer(env, "R2", routing_service=routing, base=base, quad_speed_factor=2.6)
    r3 = Rescuer(env, "R3", routing_service=routing, base=base, quad_speed_factor=2.6)
    disp = Dispatcher(env, [r1, r2, r3], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs(disable_quads=False))

    inc1 = Incident("W1_PH", target_node="Dolina_Kamienicy_Wiatrolomy", priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=5.0)
    inc2 = Incident("W2_WAIT", target_node="Hala_Dluga", priority=Priority.LOW, incident_type="MINOR_INJURY", rescue_duration=5.0)

    def scenario():
        disp.handle_incident(inc1)
        yield env.timeout(10.0)
        disp.handle_incident(inc2)
        assert inc2 in disp.pending_incidents

    env.process(scenario())
    # Obserwujemy moment zakończenia ewakuacji W1: R1 i R2 muszą wspólnie iść po quada, bez rozbicia na [R3, R1]!
    while not inc1.is_evacuated and env.now < 500.0:
        env.step()
    env.run(until=env.now + 1.0)
    assert r1.patrol_group is r2.patrol_group
    assert r1.state == RescuerState.RETURNING and r2.state == RescuerState.RETURNING
    assert inc2 in disp.pending_incidents  # jeszcze nie podjęte przed odbiorem quada

    env.run(until=900.0)
    assert inc1.is_resolved is True and inc2.is_resolved is True
    assert base.available_quads == 1
    assert base.available_stretchers == 1
    assert all(r.state == RescuerState.IDLE for r in (r1, r2, r3))
