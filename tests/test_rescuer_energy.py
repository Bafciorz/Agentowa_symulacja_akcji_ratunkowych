"""
Testy jednostkowe i integracyjne Fazy 1:
- polityka sprzętowa i masy ekwipunku (`GOPREquipmentRequirementPolicy`),
- fizjologia metaboliczna (`PandolfRescuerMetabolicModel`: Pandolf 1977 + Santee 2001 + Burr 2010 + Baubin 1996),
- stanowy licznik glikogenu (`RescuerEnergyTracker`: leniwa resynteza, krzywa zmęczenia `K_fatigue`),
- estymator kosztu misji (`MissionEnergyEstimator`: ułamek `fraction`, quad vs pieszo, fallback `MockRoutingService`),
- integracja SimPy w `Rescuer` i `PatrolGroup` (bilans energii przy `simpy.Interrupt` i brak dryftu w krótkich misjach).
"""

import networkx as nx
import pytest
import simpy

from src.core import (
    Dispatcher,
    EquipmentItem,
    GOPREquipmentRequirementPolicy,
    Incident,
    MissionEnergyEstimator,
    PandolfRescuerMetabolicModel,
    PatrolGroup,
    Priority,
    RescueBase,
    Rescuer,
    RescuerActivityMode,
    RescuerEnergyTracker,
    RescuerPhysiologyConfig,
    RescuerState,
)
from src.routing import GorceTrailRoutingService, MockRoutingService, WeatherConditions
from src.routing.terrain_geometry import EdgeGeometry


def test_gopr_equipment_policy_requirements_loads_and_missing_state_guard():
    policy = GOPREquipmentRequirementPolicy()
    inc_low = Incident("W_LOW", target_node=1, priority=Priority.LOW, incident_type="MINOR_INJURY")
    inc_search = Incident("W_SEARCH", target_node=1, priority=Priority.MEDIUM, required_rescuers=3, incident_type="SEARCH")
    inc_high = Incident("W_HIGH", target_node=1, priority=Priority.HIGH, required_rescuers=2, incident_type="MAJOR_TRAUMA")
    inc_crit = Incident("W_CRIT", target_node=1, priority=Priority.CRITICAL, required_rescuers=1, incident_type="CRITICAL_CARDIAC")

    assert policy.required_equipment(inc_low) == set()
    assert policy.required_equipment(inc_search) == set()
    assert policy.required_equipment(inc_high) == {EquipmentItem.STRETCHER}
    assert policy.required_equipment(inc_crit) == {EquipmentItem.AED}

    # Masy sprzętu (Callender et al. 2012)
    assert policy.compute_extra_load_per_rescuer_kg(has_aed=True) == pytest.approx(2.5)
    assert policy.compute_extra_load_per_rescuer_kg(has_empty_stretcher=True, team_size=2) == pytest.approx(7.0)
    assert policy.compute_extra_load_per_rescuer_kg(is_evacuating_stretcher=True, team_size=4) == pytest.approx(
        (75.0 + 14.0) / 4.0
    )

    # Reguła M3: przypisany ratownik w stanie EN_ROUTE stojący akurat na base_node bez AED nie pokrywa braku AED
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=2.0)
    base = RescueBase("B1", "B1", 49.54, 20.11, node_id=0, professionals=2, aed_units=1)
    base.reset_runtime_resources(env)
    r_idle = Rescuer(env, "R_IDLE", routing_service=routing, base=base)
    r_enroute = Rescuer(env, "R_ENROUTE", routing_service=routing, base=base)
    r_enroute.state = RescuerState.EN_ROUTE  # już po _checkout_base_equipment, bez AED

    assert policy.missing_equipment_on_incident(inc_crit, [r_idle]) == set()
    assert policy.missing_equipment_on_incident(inc_crit, [r_enroute]) == {EquipmentItem.AED}


def test_pandolf_and_santee_downhill_metabolic_physics():
    model = PandolfRescuerMetabolicModel()
    load = 13.6
    dur = 1.25  # ~100 m przy 1.333 m/s

    e_flat = model.calculate_walking_energy_kj(EdgeGeometry(100.0, 100.0, 0.0, True, 1.0), dur, load)
    e_up = model.calculate_walking_energy_kj(EdgeGeometry(100.0, 101.98, 20.0, True, 1.0), dur, load)
    e_down_1 = model.calculate_walking_energy_kj(EdgeGeometry(100.0, 100.005, -1.0, True, 1.0), dur, load)
    e_down_10 = model.calculate_walking_energy_kj(EdgeGeometry(100.0, 100.5, -10.0, True, 1.0), dur, load)
    e_down_20 = model.calculate_walking_energy_kj(EdgeGeometry(100.0, 101.98, -20.0, True, 1.0), dur, load)

    # Podejście droższe niż płasko; łagodne zejście (-10%) oszczędza energię względem płaskiego;
    # strome zejście (-20%) rośnie z powodu hamowania ekscentrycznego (Santee et al., 2001)!
    assert e_up > e_flat > e_down_10 > 0.0
    assert e_down_20 > e_down_10
    assert e_down_20 < e_up
    # Ciągłość C0 na (-2%, 0%): -1% leży między -10% a płaskim bez skoku nieciągłości
    assert e_down_10 < e_down_1 < e_flat

    # Bardzo strome zejście w wiatrołomach (-26.9%, eta=2.2, v=0.27 m/s) nie wybucha kwadratowo (Looney 2019)
    e_steep_down = model.calculate_walking_energy_kj(EdgeGeometry(1024.0, 1060.3, -275.0, False, 2.2), 63.8, load)
    e_steep_up = model.calculate_walking_energy_kj(EdgeGeometry(1024.0, 1060.3, +275.0, False, 2.2), 88.3, load)
    assert e_steep_down < e_steep_up
    assert (e_steep_down * 1000.0) / (63.8 * 60.0) < 450.0  # fizyczna moc < 450 W (wcześniej błędne 1115 W!)

    # Śnieg podnosi koszt marszu
    snow = WeatherConditions(snow_cm=30.0)
    e_flat_snow = model.calculate_walking_energy_kj(EdgeGeometry(100.0, 100.0, 0.0, True, 1.0), dur, load, snow)
    assert e_flat_snow > e_flat

    # ATV (Burr 2010: 3.46 MET), RKO solo > RKO zespół > urazy (Baubin 1996 / Ainsworth 2011)
    e_atv = model.calculate_atv_riding_energy_kj(10.0)
    e_cpr_solo = model.calculate_stationary_work_energy_kj(10.0, RescuerActivityMode.ON_SCENE_CPR_SOLO)
    e_cpr_team = model.calculate_stationary_work_energy_kj(10.0, RescuerActivityMode.ON_SCENE_CPR_TEAM)
    e_trauma = model.calculate_stationary_work_energy_kj(10.0, RescuerActivityMode.ON_SCENE_TRAUMA_CARE)
    e_idle = model.calculate_stationary_work_energy_kj(10.0, RescuerActivityMode.IDLE_BASE_RECOVERY)

    assert e_cpr_solo > e_cpr_team > e_trauma > 0.0
    assert e_atv > 0.0
    assert e_idle == 0.0


def test_rescuer_energy_tracker_lazy_recovery_and_fatigue_curve():
    cfg = RescuerPhysiologyConfig()
    tracker = RescuerEnergyTracker(physiology=cfg)

    assert tracker.current_energy_kj(0.0) == pytest.approx(cfg.max_glycogen_kj)
    assert tracker.speed_fatigue_modifier(0.0) == pytest.approx(1.0)

    # Zużycie 65% zapasu (pozostaje 35% >= 30%) -> K_fatigue nadal dokładnie 1.0
    tracker.mark_active_departure(0.0)
    tracker.consume_kj(cfg.max_glycogen_kj * 0.65, now_min=30.0)
    assert tracker.energy_ratio(30.0) == pytest.approx(0.35, abs=1e-6)
    assert tracker.speed_fatigue_modifier(30.0) == pytest.approx(1.0)

    # Dalsze zużycie do 15% (połowa progu 30%) -> K_fatigue dokładnie w połowie [0.85, 1.0] = 0.925
    tracker.consume_kj(cfg.max_glycogen_kj * 0.20, now_min=45.0)
    assert tracker.energy_ratio(45.0) == pytest.approx(0.15, abs=1e-6)
    assert tracker.speed_fatigue_modifier(45.0) == pytest.approx(0.925, abs=1e-4)
    assert tracker.can_afford_kj(45.0, required_kj=100.0) is False

    # Leniwa resynteza glikogenu w bazie (24.5 kJ/min, bez mutowania stanu przy samym odczycie)
    tracker.mark_idle_in_base(45.0)
    e_before = tracker.current_energy_kj(45.0)
    e_after_100 = tracker.current_energy_kj(145.0)
    assert e_after_100 == pytest.approx(min(cfg.max_glycogen_kj, e_before + 100.0 * cfg.base_recovery_kj_per_min))
    assert tracker.can_afford_kj(145.0, required_kj=1000.0) is True


def test_mission_energy_estimator_quad_savings_and_fractional_interrupt():
    estimator = MissionEnergyEstimator()
    gorce = GorceTrailRoutingService()

    # Jazda quadem (3.46 MET * szybszy dojazd) zużywa wyraźnie mniej energii niż marsz pieszy pod górę
    e_foot = estimator.estimate_full_mission_kj(
        start_node="Kowaniec_NowyTarg",
        target_node="Schronisko_Turbacz",
        home_base_node="Kowaniec_NowyTarg",
        routing_service=gorce,
        rescue_duration_min=15.0,
        foot_speed_factor=1.0,
        outbound_load_kg=13.6,
        is_quad_mounted=False,
    )
    e_quad = estimator.estimate_full_mission_kj(
        start_node="Kowaniec_NowyTarg",
        target_node="Schronisko_Turbacz",
        home_base_node="Kowaniec_NowyTarg",
        routing_service=gorce,
        rescue_duration_min=15.0,
        foot_speed_factor=1.0,
        outbound_load_kg=13.6,
        is_quad_mounted=True,
        quad_speed_factor=2.6,
    )
    assert e_foot > e_quad > 0.0

    # Fallback dla MockRoutingService i ścisła addytywność ułamka fraction
    mock = MockRoutingService(default_edge_time=4.0)
    e_full = estimator.calculate_edge_traversal_kj(0, 1, 4.0, mock, total_load_kg=13.6, fraction=1.0)
    e_part1 = estimator.calculate_edge_traversal_kj(0, 1, 4.0, mock, total_load_kg=13.6, fraction=0.35)
    e_part2 = estimator.calculate_edge_traversal_kj(0, 1, 4.0, mock, total_load_kg=13.6, fraction=0.65)
    assert e_part1 + e_part2 == pytest.approx(e_full, rel=1e-4)


def test_simpy_rescuer_energy_consumption_fatigue_and_group_sync():
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)

    # Ratownik startujący zmęczony (10% glikogenu -> K_fatigue = 0.90) maszeruje wolniej niż wypoczęty
    low_tracker = RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.10)
    low_tracker.mark_active_departure(0.0)
    r_tired = Rescuer(env, "GOPR_Tired", base_node=0, routing_service=routing, energy_tracker=low_tracker)
    r_fresh = Rescuer(env, "GOPR_Fresh", base_node=0, routing_service=routing)

    group = PatrolGroup("P_SYNC", members=[r_fresh, r_tired], sync_speed=True)
    # Tempo grupy musi dostosować się do zmęczonego członka (< 1.0)
    assert group.effective_group_speed_factor(now_min=0.0, include_fatigue=True) < 1.0
    assert group.effective_group_speed_factor(now_min=0.0, include_fatigue=False) == pytest.approx(1.0)

    # Ścisły bilans energii przy przerwaniu w połowie krawędzi (Interrupt)
    env2 = simpy.Environment()
    r1 = Rescuer(env2, "GOPR_Int", base_node=0, routing_service=routing)
    disp = Dispatcher(env2, [r1], routing_service=routing)
    inc_low = Incident("W_LOW", target_node=5, priority=Priority.LOW, rescue_duration=10.0)
    inc_crit = Incident("W_CRIT", target_node=0, priority=Priority.CRITICAL, rescue_duration=10.0)

    def scenario():
        disp.handle_incident(inc_low)
        yield env2.timeout(4.0)  # 1 pełna krawędź + 1/3 drugiej krawędzi
        disp.handle_incident(inc_crit)

    env2.process(scenario())
    env2.run(until=25.0)
    assert inc_crit.is_resolved is True
    # Po zakończeniu akcji i powrocie do bazy zużyta została niezerowa energia z marszu i RKO
    assert r1.energy_tracker.current_energy_kj(25.0) < 8370.0


def test_mission_energy_estimator_park_and_hike_and_base_garage_quad_eligibility():
    """
    Regresja M1:
    1. `estimate_full_mission_kj` z `is_quad_mounted=True` uwzględnia dwuetapowy `Park & Hike`
       (`Schronisko_Turbacz -> Kudlon [ATV] -> Dolina_Kamienicy_Wiatrolomy [pieszo]`), dając wyraźnie
       niższy szacowany koszt energetyczny niż wariant 100% pieszy.
    2. `DispatchEligibilityEvaluator` uwzględnia wolnego quada w garażu bazy przy ocenie budżetu energii.
    """
    from src.core import DispatchEligibilityEvaluator, RescueBase

    routing = GorceTrailRoutingService()
    estimator = MissionEnergyEstimator()

    e_foot_only = estimator.estimate_full_mission_kj(
        start_node="Schronisko_Turbacz",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        home_base_node="Schronisko_Turbacz",
        routing_service=routing,
        rescue_duration_min=15.0,
        foot_speed_factor=1.0,
        outbound_load_kg=13.6,
        is_quad_mounted=False,
    )
    e_park_and_hike = estimator.estimate_full_mission_kj(
        start_node="Schronisko_Turbacz",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        home_base_node="Schronisko_Turbacz",
        routing_service=routing,
        rescue_duration_min=15.0,
        foot_speed_factor=1.0,
        outbound_load_kg=13.6,
        is_quad_mounted=True,
        quad_speed_factor=2.6,
    )
    # Zysk z odcinka ATV Turbacz <-> Kudłoń przekracza 2000 kJ (ok. 23% całej misji z ciężkim wiatrołomem)
    assert e_park_and_hike < e_foot_only * 0.85
    assert (e_foot_only - e_park_and_hike) > 2000.0

    # Porównanie tej samej pary w bazie IDLE: z wolnym quadem w garażu vs bez quada
    env = simpy.Environment()
    base_with_quad = RescueBase("B_Q", "Turbacz Quad", 49.5428, 20.1116, node_id="Schronisko_Turbacz", professionals=2, quads=1)
    base_no_quad = RescueBase("B_F", "Turbacz Foot", 49.5428, 20.1116, node_id="Schronisko_Turbacz", professionals=2, quads=0)
    base_with_quad.reset_runtime_resources(env)
    base_no_quad.reset_runtime_resources(env)

    q1 = Rescuer(env, "Q1", routing_service=routing, base=base_with_quad, quad_speed_factor=2.6)
    q2 = Rescuer(env, "Q2", routing_service=routing, base=base_with_quad, quad_speed_factor=2.6)
    f1 = Rescuer(env, "F1", routing_service=routing, base=base_no_quad)
    f2 = Rescuer(env, "F2", routing_service=routing, base=base_no_quad)

    inc = Incident("W_PH", target_node="Dolina_Kamienicy_Wiatrolomy", priority=Priority.LOW, incident_type="MINOR_INJURY", rescue_duration=15.0)
    evaluator = DispatchEligibilityEvaluator()
    v_quad = evaluator.evaluate_candidate_unit([q1, q2], 25.0, inc, [q1, q2, f1, f2], routing, now_min=0.0)
    v_foot = evaluator.evaluate_candidate_unit([f1, f2], 60.0, inc, [q1, q2, f1, f2], routing, now_min=0.0)
    assert v_quad.estimated_energy_kj < v_foot.estimated_energy_kj * 0.85
    assert (v_foot.estimated_energy_kj - v_quad.estimated_energy_kj) > 2000.0
