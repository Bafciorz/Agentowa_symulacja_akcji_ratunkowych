import pytest
import simpy

from src.core import (
    Dispatcher,
    Incident,
    PatrolGroup,
    PatrolPolicy,
    Priority,
    RescueBase,
    RescueBaseCatalog,
    Rescuer,
    RescuerState,
)
from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation
from src.routing import MockRoutingService, build_gorce_trails_graph


def test_gopr_standard_policy_sizing_and_stp_pod_multiplier():
    """
    Weryfikacja procedur Grupy Podhalańskiej GOPR w PatrolPolicy.gopr_standard():
    - LOW / CRITICAL -> min. dwójka ratownicza (2 os.),
    - SEARCH -> Szybka Trójka Poszukiwawcza STP (3 os., mnożnik POD = 1.30x),
    - HIGH -> zespół noszowy (4 os.).
    """
    policy = PatrolPolicy.gopr_standard()
    assert policy.min_patrol_size == 2
    assert policy.allow_solo_departure is False
    assert policy.disable_quads is True

    inc_low = Incident("W_LOW", target_node=3, priority=Priority.LOW, required_rescuers=1, incident_type="MINOR_INJURY")
    inc_crit = Incident("W_CRIT", target_node=3, priority=Priority.CRITICAL, required_rescuers=1, incident_type="CRITICAL_CARDIAC")
    inc_search = Incident("W_SAR", target_node=3, priority=Priority.MEDIUM, required_rescuers=1, incident_type="SEARCH")
    inc_high = Incident("W_HIGH", target_node=3, priority=Priority.HIGH, required_rescuers=2, incident_type="MAJOR_TRAUMA")

    assert policy.effective_required_rescuers(inc_low) == 2
    assert policy.effective_required_rescuers(inc_crit) == 2
    assert policy.effective_required_rescuers(inc_search) == 3
    assert policy.effective_required_rescuers(inc_high) == 4

    env = simpy.Environment()
    routing = MockRoutingService()
    r1 = Rescuer(env, "R1", base_node=0, routing_service=routing, speed_factor=1.2)
    r2 = Rescuer(env, "R2", base_node=0, routing_service=routing, speed_factor=1.1)
    r3 = Rescuer(env, "R3", base_node=0, routing_service=routing, speed_factor=1.0)

    stp = PatrolGroup("PATROL_STP", members=[r1, r2, r3], sync_speed=True)
    assert stp.size == 3
    assert stp.group_speed_factor == pytest.approx(1.0)
    assert stp.search_pod_multiplier == pytest.approx(1.30)


def test_no_solo_departure_when_only_one_rescuer_is_free():
    """
    Zasada BHP dwójki ratowniczej: gdy w całej bazie wolny jest tylko 1 ratownik,
    nie wychodzi samotnie w góry — zgłoszenie czeka w kolejce do skompletowania pary.
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)

    r1 = Rescuer(env, "GOPR_1", base_node=0, routing_service=routing)
    r2 = Rescuer(env, "GOPR_2", base_node=0, routing_service=routing)
    r3 = Rescuer(env, "GOPR_3", base_node=0, routing_service=routing)

    dispatcher = Dispatcher(
        env,
        [r1, r2, r3],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_pairs(min_patrol_size=2, disable_quads=True),
    )

    inc1 = Incident("W_1", target_node=2, priority=Priority.LOW, required_rescuers=1, rescue_duration=10.0)
    inc2 = Incident("W_2", target_node=3, priority=Priority.LOW, required_rescuers=1, rescue_duration=10.0)

    def scenario():
        dispatcher.handle_incident(inc1)  # Pobiera parę [GOPR_1, GOPR_2]; zostaje samotny GOPR_3
        yield env.timeout(1.0)
        dispatcher.handle_incident(inc2)  # GOPR_3 NIE może wyjść sam!

    env.process(scenario())
    env.run(until=2.0)

    # W t=2.0: para idzie do W_1, a GOPR_3 siedzi bezpiecznie w bazie (IDLE), W_2 czeka w kolejce
    assert len(inc1.assigned_rescuers) == 2
    assert len(inc2.assigned_rescuers) == 0
    assert inc2 in dispatcher.pending_incidents
    assert r3.state == RescuerState.IDLE

    # Po zakończeniu W_1 (6 min dojście + 10 min akcja = 16.0 min), para z W_1 może podjąć W_2 razem!
    env.run(until=50.0)
    assert inc1.is_resolved is True
    assert inc2.is_resolved is True


def test_prefer_same_base_synced_departure_and_synced_speed():
    """
    Weryfikacja:
    1. Baza A (węzeł 0) jest bliżej celu (węzeł 1), ale ma tylko 1 ratownika.
       Baza B (węzeł 3) ma pełną parę: zawodowego (speed=1.5) i ochotnika (speed=1.0, mob=5.0 min).
    2. Dyspozytor wybiera zwartą parę z Bazy B zamiast samotnego ratownika z Bazy A.
    3. Zawodowy czeka 5.0 min zbiórki w bazie na ochotnika, a następnie obaj idą równym
       tempem najwolniejszego (1.0x): 2 krawędzie * 3.0 min = 6.0 min -> obaj docierają w t=11.0 min!
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)

    r_solo = Rescuer(env, "GOPR_Solo_A", base_node=0, routing_service=routing, speed_factor=1.5, is_volunteer=False)
    r_pro = Rescuer(env, "GOPR_Pro_B", base_node=3, routing_service=routing, speed_factor=1.5, is_volunteer=False)
    r_vol = Rescuer(env, "GOPR_Vol_B", base_node=3, routing_service=routing, speed_factor=1.0, is_volunteer=True)

    dispatcher = Dispatcher(
        env,
        [r_solo, r_pro, r_vol],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_pairs(min_patrol_size=2, disable_quads=True),
    )

    inc = Incident("W_Para_B", target_node=1, priority=Priority.LOW, required_rescuers=1, rescue_duration=10.0)
    dispatcher.handle_incident(inc)

    # Podczas zbiórki (t=3.0): obaj z bazy B są w MOBILIZING, samotny z bazy A zostaje IDLE
    env.run(until=3.0)
    assert r_solo.state == RescuerState.IDLE
    assert r_pro.state == RescuerState.MOBILIZING
    assert r_vol.state == RescuerState.MOBILIZING
    assert r_pro.patrol_group is not None
    assert r_pro.patrol_group is r_vol.patrol_group

    # W t=10.9 (0.1 min przed dotarciem): obaj nadal EN_ROUTE razem (zawodowy nie wyprzedził ochotnika!)
    env.run(until=10.9)
    assert r_pro.state == RescuerState.EN_ROUTE
    assert r_vol.state == RescuerState.EN_ROUTE

    # W t=11.1 (5.0 mob + 6.0 marsz = 11.0 min): obaj jednocześnie ON_SCENE
    env.run(until=11.1)
    assert r_pro.state == RescuerState.ON_SCENE
    assert r_vol.state == RescuerState.ON_SCENE
    assert inc.first_arrival_time == pytest.approx(11.0)

    # Po akcji (11 + 10 = 21) i wspólnym powrocie (6 min -> 27.0): obaj wracają razem do IDLE
    env.run(until=27.2)
    assert inc.is_resolved is True
    assert r_pro.state == RescuerState.IDLE
    assert r_vol.state == RescuerState.IDLE
    assert r_pro.patrol_group is None
    assert r_vol.patrol_group is None


def test_group_preemption_redirects_entire_pair_atomically():
    """
    Weryfikacja wywłaszczania Triage w trybie dwójki ratowniczej:
    dyspozytor nie rozrywa pary w połowie szlaku, lecz przekierowuje całą dwójkę razem do CRITICAL.
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)

    r1 = Rescuer(env, "GOPR_1", base_node=0, routing_service=routing, speed_factor=1.0)
    r2 = Rescuer(env, "GOPR_2", base_node=0, routing_service=routing, speed_factor=1.0)
    dispatcher = Dispatcher(
        env,
        [r1, r2],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_pairs(min_patrol_size=2, disable_quads=True),
    )

    inc_low = Incident("W_Kostka", target_node=5, priority=Priority.LOW, required_rescuers=1, rescue_duration=10.0)
    inc_crit = Incident("W_NZK", target_node=0, priority=Priority.CRITICAL, required_rescuers=1, rescue_duration=10.0)

    def scenario():
        dispatcher.handle_incident(inc_low)
        yield env.timeout(4.0)  # Po 4 min marszu (węzeł 1 + 1/3 krawędzi 1->2) wpływa NZK w węźle 0!
        dispatcher.handle_incident(inc_crit)

    env.process(scenario())
    env.run(until=4.5)

    # Cała para została przekierowana razem do W_NZK; W_Kostka wróciła do kolejki z 0 przypisanych osób
    assert r1.current_incident is inc_crit
    assert r2.current_incident is inc_crit
    assert r1.patrol_group is not None and r1.patrol_group is r2.patrol_group
    assert inc_low.assigned_rescuers == []
    assert inc_low in dispatcher.pending_incidents

    # Zawrót trwa dokładnie 4.0 min -> obaj docierają z powrotem do węzła 0 w t=8.0 min
    env.run(until=8.1)
    assert r1.state == RescuerState.ON_SCENE
    assert r2.state == RescuerState.ON_SCENE
    assert inc_crit.first_arrival_time == pytest.approx(8.0)


def test_disable_quads_and_simulation_runner_integration():
    """
    Weryfikacja:
    1. disable_quads=True blokuje pobieranie quadów z garażu bazy (czysty model pieszy).
    2. run_simulation_evaluation obsługuje patrol_policy (w tym Szybką Trójkę STP i zespoły noszowe).
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)
    base = RescueBase(
        base_id="Baza_Test",
        name="Baza Test",
        lat=49.5428,
        lon=20.1116,
        node_id=0,
        professionals=2,
        quads=2,
    )
    base.reset_runtime_resources(env)

    r1 = Rescuer(env, "P1", routing_service=routing, speed_factor=1.0, base=base)
    r2 = Rescuer(env, "P2", routing_service=routing, speed_factor=1.0, base=base)
    dispatcher = Dispatcher(
        env,
        [r1, r2],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_pairs(min_patrol_size=2, disable_quads=True),
    )

    inc = Incident("W_Foot", target_node=2, priority=Priority.LOW, rescue_duration=5.0)
    dispatcher.handle_incident(inc)
    env.run(until=2.0)

    assert base.available_quads == 2  # Żaden quad nie został pobrany
    assert r1.is_using_quad is False
    assert r2.is_using_quad is False

    # Test end-to-end w simulation_runner na grafie Gorców z katalogiem baz i polityką par pieszych
    catalog = RescueBaseCatalog.load_default()
    catalog.snap_all_to_graph(build_gorce_trails_graph())
    bases = catalog.build_configuration(
        {
            "Schronisko_Turbacz": {"professionals": 4},
            "Kowaniec_NowyTarg": {"professionals": 2, "volunteers": 2},
        }
    )
    dataset = BenchmarkDataset.generate(num_incidents=6, seed=42, peak_mean=25.0)
    res_pairs = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        patrol_policy=PatrolPolicy.gopr_standard(
            min_patrol_size=2,
            search_team_size=3,
            stretcher_team_size=4,
            disable_quads=True,
        ),
    )
    assert res_pairs.total_incidents == 6
    assert res_pairs.resolved_count >= 1


def test_field_patrol_is_not_split_unsafely_during_return_or_preemption():
    """
    Regresja H3:
    1. Trzyosobowa grupa STP w stanie `RETURNING` na szlaku przekierowana do `MINOR_INJURY` (needed=2)
       nie zostawia samotnego 3. ratownika w górach — cała trójka przekierowuje się wspólnie.
    2. Czteroosobowy zespół z wypożyczonymi quadami i noszami wywłaszczony w trakcie `EN_ROUTE` przez
       `CRITICAL_CARDIAC` (needed=2) jest przekierowywany atomowo jako całość, zachowując kontroler quadów
       i zwracając wszystkie zasoby po powrocie do bazy.
    """
    # Scenariusz 1: 3-os. STP wraca ze szlaku -> nowy wypadek LOW (needed=2)
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)
    r1 = Rescuer(env, "STP_1", base_node=0, routing_service=routing)
    r2 = Rescuer(env, "STP_2", base_node=0, routing_service=routing)
    r3 = Rescuer(env, "STP_3", base_node=0, routing_service=routing)
    disp = Dispatcher(
        env,
        [r1, r2, r3],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_standard(min_patrol_size=2, search_team_size=3, disable_quads=True),
    )

    inc_first = Incident("W_LOW_3", target_node=4, priority=Priority.LOW, required_rescuers=3, incident_type="MINOR_INJURY", rescue_duration=5.0)
    inc_low = Incident("W_LOW_2", target_node=3, priority=Priority.LOW, incident_type="MINOR_INJURY", rescue_duration=5.0)

    def scenario_return():
        disp.handle_incident(inc_first)
        # 4 krawędzie * 3 min = 12 min dojście + 5 min akcja = 17 min -> w t=18.0 wracają w 3 osoby!
        yield env.timeout(18.0)
        assert all(r.state == RescuerState.RETURNING for r in (r1, r2, r3))
        disp.handle_incident(inc_low)
        # Cała trójka przechodzi razem (nikt nie zostaje sam w górach!)
        assert set(inc_low.assigned_rescuers) == {"STP_1", "STP_2", "STP_3"}
        assert r1.patrol_group is r2.patrol_group is r3.patrol_group

    env.process(scenario_return())
    env.run(until=80.0)
    assert inc_low.is_resolved is True
    assert all(r.state == RescuerState.IDLE for r in (r1, r2, r3))

    # Scenariusz 2: 4-os. patrol z 2 quadami i noszami wywłaszczony w EN_ROUTE przez CRITICAL (needed=2)
    env2 = simpy.Environment()
    routing2 = MockRoutingService(default_edge_time=4.0)
    base = RescueBase("B0", "Baza 0", 49.54, 20.11, node_id=0, professionals=4, quads=2, stretchers=1, aed_units=1, has_ambulance_access=True)
    base.reset_runtime_resources(env2)
    team = [Rescuer(env2, f"Q{i}", routing_service=routing2, base=base, quad_speed_factor=2.0) for i in range(1, 5)]
    disp2 = Dispatcher(
        env2,
        team,
        routing_service=routing2,
        patrol_policy=PatrolPolicy.gopr_standard(min_patrol_size=2, stretcher_team_size=4, disable_quads=False),
    )

    inc_high = Incident("W_HIGH_4", target_node=5, priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=5.0)
    inc_crit = Incident("W_CRIT_2", target_node=1, priority=Priority.CRITICAL, incident_type="CRITICAL_CARDIAC", rescue_duration=5.0)

    def scenario_preempt():
        disp2.handle_incident(inc_high)
        yield env2.timeout(2.0)
        assert base.available_quads == 0
        assert base.available_stretchers == 0
        disp2.handle_incident(inc_crit)
        # Cała 4-osobowa grupa z 2 quadami i noszami musi pozostać atomowa (nie dzielona 2+2!)
        assert set(inc_crit.assigned_rescuers) == {"Q1", "Q2", "Q3", "Q4"}
        assert len({id(r.patrol_group) for r in team}) == 1
        assert team[0].active_quad_controller.checked_out_quads == 2

    env2.process(scenario_preempt())
    env2.run(until=120.0)
    assert inc_crit.is_resolved is True
    assert inc_high.is_resolved is True
    assert base.available_quads == 2
    assert base.available_stretchers == 1
    assert base.available_aed == 1
    assert all(r.state == RescuerState.IDLE for r in team)


def test_partial_major_trauma_dispatches_first_pair_prioritizes_completion_and_caps_open_halves():
    """
    Regresja Etapu 1 (Zadanie 2 — Reguła 2.1):
    - W trybie `gopr_standard` pierwsza wolna dwójka wychodzi od razu na `MAJOR_TRAUMA #1` (2/4).
    - Kolejne zgłoszenie `MAJOR_TRAUMA #2` nie otwiera drugiej połówki 2/4, gdy `#1` nadal czeka na wsparcie.
    - Kolejna wolna para w pierwszej kolejności domyka `#1` z 2/4 do 4/4.
    """
    env = simpy.Environment()
    routing = MockRoutingService(default_edge_time=3.0)

    base_a = RescueBase("B_A", "Baza A", 49.54, 20.11, node_id=0, professionals=2, stretchers=1, has_ambulance_access=True)
    base_b = RescueBase("B_B", "Baza B", 49.55, 20.12, node_id=6, professionals=2, stretchers=1, has_ambulance_access=True)
    base_a.reset_runtime_resources(env)
    base_b.reset_runtime_resources(env)

    a1 = Rescuer(env, "A1", routing_service=routing, base=base_a)
    a2 = Rescuer(env, "A2", routing_service=routing, base=base_a)
    b1 = Rescuer(env, "B1", routing_service=routing, base=base_b)
    b2 = Rescuer(env, "B2", routing_service=routing, base=base_b)

    disp = Dispatcher(
        env,
        [a1, a2, b1, b2],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_standard(min_patrol_size=2, stretcher_team_size=4, disable_quads=True),
    )

    inc_1 = Incident("W_TRAUMA_1", target_node=2, priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=5.0)
    inc_2 = Incident("W_TRAUMA_2", target_node=4, priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=5.0)

    # Tymczasowo zajmujemy B1, B2 na zadaniu HIGH (nie mogą zostać wywłaszczone przez inne HIGH)
    inc_busy = Incident("W_BUSY", target_node=6, priority=Priority.HIGH, required_rescuers=2, incident_type="MINOR_INJURY", rescue_duration=20.0)
    inc_busy.init_events(env)
    b1.current_incident = inc_busy
    b2.current_incident = inc_busy
    b1.state = RescuerState.EN_ROUTE
    b2.state = RescuerState.EN_ROUTE

    # 1. Pierwsza wolna para (A1, A2) wychodzi od razu na W_TRAUMA_1 (2/4), bez czekania na 4 osoby w bazie!
    disp.handle_incident(inc_1)
    assert set(inc_1.assigned_rescuers) == {"A1", "A2"}
    assert inc_1 in disp.pending_incidents

    # 2. Nawet gdyby bezpośrednio wywołać _dispatch_available_to_incident dla W_TRAUMA_2 z 2 wolnymi osobami,
    #    limit max 1 otwartej połówki AllOf nie pozwala otworzyć drugiej połówki 2/4.
    b1.current_incident = None
    b2.current_incident = None
    b1.state = RescuerState.IDLE
    b2.state = RescuerState.IDLE
    disp._dispatch_available_to_incident([b1, b2], inc_2, needed=4, preemptible_complement_count=0)
    assert inc_2.assigned_rescuers == []

    # 3. Gdy przychodzi handle_incident(inc_2) z wolną parą B, najpierw domyka W_TRAUMA_1 (2/4 -> 4/4)!
    disp.handle_incident(inc_2)
    assert set(inc_1.assigned_rescuers) == {"A1", "A2", "B1", "B2"}
    assert inc_1 not in disp.pending_incidents
    assert inc_2.assigned_rescuers == []
    assert inc_2 in disp.pending_incidents

    # Sortowanie kolejki daje pierwszeństwo częściowo obsadzonym akcjom w ramach tego samego priorytetu
    inc_2.assigned_rescuers.extend(["X1", "X2"])
    inc_3 = Incident("W_TRAUMA_3", target_node=5, priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=5.0)
    disp.pending_incidents.extend([inc_3, inc_2])
    disp._sort_pending_incidents()
    assert disp.pending_incidents[0] is inc_2


def test_waiting_on_scene_assembly_can_be_preempted_by_critical_and_has_60min_emergency_evac_fallback():
    """
    Regresja Etapu 1 (Zadanie 2 — Reguły 2.2 i 2.3):
    (a) Para czekająca na barierze AllOf w ON_SCENE zostaje wywłaszczona przez CRITICAL_CARDIAC (brak innych patroli),
        porzucone MAJOR_TRAUMA wraca do pending_incidents z is_resolved=False, a SimulationRecorder zachowuje ciągłość spanów.
    (b) Gdy przez 60 min nie zadysponowano drugiej pary, czekająca dwójka przycina AllOf i realizuje awaryjną,
        wolniejszą (0.30x) ewakuację noszową w 2 osoby (is_resolved=True, is_evacuated=True).
    """
    from src.routing.rescuer.terrain_routing import TerrainRoutingService
    from src.visualization.recorder import SimulationRecorder
    from tests.test_simulation_recorder import _build_synthetic_dem_graph, _find_node_at_grid

    # (a) Wywłaszczenie z oczekiwania na AllOf przez CRITICAL_CARDIAC z weryfikacją ciągłości SimulationRecorder
    graph = _build_synthetic_dem_graph(n=4, step_m=200.0)
    routing = TerrainRoutingService(graph)
    n_base = _find_node_at_grid(graph, 0, 0)
    n_trauma = _find_node_at_grid(graph, 1, 0)
    n_crit = _find_node_at_grid(graph, 2, 0)

    env = simpy.Environment()
    recorder = SimulationRecorder(scenario_name="Test ON_SCENE Preemption", graph=graph)
    base = RescueBase("B0", "Baza 0", 49.54, 20.10, node_id=n_base, professionals=2, stretchers=1, aed_units=1, has_ambulance_access=True)
    base.reset_runtime_resources(env)
    r1 = Rescuer(env, "P1", routing_service=routing, base=base, verbose=False, recorder=recorder)
    r2 = Rescuer(env, "P2", routing_service=routing, base=base, verbose=False, recorder=recorder)
    disp = Dispatcher(
        env,
        [r1, r2],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_standard(min_patrol_size=2, stretcher_team_size=4, disable_quads=True),
        verbose=False,
        recorder=recorder,
    )

    inc_trauma = Incident("W_TRAUMA_WAIT", target_node=n_trauma, priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=10.0)
    inc_crit = Incident("W_CRIT_PREEMPT", target_node=n_crit, priority=Priority.CRITICAL, incident_type="CRITICAL_CARDIAC", rescue_duration=5.0)

    def scenario_a():
        disp.handle_incident(inc_trauma)
        # Czekamy aż para dotrze na miejsce i zawiesi się na barierze AllOf(4)
        while not (r1._waiting_for_team_assembly and r2._waiting_for_team_assembly):
            yield env.timeout(0.5)
        assert r1.state == RescuerState.ON_SCENE and r2.state == RescuerState.ON_SCENE
        assert inc_trauma.is_resolved is False
        disp.handle_incident(inc_crit)
        assert r1.current_incident is inc_crit and r2.current_incident is inc_crit
        assert inc_trauma.is_resolved is False
        assert inc_trauma in disp.pending_incidents

    env.process(scenario_a())
    env.run(until=200.0)
    assert inc_crit.is_resolved is True
    assert inc_trauma.is_resolved is True  # po powrocie z NZK para podejmuje z kolejki i po 60 min kończy awaryjnie

    archive = recorder.finalize(sim_until_min=200.0, incidents=[inc_trauma, inc_crit])
    for r_rec in archive.rescuers:
        assert r_rec.spans[0].t0 == pytest.approx(0.0)
        assert r_rec.spans[-1].t1 == pytest.approx(200.0)
        for s_prev, s_next in zip(r_rec.spans[:-1], r_rec.spans[1:]):
            assert s_prev.t1 == pytest.approx(s_next.t0)

    # (b) Bezpiecznik 60 min bez wsparcia w drodze -> awaryjna ewakuacja w 2 osoby z speed_multiplier=0.30
    env2 = simpy.Environment()
    routing2 = MockRoutingService(default_edge_time=2.0)
    base2 = RescueBase("B2", "Baza 2", 49.54, 20.11, node_id=0, professionals=2, stretchers=1, has_ambulance_access=True)
    base2.reset_runtime_resources(env2)
    q1 = Rescuer(env2, "E1", routing_service=routing2, base=base2)
    q2 = Rescuer(env2, "E2", routing_service=routing2, base=base2)
    disp2 = Dispatcher(
        env2,
        [q1, q2],
        routing_service=routing2,
        patrol_policy=PatrolPolicy.gopr_standard(min_patrol_size=2, stretcher_team_size=4, disable_quads=True),
    )
    inc_alone = Incident("W_ALONE_60", target_node=2, priority=Priority.HIGH, incident_type="MAJOR_TRAUMA", rescue_duration=5.0)
    disp2.handle_incident(inc_alone)

    # Dojście ~5.2 min -> po 30 min jeszcze czekają; po 66 min już ruszają awaryjnie
    env2.run(until=30.0)
    assert inc_alone.is_resolved is False
    assert q1._waiting_for_team_assembly is True

    env2.run(until=200.0)
    assert inc_alone.is_resolved is True
    assert inc_alone.is_evacuated is True
    assert getattr(inc_alone, "_emergency_understaffed_evac", False) is True
    assert inc_alone.evacuation_plan is not None
    assert inc_alone.evacuation_plan.speed_multiplier == pytest.approx(0.30)
    assert inc_alone.evacuation_plan.extra_load_per_rescuer_kg == pytest.approx((75.0 + 14.0) / 2.0)
    assert all(r.state == RescuerState.IDLE for r in (q1, q2))
