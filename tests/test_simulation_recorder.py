"""
Testy jednostkowe i integracyjne warstwy nagrywania przebiegów symulacji (`SimulationRecorder` + `ReplayArchive`)
na dwuwarstwowym grafie siatki terenu DEM (`TerrainGraphMapper` + `TerrainRoutingService`).
"""

from pathlib import Path
import networkx as nx
import pytest
import simpy

from data.mappers.terrain_mapper import TerrainGraphMapper
from src.core.base import RescueBase
from src.core.dispatcher import Dispatcher
from src.core.incident import Incident, Priority
from src.core.patrol import PatrolPolicy
from src.core.rescuer import Rescuer
from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation
from src.routing.rescuee.rescuee_state import InjurySeverity, LostPersonCategory
from src.routing.rescuer.terrain_routing import TerrainRoutingService
from src.sar.coordination.lost_person_spec import LostPersonSpec
from src.sar.poa.bayesian_poa_model import BayesianPOAModel
from src.visualization.recorder import SimulationRecorder
from src.visualization.replay_schema import ReplayArchive


def _build_synthetic_dem_graph(n: int = 5, step_m: float = 200.0) -> nx.DiGraph:
    """
    Buduje syntetyczny graf siatki DEM `n x n` w EPSG:2180:
    - główna oś pozioma `j == 0` jest płaskim szlakiem przejezdnym dla quada (`on_path=True`, `quad_accessible=True`),
    - wyższe wiersze `j >= 2` mają strome podejście (> 20°) poza szlakiem (`on_path=False`, `quad_accessible=False`),
      co wymusza Park & Hike oraz realistyczne przeszukiwanie terenu w WiSAR.
    """
    points = []
    for i in range(n):
        for j in range(n):
            xm = 575000.0 + i * step_m
            ym = 186000.0 + j * step_m
            if j <= 1:
                zm = 700.0 + i * 8.0 + j * 10.0
            else:
                zm = 720.0 + i * 8.0 + (j - 1) * 110.0  # nachylenie ~28.8° -> niedostępne dla quada
            points.append(
                {
                    "grid_i": i,
                    "grid_j": j,
                    "x": 20.10 + i * 0.002,
                    "y": 49.54 + j * 0.002,
                    "z": zm,
                    "x_metric": xm,
                    "y_metric": ym,
                }
            )

    mapper = TerrainGraphMapper(metric_crs="EPSG:2180")
    graph = mapper.build_network_graph(points, metadata={"area_name": "Test DEM Gorce", "step_meters": step_m})

    # Wyróżniamy szlak wzdłuż doliny (j == 0)
    for u, v, ed in graph.edges(data=True):
        uj = graph.nodes[u].get("grid_j", 0)
        vj = graph.nodes[v].get("grid_j", 0)
        if uj == 0 and vj == 0:
            ed["on_path"] = True
            ed["edge_type"] = "trail"
            ed["quad_accessible"] = True
        elif uj >= 2 or vj >= 2:
            ed["on_path"] = False
            ed["quad_accessible"] = False

    out_q = {u for u, _, ed in graph.edges(data=True) if ed.get("quad_accessible")}
    in_q = {v for _, v, ed in graph.edges(data=True) if ed.get("quad_accessible")}
    valid_q = out_q & in_q
    for nid, nd in graph.nodes(data=True):
        nd["quad_accessible"] = nid in valid_q

    return graph


def _find_node_at_grid(graph: nx.DiGraph, gi: int, gj: int):
    for nid, nd in graph.nodes(data=True):
        if nd.get("grid_i") == gi and nd.get("grid_j") == gj:
            return nid
    raise KeyError(f"Brak węzła ({gi}, {gj}) w grafie testowym.")


def test_recorder_zero_interference_determinism_and_json_roundtrip(tmp_path: Path):
    graph = _build_synthetic_dem_graph(n=5, step_m=220.0)
    routing = TerrainRoutingService(graph)

    n_base_west = _find_node_at_grid(graph, 0, 0)
    n_base_east = _find_node_at_grid(graph, 4, 0)
    n_trauma = _find_node_at_grid(graph, 2, 1)
    n_crit = _find_node_at_grid(graph, 3, 0)
    n_lkp = _find_node_at_grid(graph, 2, 2)

    bases = [
        RescueBase(
            base_id="Baza_Zachod",
            name="Baza Zachod PRM",
            lat=49.54,
            lon=20.10,
            node_id=n_base_west,
            has_ambulance_access=True,
            professionals=3,
            volunteers=1,
            quads=1,
            stretchers=2,
            aed_units=2,
        ),
        RescueBase(
            base_id="Baza_Wschod",
            name="Baza Wschod",
            lat=49.54,
            lon=20.11,
            node_id=n_base_east,
            has_ambulance_access=False,
            professionals=2,
            volunteers=0,
            quads=0,
            stretchers=2,
            aed_units=1,
        ),
    ]

    incidents = [
        Incident(
            incident_id="INC_TRAUMA_1",
            target_node=n_trauma,
            priority=Priority.HIGH,
            required_rescuers=2,
            rescue_duration=15.0,
            created_at=2.0,
            incident_type="MAJOR_TRAUMA",
        ),
        Incident(
            incident_id="INC_CRIT_2",
            target_node=n_crit,
            priority=Priority.CRITICAL,
            required_rescuers=2,
            rescue_duration=20.0,
            created_at=5.0,
            incident_type="CRITICAL_CARDIAC",
        ),
        Incident(
            incident_id="INC_SEARCH_3",
            target_node=n_lkp,
            priority=Priority.MEDIUM,
            required_rescuers=2,
            rescue_duration=15.0,
            created_at=12.0,
            incident_type="SEARCH",
            report_delay_min=35.0,
            lost_person_spec=LostPersonSpec(
                category=LostPersonCategory.HIKER,
                has_flashlight=True,
                report_delay_min=35.0,
                initial_energy_kj=1800.0,
                initial_injury=InjurySeverity.NONE,
                lpb_seed=12345,
            ),
        ),
    ]
    dataset = BenchmarkDataset(incidents=incidents, seed=77)
    policy = PatrolPolicy.gopr_pairs(min_patrol_size=2, disable_quads=False)

    res_plain = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        routing_service=routing,
        patrol_policy=policy,
        verbose=False,
        recorder=None,
    )

    recorder = SimulationRecorder(scenario_name="Test Determinizmu", graph=graph)
    res_recorded = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        routing_service=routing,
        patrol_policy=policy,
        verbose=False,
        recorder=recorder,
    )

    # Nagrywanie nie może w żaden sposób zmienić przebiegu ani wyników DES/RNG
    assert res_plain.summary_dict() == res_recorded.summary_dict()

    replay_path = tmp_path / "test_run.replay.json"
    saved = recorder.save_to_json(replay_path)
    assert saved.is_file()

    loaded = ReplayArchive.load_from_json(saved)
    assert loaded.metadata.seed == 77
    assert len(loaded.rescuers) == 6
    assert len(loaded.incidents) == 3
    assert loaded.summary["fitness_score_J"] == res_plain.compute_fitness()

    # Każdy ratownik ma ciągłe pokrycie przedziałów od t=0 do końca symulacji
    for r_rec in loaded.rescuers:
        assert len(r_rec.spans) >= 1
        assert r_rec.spans[0].t0 == pytest.approx(0.0)
        assert r_rec.spans[-1].t1 == pytest.approx(loaded.metadata.sim_until_min)
        for s_prev, s_next in zip(r_rec.spans[:-1], r_rec.spans[1:]):
            assert s_prev.t1 == pytest.approx(s_next.t0)


def test_recorder_triage_mid_edge_continuity_without_teleportation():
    graph = _build_synthetic_dem_graph(n=5, step_m=500.0)
    routing = TerrainRoutingService(graph)

    n_base = _find_node_at_grid(graph, 0, 0)
    n_low = _find_node_at_grid(graph, 4, 0)
    n_crit = _find_node_at_grid(graph, 0, 1)

    env = simpy.Environment()
    recorder = SimulationRecorder(scenario_name="Test Mid-Edge Triage", graph=graph)
    rescuer = Rescuer(
        env=env,
        agent_id="GOPR_Solo_1",
        base_node=n_base,
        routing_service=routing,
        speed_factor=1.0,
        verbose=False,
        recorder=recorder,
    )
    dispatcher = Dispatcher(
        env=env,
        rescuers=[rescuer],
        routing_service=routing,
        patrol_policy=PatrolPolicy.solo_legacy(),
        verbose=False,
        recorder=recorder,
    )

    first_hop = routing.get_path(n_base, n_low)[1]
    t_first_edge = routing.get_edge_travel_time(n_base, first_hop, speed_factor=1.0)
    interrupt_at = t_first_edge * 0.45

    inc_low = Incident("LOW_1", target_node=n_low, priority=Priority.LOW, rescue_duration=10.0, created_at=0.0)
    inc_crit = Incident("CRIT_1", target_node=n_crit, priority=Priority.CRITICAL, rescue_duration=10.0, created_at=interrupt_at)

    def _scenario():
        dispatcher.handle_incident(inc_low)
        yield env.timeout(interrupt_at)
        dispatcher.handle_incident(inc_crit)

    env.process(_scenario())
    env.run(until=120.0)
    archive = recorder.finalize(sim_until_min=120.0, incidents=[inc_low, inc_crit])

    triage_events = [ev for ev in archive.events if ev.kind == "TRIAGE_PREEMPTION"]
    assert len(triage_events) == 1

    spans = archive.rescuers[0].spans
    moving_spans = [s for s in spans if s.u != s.v]
    assert len(moving_spans) >= 2

    first_move = moving_spans[0]
    second_move = moving_spans[1]
    assert 0.2 < first_move.f1 < 0.8
    # Kolejny ruch (_resolve_mid_edge) zaczyna dokładnie z tego samego ułamka tej samej krawędzi (brak teleportacji!)
    assert second_move.u == first_move.u
    assert second_move.v == first_move.v
    assert second_move.f0 == pytest.approx(first_move.f1, abs=1e-4)


def test_recorder_park_and_hike_and_base_inventory():
    graph = _build_synthetic_dem_graph(n=5, step_m=350.0)
    routing = TerrainRoutingService(graph)

    n_base = _find_node_at_grid(graph, 0, 0)
    n_steep_offtrail = _find_node_at_grid(graph, 4, 3)

    base = RescueBase(
        base_id="Kowaniec",
        name="Kowaniec",
        lat=49.508,
        lon=20.061,
        node_id=n_base,
        has_ambulance_access=True,
        professionals=2,
        quads=1,
        stretchers=2,
        aed_units=1,
    )
    inc = Incident(
        incident_id="OFFTRAIL_1",
        target_node=n_steep_offtrail,
        priority=Priority.LOW,
        required_rescuers=2,
        rescue_duration=10.0,
        created_at=1.0,
        incident_type="MINOR_INJURY",
    )

    recorder = SimulationRecorder(scenario_name="Test Park and Hike", graph=graph)
    run_simulation_evaluation(
        allocation=[base],
        benchmark_incidents=[inc],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_pairs(min_patrol_size=2, disable_quads=False),
        tail_buffer_min=300.0,
        verbose=False,
        recorder=recorder,
    )
    archive = recorder.finalize(sim_until_min=recorder.metadata.sim_until_min)

    assert len(archive.parked_quads) >= 1
    pq = archive.parked_quads[0]
    assert pq.t1 > pq.t0
    assert pq.node_id in archive.nodes

    base_rec = next(b for b in archive.bases if b.base_id == "Kowaniec")
    free_quads_timeline = [ev[2] for ev in base_rec.inventory_events]
    assert 0 in free_quads_timeline  # quad pobrany z garażu na akcję
    assert free_quads_timeline[-1] == 1  # quad zwrócony do bazy po powrocie


def test_recorder_wisar_bayesian_poa_exact_reconstruction():
    graph = _build_synthetic_dem_graph(n=5, step_m=180.0)
    routing = TerrainRoutingService(graph)

    n_base = _find_node_at_grid(graph, 0, 0)
    n_lkp = _find_node_at_grid(graph, 2, 2)

    base = RescueBase(
        base_id="Turbacz",
        name="Turbacz",
        lat=49.543,
        lon=20.111,
        node_id=n_base,
        professionals=3,
        quads=0,
    )
    inc = Incident(
        incident_id="WISAR_TEST_1",
        target_node=n_lkp,
        priority=Priority.MEDIUM,
        required_rescuers=3,
        rescue_duration=10.0,
        created_at=0.0,
        incident_type="SEARCH",
        report_delay_min=45.0,
        lost_person_spec=LostPersonSpec(
            category=LostPersonCategory.GATHERER,
            has_flashlight=False,
            report_delay_min=45.0,
            initial_energy_kj=2000.0,
            initial_injury=InjurySeverity.NONE,
            lpb_seed=999,
        ),
    )

    recorder = SimulationRecorder(scenario_name="Test WiSAR POA", graph=graph)
    run_simulation_evaluation(
        allocation=[base],
        benchmark_incidents=[inc],
        routing_service=routing,
        patrol_policy=PatrolPolicy.gopr_standard(disable_quads=True),
        tail_buffer_min=300.0,
        verbose=False,
        recorder=recorder,
    )
    archive = recorder.finalize(sim_until_min=recorder.metadata.sim_until_min)

    assert len(archive.wisar_searches) == 1
    ws = archive.wisar_searches[0]
    assert len(ws.initial_poa) > 0
    assert len(ws.lost_person_path) >= 1
    assert ws.lost_person_final_node in archive.nodes
    assert len(ws.search_steps) >= 1

    # Weryfikujemy, że rekonstrukcja Bayesa wykonywana w JS z (initial_poa + search_steps) jest dokładna
    poa_ref = BayesianPOAModel(initial_map={nid: prob for nid, prob in ws.initial_poa})
    js_poa = {nid: prob for nid, prob in ws.initial_poa}

    # Przetwarzamy kroki sprzed ewentualnego wykrycia (negatywne obserwacje)
    neg_steps = ws.search_steps[:-1] if ws.found_time is not None else ws.search_steps
    for _t, _grp, _u, v_id, _tac, _r_m, pod in neg_steps:
        poa_ref.apply_negative_observation(v_id, pod)
        old_p = js_poa.get(v_id, 0.0)
        pod_clamped = max(0.0, min(0.99, pod))
        if old_p > 0.0 and pod_clamped > 0.0:
            denom = 1.0 - old_p * pod_clamped
            for k in list(js_poa.keys()):
                if k == v_id:
                    js_poa[k] = (js_poa[k] * (1.0 - pod_clamped)) / denom
                else:
                    js_poa[k] = js_poa[k] / denom

    for nid, expected_val in js_poa.items():
        assert expected_val == pytest.approx(poa_ref.get_node_poa(nid), abs=1e-5)
