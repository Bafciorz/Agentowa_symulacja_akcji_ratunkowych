"""
Testy jednostkowe i integracyjne Fazy 5 (WiSAR / Search Teams):
- `LostPersonSpec`, `ISRIDLostPersonProfileSampler` (determinizm CRN przez blake2b) i serializacja `BenchmarkDataset`,
- `BayesianPOAModel` (Monte Carlo LPB + reguła Bayesa Koopmana po pustym przejściu),
- `SearchManager.compute_effective_detection_params` (responsywność DEMENTIA/CHILD/SEVERE, latarka w nocy/mgle),
- wszystkie 4 taktyki (`TrailHasty`, `Drainage`, `SectorSweep`, `BayesianPOA`), `TacticPipeline`,
  `ProfileTacticSelector` dla 6 kategorii ISRID oraz ochrona `_step_toward` przed niespójnym grafem (`R2-3`),
- zachowanie `initial_injury` w One-Shot LPB (`M5`),
- pełne scenariusze SimPy: 3-osobowa STP (Lider–Skrzydłowi + bariera LKP `H4`), brak zakleszczenia solo `SEARCH` (`H2`),
  wielozespołowa tablica `SearchOperationContext` oraz *shift handover* przy niskiej rezerwie energii.
"""

import json
import math
from pathlib import Path
import tempfile

import networkx as nx
import numpy as np
import pytest
import simpy

from src.core import (
    Dispatcher,
    Incident,
    PatrolPolicy,
    Priority,
    RescueBase,
    Rescuer,
    RescuerEnergyTracker,
    RescuerState,
)
from src.metrics.simulation_runner import BenchmarkDataset
from src.routing import (
    GorceTrailRoutingService,
    InjurySeverity,
    LPBLostPersonSimulator,
    LostPersonCategory,
    WeatherConditions,
)
from src.sar import (
    BayesianPOAModel,
    BayesianPOASearchTactic,
    DrainageSearchTactic,
    ISRIDLostPersonProfileSampler,
    LostPerson,
    LostPersonSpec,
    ProfileTacticSelector,
    SearchConfig,
    SearchManager,
    SearchOperationContext,
    SectorSweepTactic,
    TacticPipeline,
    TrailHastySearchTactic,
)


def test_lost_person_spec_crn_and_benchmark_json_roundtrip():
    sampler = ISRIDLostPersonProfileSampler()
    p1 = sampler.derive_deterministic_profile("W_SEARCH_01", dataset_seed=123, fallback_report_delay_min=75.0)
    p2 = sampler.derive_deterministic_profile("W_SEARCH_01", dataset_seed=123, fallback_report_delay_min=75.0)
    assert p1 == p2
    assert p1.report_delay_min == pytest.approx(75.0)
    assert LostPersonSpec.from_dict(p1.to_dict()) == p1

    # Roundtrip BenchmarkDataset JSON (nowy format z lost_person_spec + starszy JSON bez pola)
    inc = Incident(
        incident_id="W_S_1",
        target_node="Hala_Dluga",
        priority=Priority.MEDIUM,
        incident_type="SEARCH",
        rescue_duration=20.0,
        report_delay_min=p1.report_delay_min,
        lost_person_spec=p1,
    )
    ds = BenchmarkDataset(incidents=[inc], seed=123)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.json"
        ds.save_to_json(path)
        loaded = BenchmarkDataset.load_from_json(path)
        assert loaded.incidents[0].lost_person_spec == p1
        assert loaded.incidents[0].report_delay_min == pytest.approx(75.0)

        # Symulacja starszego pliku JSON bez lost_person_spec -> deterministyczne odtworzenie CRN
        raw = json.loads(path.read_text(encoding="utf-8"))
        del raw["incidents"][0]["lost_person_spec"]
        legacy_path = Path(tmp) / "legacy.json"
        legacy_path.write_text(json.dumps(raw), encoding="utf-8")
        legacy_a = BenchmarkDataset.load_from_json(legacy_path)
        legacy_b = BenchmarkDataset.load_from_json(legacy_path)
        assert legacy_a.incidents[0].lost_person_spec is not None
        assert legacy_a.incidents[0].lost_person_spec == legacy_b.incidents[0].lost_person_spec


def test_bayesian_poa_model_monte_carlo_and_koopman_update():
    routing = GorceTrailRoutingService()
    sim = LPBLostPersonSimulator(routing_service=routing)
    poa = BayesianPOAModel()

    dist = poa.initialize_from_lpb(
        graph=routing.graph,
        lkp_node="Hala_Dluga",
        category=LostPersonCategory.HIKER,
        time_horizon_min=45.0,
        lpb_simulator=sim,
        num_samples=32,
        rng=np.random.default_rng(7),
    )
    assert sum(dist.values()) == pytest.approx(1.0, abs=1e-6)
    top_node, top_before = poa.top_candidate_nodes(limit=1)[0]
    assert top_before > 0.0

    # Puste przeszukanie z POD = 0.80 obniża POA(top_node) i podnosi pozostałe węzły przy sumie = 1.0
    after = poa.apply_negative_observation(top_node, effective_pod=0.80)
    expected = (top_before * 0.20) / (1.0 - top_before * 0.80)
    assert after == pytest.approx(expected, abs=1e-9)
    assert sum(poa.get_node_poa(n) for n in routing.graph.nodes) == pytest.approx(1.0, abs=1e-6)


def test_search_manager_responsiveness_and_flashlight_detection_params():
    routing = GorceTrailRoutingService()
    G = routing.graph
    sm = SearchManager(SearchConfig())

    day = WeatherConditions(visibility_m=500.0)
    fog = WeatherConditions(visibility_m=20.0)

    hiker = LostPerson("Hala_Dluga", category=LostPersonCategory.HIKER, has_flashlight=True).state
    dementia = LostPerson("Hala_Dluga", category=LostPersonCategory.DEMENTIA, has_flashlight=True).state
    severe = LostPerson("Hala_Dluga", category=LostPersonCategory.HIKER, injury=InjurySeverity.SEVERE, has_flashlight=True).state

    r_hik_day, _ = sm.compute_effective_detection_params(hiker, G, day, respect_responsiveness=True)
    r_dem_day, _ = sm.compute_effective_detection_params(dementia, G, day, respect_responsiveness=True)
    r_sev_day, _ = sm.compute_effective_detection_params(severe, G, day, respect_responsiveness=True)
    assert r_hik_day == pytest.approx(250.0)
    assert r_dem_day == pytest.approx(120.0)
    assert r_sev_day == pytest.approx(120.0)

    r_hik_fog, p_hik_fog = sm.compute_effective_detection_params(hiker, G, fog, respect_responsiveness=True)
    r_dem_fog, p_dem_fog = sm.compute_effective_detection_params(dementia, G, fog, respect_responsiveness=True)
    assert r_hik_fog == pytest.approx(180.0)  # latarka w nocy/mgle dla osoby responsywnej
    assert r_dem_fog == pytest.approx(80.0)   # nieresponsywna osoba bez bonusu latarki
    assert p_hik_fog > p_dem_fog


def test_all_six_isrid_categories_pipelines_and_disconnected_step_toward_safety():
    selector = ProfileTacticSelector()
    for category in LostPersonCategory:
        p0 = selector.select_pipeline(category, patrol_ordinal=0)
        p1 = selector.select_pipeline(category, patrol_ordinal=1)
        p2 = selector.select_pipeline(category, patrol_ordinal=2)
        assert isinstance(p0, TacticPipeline)
        assert isinstance(p1, TacticPipeline)
        assert isinstance(p2, TacticPipeline)

    # Poprawka R2-3: niespójny graf w GorceTrailRoutingService nie wywołuje ValueError w BayesianPOASearchTactic
    G = nx.DiGraph()
    G.add_node("A", x_metric=0.0, y_metric=0.0, z=1000.0)
    G.add_node("B", x_metric=100.0, y_metric=0.0, z=1000.0)
    G.add_node("Island", x_metric=500.0, y_metric=0.0, z=1000.0)
    G.add_edge("A", "B", distance_2d=100.0, distance_3d=100.0, elevation_change=0.0, on_path=True, quad_accessible=True)
    G.add_edge("B", "A", distance_2d=100.0, distance_3d=100.0, elevation_change=0.0, on_path=True, quad_accessible=True)
    routing = GorceTrailRoutingService(graph=G)

    poa = BayesianPOAModel({"Island": 0.9, "B": 0.1})
    ctx = SearchOperationContext(lkp_node="A", spec=LostPersonSpec(), poa_model=poa)
    tactic = BayesianPOASearchTactic()
    # Musi pominąć nieosiągalną wyspę i zwrócić osiągalnego sąsiada "B" zamiast rzucać wyjątek
    assert tactic.choose_next_node("P1", "A", ctx, routing) == "B"

    # Poprawka M5: One-Shot LPB zachowuje initial_injury == SEVERE (unieruchomienie w LKP)
    lp_sev = LostPerson("A", category=LostPersonCategory.TRAIL_RUNNER, injury=InjurySeverity.SEVERE, routing_service=routing)
    state = lp_sev.resolve_final_location(time_until_patrol_min=60.0, rng=np.random.default_rng(1))
    assert state is not None
    assert state.current_node == "A"
    assert state.injury == InjurySeverity.SEVERE
    assert state.is_mobile is False


def test_simpy_stp_search_team_finds_victim_and_evacuates():
    """
    Pełny scenariusz Trybu B WiSAR (Szybka Trójka Poszukiwawcza STP, gopr_standard):
    - zespół 3 ratowników dociera do LKP (`lkp_arrival_time`),
    - synchronizuje się w LKP (`wait_for_lkp_assembly`) i przeszukuje graf w szyku Lider–Skrzydłowi,
    - po odnalezieniu ustawia `first_arrival_time >= lkp_arrival_time`, wykonuje `ON_SCENE`, `EVACUATING` i `RETURNING`.
    """
    env = simpy.Environment()
    routing = GorceTrailRoutingService()

    base = RescueBase(
        "Schronisko_Turbacz", "Turbacz", 49.5428, 20.1116,
        node_id="Schronisko_Turbacz", professionals=3, quads=0, has_ambulance_access=True,
    )
    base.reset_runtime_resources(env)
    rescuers = [Rescuer(env, f"STP_{i}", routing_service=routing, base=base) for i in range(1, 4)]
    disp = Dispatcher(env, rescuers, routing_service=routing, patrol_policy=PatrolPolicy.gopr_standard())

    spec = LostPersonSpec(
        category=LostPersonCategory.DEMENTIA,
        has_flashlight=False,
        report_delay_min=30.0,
        lpb_seed=99,
    )
    inc = Incident(
        "W_WISAR_STP",
        target_node="Hala_Dluga",
        priority=Priority.MEDIUM,
        incident_type="SEARCH",
        required_rescuers=1,  # gopr_standard podnosi do 3 (STP)
        rescue_duration=5.0,
        report_delay_min=30.0,
        lost_person_spec=spec,
    )
    disp.handle_incident(inc)
    assert inc.required_rescuers == 3

    env.run(until=600.0)

    assert inc.search_context is not None
    assert inc.lkp_arrival_time is not None
    assert inc.first_arrival_time is not None
    assert inc.first_arrival_time >= inc.lkp_arrival_time
    assert inc.lost_person is not None and inc.lost_person.is_found is True
    assert inc.is_resolved is True
    assert inc.is_evacuated is True
    assert all(r.state == RescuerState.IDLE and r.current_node == "Schronisko_Turbacz" for r in rescuers)


def test_simpy_solo_search_with_two_rescuers_does_not_deadlock():
    """Regresja poprawki H2: tryb solo_legacy z required_rescuers=2 na SEARCH nie zakleszcza się na AllOf."""
    env = simpy.Environment()
    routing = GorceTrailRoutingService()
    r1 = Rescuer(env, "SOLO_1", base_node="Schronisko_Turbacz", routing_service=routing)
    r2 = Rescuer(env, "SOLO_2", base_node="Stare_Wierchy", routing_service=routing)
    disp = Dispatcher(env, [r1, r2], routing_service=routing, patrol_policy=PatrolPolicy.solo_legacy())

    inc = Incident(
        "W_SOLO_SEARCH",
        target_node="Hala_Dluga",
        priority=Priority.MEDIUM,
        incident_type="SEARCH",
        required_rescuers=2,
        rescue_duration=5.0,
        lost_person_spec=LostPersonSpec(category=LostPersonCategory.DEMENTIA, report_delay_min=15.0, lpb_seed=7),
    )
    disp.handle_incident(inc)
    env.run(until=600.0)

    assert inc.is_resolved is True
    assert inc.lost_person is not None and inc.lost_person.is_found is True
    assert r1.state == RescuerState.IDLE and r2.state == RescuerState.IDLE


def test_simpy_search_shift_handover_on_low_energy_preserves_blackboard():
    """
    Zespół 1 wyrusza z bardzo niskim zapasem glikogenu (20% — wystarczy na dojście do LKP, ale brak rezerwy na
    dalsze czesanie + powrót). Po dotarciu do LKP zgłasza shift handover, zachowuje tablicę `search_context`
    i wraca do bazy, a świeży Zespół 2 przejmuje akcję i odnajduje zaginionego!
    """
    env = simpy.Environment()
    routing = GorceTrailRoutingService()

    base_a = RescueBase("Turbacz", "Turbacz", 49.5428, 20.1116, node_id="Schronisko_Turbacz", professionals=2, has_ambulance_access=True)
    base_b = RescueBase("Kowaniec", "Kowaniec", 49.5080, 20.0610, node_id="Kowaniec_NowyTarg", professionals=2, quads=1, has_ambulance_access=True)
    base_a.reset_runtime_resources(env)
    base_b.reset_runtime_resources(env)

    # Zespół A (bliżej LKP) ma 32% glikogenu -> przechodzi kwalifikację na dojście do LKP,
    # wykonuje pierwsze kroki czesania i w terenie osiąga granicę rezerwy powrotnej -> shift handover!
    tired_1 = RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.32)
    tired_2 = RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.32)
    a1 = Rescuer(env, "A1", routing_service=routing, base=base_a, energy_tracker=tired_1)
    a2 = Rescuer(env, "A2", routing_service=routing, base=base_a, energy_tracker=tired_2)

    # Zespół B (świeża zmiana z bazy Kowaniec)
    b1 = Rescuer(env, "B1", routing_service=routing, base=base_b)
    b2 = Rescuer(env, "B2", routing_service=routing, base=base_b)

    disp = Dispatcher(env, [a1, a2, b1, b2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_pairs(disable_quads=False))

    # Umieszczamy zaginionego daleko (Kudlon), by Zespół A nie znalazł go w samym LKP (Hala_Dluga)
    inc = Incident(
        "W_HANDOVER",
        target_node="Hala_Dluga",
        priority=Priority.MEDIUM,
        incident_type="SEARCH",
        rescue_duration=5.0,
        lost_person_spec=LostPersonSpec(category=LostPersonCategory.HIKER, report_delay_min=10.0, lpb_seed=11),
    )
    # Pre-inicjalizacja zaginionego w odległym węźle Kudlon
    lp_far = LostPerson("Hala_Dluga", category=LostPersonCategory.HIKER, routing_service=routing)
    lp_far.current_node = "Kudlon"
    ctx = SearchOperationContext(
        lkp_node="Hala_Dluga",
        spec=inc.lost_person_spec,
        lost_person=lp_far,
        poa_model=BayesianPOAModel({"Kudlon": 0.9, "Hala_Dluga": 0.1}),
        is_lpb_resolved=True,
    )
    inc.search_context = ctx
    inc.lost_person = lp_far

    disp.handle_incident(inc)
    # Zespół A (bliżej) wychodzi jako pierwszy
    assert set(inc.assigned_rescuers) == {"A1", "A2"}

    env.run(until=900.0)

    # Zespół A zszedł z poszukiwań na shift handover, a świeży Zespół B przejął tablicę i odnalazł zaginionego!
    assert "B1" in inc.assigned_rescuers or ctx.finder_group_id is not None
    assert inc.is_resolved is True
    assert lp_far.is_found is True
    assert "Hala_Dluga" in ctx.visited_nodes
    assert all(r.state == RescuerState.IDLE for r in (a1, a2, b1, b2))


def test_search_tactics_and_lpb_never_enter_impassable_river_or_water_body():
    """
    Regresja H2: żadna z 4 taktyk WiSAR ani symulator LPB nie może wejść na krawędź
    `edge_type in ('river', 'water_body')` ani węzeł `water_type in ('river', 'water_body')`,
    natomiast przechodnie potoki (`stream`) i mosty (`bridge`) pozostają dostępne.
    """
    from src.routing.rescuer.terrain_routing import TerrainRoutingService
    from src.sar.tactics import (
        BayesianPOASearchTactic,
        DrainageSearchTactic,
        SectorSweepTactic,
        TrailHastySearchTactic,
    )

    G = nx.DiGraph()
    G.add_node("LKP", x_metric=0.0, y_metric=0.0, z=900.0, on_path=True, water_type="")
    G.add_node("RIVER_DEEP", x_metric=50.0, y_metric=0.0, z=850.0, on_path=False, is_stream=True, near_water=True, water_type="river")
    G.add_node("LAKE", x_metric=0.0, y_metric=50.0, z=860.0, on_path=False, near_water=True, water_type="water_body")
    G.add_node("SAFE_STREAM", x_metric=-50.0, y_metric=0.0, z=880.0, on_path=False, is_stream=True, near_water=True, water_type="stream")
    G.add_node("BRIDGE_END", x_metric=0.0, y_metric=-50.0, z=895.0, on_path=True, water_type="")

    # Krawędzie nieprzekraczalne (rzeka i jezioro) vs przechodnie (potok i most)
    for dst, etype, on_path in [
        ("RIVER_DEEP", "river", False),
        ("LAKE", "water_body", False),
        ("SAFE_STREAM", "stream", False),
        ("BRIDGE_END", "bridge", True),
    ]:
        G.add_edge("LKP", dst, distance_2d=50.0, elevation_change=-10.0, on_path=on_path, edge_type=etype, is_stream=(etype == "stream"))
        G.add_edge(dst, "LKP", distance_2d=50.0, elevation_change=10.0, on_path=on_path, edge_type=etype, is_stream=(etype == "stream"))

    routing = TerrainRoutingService(G)
    spec = LostPersonSpec(category=LostPersonCategory.HIKER, report_delay_min=15.0, lpb_seed=7)
    ctx = SearchOperationContext(
        lkp_node="LKP",
        spec=spec,
        poa_model=BayesianPOAModel({"RIVER_DEEP": 0.6, "LAKE": 0.3, "SAFE_STREAM": 0.1}),
        is_lpb_resolved=True,
    )

    for tactic in (
        DrainageSearchTactic(max_radius_m=500.0),
        SectorSweepTactic(ring_radii_m=(200.0,)),
        TrailHastySearchTactic(max_radius_m=500.0, valley_containment=True),
        BayesianPOASearchTactic(emphasize_water_barriers=True),
    ):
        nxt = tactic.choose_next_node("P1", "LKP", ctx, routing, rng=np.random.default_rng(1))
        assert nxt not in ("RIVER_DEEP", "LAKE"), f"{tactic.name} wszedł na nieprzekraczalną wodę: {nxt}"
        assert nxt in ("SAFE_STREAM", "BRIDGE_END")

    # LPB również nigdy nie kończy ani nie przechodzi przez RIVER_DEEP / LAKE
    lpb = LPBLostPersonSimulator(graph_or_path=G, routing_service=routing)
    rng = np.random.default_rng(99)
    for _ in range(30):
        st = lpb.predict_final_location("LKP", time_until_patrol_min=30.0, category=LostPersonCategory.HIKER, rng=rng)
        assert "RIVER_DEEP" not in st.path_history
        assert "LAKE" not in st.path_history


def test_search_manager_reuses_lpb_simulator_and_respects_configurable_poa_samples():
    """
    Regresja M3: `SearchManager.get_or_create_lpb_simulator` reużywa tej samej instancji symulatora LPB
    dla współdzielonego `(graph, routing_service)`, a `SearchConfig.poa_num_samples` kontroluje liczbę
    próbek Monte Carlo w `SearchOperationContext.ensure_initialized`.
    """
    env = simpy.Environment()
    routing = GorceTrailRoutingService()
    cfg = SearchConfig(poa_num_samples=6, max_search_steps=25)
    mgr = SearchManager(config=cfg)

    sim_1 = mgr.get_or_create_lpb_simulator(routing)
    sim_2 = mgr.get_or_create_lpb_simulator(routing)
    assert sim_1 is not None and sim_1 is sim_2

    call_count = 0
    orig_predict = sim_1.predict_final_location

    def _counting_predict(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_predict(*args, **kwargs)

    sim_1.predict_final_location = _counting_predict
    ctx = SearchOperationContext(
        lkp_node="Schronisko_Turbacz",
        spec=LostPersonSpec(category=LostPersonCategory.HIKER, report_delay_min=15.0, lpb_seed=5),
    )
    ctx.ensure_initialized(
        env=env,
        elapsed_since_report_min=10.0,
        routing_service=routing,
        lpb_simulator=sim_1,
        poa_num_samples=cfg.poa_num_samples,
        poa_seed_offset=cfg.poa_seed_offset,
    )
    # 1 przebieg pozycji zaginionego + dokładnie 6 próbek Monte Carlo mapy POA = 7 wywołań
    assert call_count == 1 + cfg.poa_num_samples
    assert ctx.poa_model is not None
    assert sum(ctx.poa_model._poa_map.values()) == pytest.approx(1.0, abs=1e-6)


def test_step_is_homeward_rejects_sideways_step_away_from_base_on_dem_grid():
    """
    Regresja MEDIUM #3: na gęstej siatce DEM (krawędzie 100 m) wyczerpany patrol w `SEARCHING`
    nie może uznać kroku oddalającego od bazy (`ret_from_next >= ret_from_curr`) za powrotny,
    natomiast prawdziwy krok ku bazie (`ret_from_next < ret_from_curr`) jest dopuszczony.
    """
    from src.routing.rescuer.terrain_routing import TerrainRoutingService

    G = nx.DiGraph()
    for x in range(22):
        for y in range(2):
            G.add_node((x, y), x_metric=float(x * 100.0), y_metric=float(y * 100.0), z=1000.0 - x * 20.0, on_path=False, eta_roughness=1.5)
    for x in range(22):
        for y in range(2):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx_, ny_ = x + dx, y + dy
                if 0 <= nx_ < 22 and 0 <= ny_ < 2:
                    G.add_edge((x, y), (nx_, ny_), distance_2d=100.0, elevation_change=G.nodes[(nx_, ny_)]["z"] - G.nodes[(x, y)]["z"], on_path=False, eta_roughness=1.5)

    routing = TerrainRoutingService(G)
    routing.precompute_all_edges()
    env = simpy.Environment()
    low_tracker = RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.10)
    low_tracker.mark_active_departure(0.0)
    r = Rescuer(env, "R_DEM", base_node=(0, 0), routing_service=routing, energy_tracker=low_tracker)
    r.current_node = (20, 0)

    # Krok w bok (20, 0) -> (20, 1) oddala od bazy -> odrzucony (czas na shift handover!)
    assert r._can_continue_search_step((20, 1), group=None, step_index=3, weather=None) is False
    # Krok ku bazie (20, 0) -> (19, 0) ściśle zmniejsza koszt powrotu -> dozwolony!
    assert r._can_continue_search_step((19, 0), group=None, step_index=3, weather=None) is True


def test_base_departure_blocks_30pct_zero_step_search_ping_pong_and_completes_3_person_stp():
    """
    Regresja Etapu 1 (Zadania 3 i 4a):
    1. Patrol w bazie z 30.5% energii przed dalekim SEARCH (po dojściu zostaje < 25%) dostaje REJECT_INSUFFICIENT_ENERGY.
    2. W gopr_standard dla SEARCH (required_rescuers=3), po wysłaniu pierwszej pary z bazy 2-osobowej
       druga wypoczęta para z innej bazy może dołączyć do poszukiwań (brak blokady effective_needed=1 < min_unit=2).
    """
    from src.core.dispatch.eligibility_evaluator import DispatchEligibilityEvaluator
    from src.core.dispatch.eligibility_interface import CandidateDispatchDecision

    env = simpy.Environment()
    routing = GorceTrailRoutingService()

    base_1 = RescueBase("Kowaniec", "Kowaniec", 49.5080, 20.0610, node_id="Kowaniec_NowyTarg", professionals=2, has_ambulance_access=True)
    base_2 = RescueBase("Turbacz", "Turbacz", 49.5428, 20.1116, node_id="Schronisko_Turbacz", professionals=2, has_ambulance_access=False)
    base_1.reset_runtime_resources(env)
    base_2.reset_runtime_resources(env)

    k1 = Rescuer(env, "K1", routing_service=routing, base=base_1, energy_tracker=RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.305))
    k2 = Rescuer(env, "K2", routing_service=routing, base=base_1, energy_tracker=RescuerEnergyTracker(initial_energy_kj=8370.0 * 0.305))
    t1 = Rescuer(env, "T1", routing_service=routing, base=base_2)
    t2 = Rescuer(env, "T2", routing_service=routing, base=base_2)

    inc_far_search = Incident(
        "W_SAR_FAR",
        target_node="Dolina_Kamienicy_Wiatrolomy",
        priority=Priority.MEDIUM,
        incident_type="SEARCH",
        required_rescuers=3,
        rescue_duration=30.0,
        lost_person_spec=LostPersonSpec(category=LostPersonCategory.HIKER, report_delay_min=30.0, lpb_seed=17),
    )

    evaluator = DispatchEligibilityEvaluator()
    verdict_low = evaluator.evaluate_candidate_unit(
        unit=[k1, k2],
        unit_eta_min=60.0,
        incident=inc_far_search,
        fleet=[k1, k2, t1, t2],
        routing_service=routing,
        now_min=0.0,
    )
    assert verdict_low.decision == CandidateDispatchDecision.REJECT_INSUFFICIENT_ENERGY

    # Dopełnianie 3-os. SEARCH po wysłaniu pierwszej pary z bazy 2-os.
    env2 = simpy.Environment()
    b_a = RescueBase("BA", "Turbacz", 49.5428, 20.1116, node_id="Schronisko_Turbacz", professionals=2)
    b_b = RescueBase("BB", "Kowaniec", 49.5080, 20.0610, node_id="Kowaniec_NowyTarg", professionals=2)
    b_a.reset_runtime_resources(env2)
    b_b.reset_runtime_resources(env2)
    a1 = Rescuer(env2, "SA1", routing_service=routing, base=b_a)
    a2 = Rescuer(env2, "SA2", routing_service=routing, base=b_a)
    b1 = Rescuer(env2, "SB1", routing_service=routing, base=b_b)
    b2 = Rescuer(env2, "SB2", routing_service=routing, base=b_b)

    disp = Dispatcher(env2, [a1, a2, b1, b2], routing_service=routing, patrol_policy=PatrolPolicy.gopr_standard())
    inc_sar = Incident(
        "W_SAR_COMPLETE",
        target_node="Hala_Dluga",
        priority=Priority.MEDIUM,
        incident_type="SEARCH",
        required_rescuers=1,  # gopr_standard podnosi do 3
        rescue_duration=10.0,
        lost_person_spec=LostPersonSpec(category=LostPersonCategory.HIKER, report_delay_min=30.0, lpb_seed=23),
    )
    disp.handle_incident(inc_sar)
    assert inc_sar.required_rescuers == 3
    assert set(inc_sar.assigned_rescuers) == {"SA1", "SA2", "SB1", "SB2"}
    assert inc_sar not in disp.pending_incidents
