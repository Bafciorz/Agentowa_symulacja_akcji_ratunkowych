import math
import networkx as nx
import numpy as np
import pytest

from src.routing import (
    GorceTrailRoutingService,
    InjurySeverity,
    LPBLostPersonSimulator,
    LostPersonCategory,
    PandolfEnergyModel,
    RescueeBehaviorState,
    RescueeState,
    WeatherConditions,
)
from src.sar import (
    DrainageSearchTactic,
    LostPerson,
    LostPersonSpec,
    SearchConfig,
    SearchManager,
    SearchOperationContext,
)


def _add_edge(
    graph: nx.DiGraph,
    u: str,
    v: str,
    on_path: bool = True,
    eta: float = 1.0,
    is_stream: bool = False,
) -> None:
    du = graph.nodes[u]
    dv = graph.nodes[v]
    d2 = float(math.hypot(dv["x_metric"] - du["x_metric"], dv["y_metric"] - du["y_metric"]))
    dz = float(dv["z"] - du["z"])
    d3 = float(math.hypot(d2, dz))
    graph.add_edge(
        u,
        v,
        distance_2d=d2,
        distance_3d=d3,
        elevation_change=dz,
        on_path=on_path,
        eta_roughness=eta,
        is_stream=is_stream,
    )


def _build_trail_line_graph(steps: int = 12, step_m: float = 150.0) -> nx.DiGraph:
    G = nx.DiGraph()
    for i in range(steps + 1):
        G.add_node(f"N{i}", x_metric=i * step_m, y_metric=0.0, z=1000.0 - i * 5.0)
    for i in range(steps):
        _add_edge(G, f"N{i}", f"N{i + 1}", on_path=True, eta=1.0)
        _add_edge(G, f"N{i + 1}", f"N{i}", on_path=True, eta=1.0)
    return G


def _build_y_stream_graph() -> nx.DiGraph:
    """Symetryczny graf Y: 'Stream' i 'Dry' mają identyczną geometrię, różnią się tylko wodą."""
    G = nx.DiGraph()
    G.add_node("Junction", x_metric=0.0, y_metric=0.0, z=1000.0)
    G.add_node("Stream", x_metric=100.0, y_metric=100.0, z=980.0, near_water=True)
    G.add_node("Dry", x_metric=100.0, y_metric=-100.0, z=980.0, near_water=False)

    _add_edge(G, "Junction", "Stream", on_path=False, eta=1.2, is_stream=True)
    _add_edge(G, "Stream", "Junction", on_path=False, eta=1.2, is_stream=True)
    _add_edge(G, "Junction", "Dry", on_path=False, eta=1.2, is_stream=False)
    _add_edge(G, "Dry", "Junction", on_path=False, eta=1.2, is_stream=False)
    return G


def test_predict_final_location_respects_time_budget_and_zero_time():
    G = _build_trail_line_graph(steps=20, step_m=150.0)
    sim = LPBLostPersonSimulator(G)
    rng = np.random.default_rng(123)

    final_zero = sim.predict_final_location("N0", time_until_patrol_min=0.0, rng=rng)
    assert final_zero.current_node == "N0"
    assert final_zero.elapsed_time_min == pytest.approx(0.0)
    assert final_zero.energy == pytest.approx(2500.0)

    final_state = sim.predict_final_location(
        "N0",
        time_until_patrol_min=15.0,
        initial_energy=2500.0,
        category=LostPersonCategory.HIKER,
        rng=rng,
    )
    assert final_state.elapsed_time_min <= 15.0 + 1e-9
    assert final_state.elapsed_time_min == pytest.approx(15.0, abs=1e-6)
    assert final_state.current_node in G
    assert len(final_state.path_history) >= 2
    assert final_state.energy < 2500.0

    with pytest.raises(ValueError):
        sim.predict_final_location("NonExistent", time_until_patrol_min=10.0)
    with pytest.raises(ValueError):
        sim.predict_final_location("N0", time_until_patrol_min=-5.0)


def test_energy_exhaustion_immobilizes_lost_person():
    G = _build_trail_line_graph(steps=25, step_m=200.0)
    sim = LPBLostPersonSimulator(G)
    rng = np.random.default_rng(7)

    # Niska energia początkowa musi wyczerpać się daleko przed upływem 180 min
    final_state = sim.predict_final_location(
        "N0",
        time_until_patrol_min=180.0,
        initial_energy=35.0,
        category=LostPersonCategory.HIKER,
        rng=rng,
    )
    assert final_state.energy == pytest.approx(0.0)
    assert final_state.is_mobile is False
    assert final_state.behavior_state == RescueeBehaviorState.IMMOBILIZED
    assert final_state.elapsed_time_min < 180.0

    pos_before = final_state.current_node
    extra_step = sim.step(final_state, rng=rng)
    assert extra_step.action == "IMMOBILIZED"
    assert extra_step.travel_time_min == pytest.approx(0.0)
    assert extra_step.energy_spent_kj == pytest.approx(0.0)
    assert final_state.current_node == pos_before


def test_water_weight_attracts_drainage_following_and_blocks_dementia():
    G = _build_y_stream_graph()
    sim = LPBLostPersonSimulator(G)

    hiker_drainage = RescueeState(
        starting_node="Junction",
        category=LostPersonCategory.HIKER,
        behavior_state=RescueeBehaviorState.DRAINAGE_FOLLOWING,
    )
    w_stream = sim.evaluate_water_weight("Junction", "Stream", hiker_drainage)
    w_dry = sim.evaluate_water_weight("Junction", "Dry", hiker_drainage)
    assert w_stream > w_dry
    assert w_dry == pytest.approx(1.0)

    dementia_state = RescueeState(
        starting_node="Junction",
        category=LostPersonCategory.DEMENTIA,
        behavior_state=RescueeBehaviorState.OFF_PATH_WANDERING,
    )
    assert sim.evaluate_water_weight("Junction", "Stream", dementia_state) < 1.0

    rng = np.random.default_rng(42)
    picks = [sim.choose_next_node(hiker_drainage, rng=rng) for _ in range(100)]
    assert picks.count("Stream") > picks.count("Dry")

    # Wykonanie kroku przez krawędź ze strumieniem aktualizuje flagę near_water
    step_state = RescueeState(
        starting_node="Junction",
        category=LostPersonCategory.HIKER,
        behavior_state=RescueeBehaviorState.DRAINAGE_FOLLOWING,
        near_water=False,
    )
    # Usuń suchą gałąź na chwilę w osobnym grafie lub przetestuj bezpośrednio na 1-krawędziowym
    G_only_stream = G.edge_subgraph([("Junction", "Stream")]).copy()
    sim_stream = LPBLostPersonSimulator(G_only_stream)
    res = sim_stream.step(step_state, rng=np.random.default_rng(1))
    assert res.to_node == "Stream"
    assert step_state.near_water is True


def test_apply_injury_is_idempotent_and_monotonic():
    G = _build_trail_line_graph(steps=4)
    sim = LPBLostPersonSimulator(G)
    state = RescueeState(starting_node="N0", speed_factor=0.6)

    sim.apply_injury(state, InjurySeverity.MINOR)
    assert state.injury == InjurySeverity.MINOR
    assert state.speed_factor == pytest.approx(0.6 * 0.55)
    assert state.is_mobile is True

    # Powtórne nałożenie MINOR nie kumuluje spadku prędkości
    sim.apply_injury(state, InjurySeverity.MINOR)
    assert state.speed_factor == pytest.approx(0.6 * 0.55)

    # Pogorszenie do MODERATE liczone jest od base_speed_factor (0.6), nie od 0.33
    sim.apply_injury(state, InjurySeverity.MODERATE)
    assert state.injury == InjurySeverity.MODERATE
    assert state.speed_factor == pytest.approx(0.6 * 0.22)

    # Brak degradacji w dół (MODERATE nie wraca do MINOR)
    sim.apply_injury(state, InjurySeverity.MINOR)
    assert state.injury == InjurySeverity.MODERATE
    assert state.speed_factor == pytest.approx(0.6 * 0.22)

    # SEVERE natychmiast unieruchamia
    sim.apply_injury(state, InjurySeverity.SEVERE)
    assert state.injury == InjurySeverity.SEVERE
    assert state.is_mobile is False
    assert state.behavior_state == RescueeBehaviorState.IMMOBILIZED


def test_injury_hazard_increases_on_steep_wet_stream_terrain():
    G = nx.DiGraph()
    G.add_node("FlatA", x_metric=0.0, y_metric=0.0, z=1000.0)
    G.add_node("FlatB", x_metric=200.0, y_metric=0.0, z=1000.0)
    G.add_node("SteepA", x_metric=0.0, y_metric=500.0, z=1000.0)
    G.add_node("SteepB", x_metric=150.0, y_metric=500.0, z=880.0, near_water=True)

    _add_edge(G, "FlatA", "FlatB", on_path=True, eta=1.0, is_stream=False)
    _add_edge(G, "SteepA", "SteepB", on_path=False, eta=2.0, is_stream=True)

    sim = LPBLostPersonSimulator(G)
    good_weather = WeatherConditions()
    bad_weather = WeatherConditions(rain_mm_h=15.0, visibility_m=20.0)

    flat_state = RescueeState(starting_node="FlatA")
    steep_state = RescueeState(starting_node="SteepA", has_flashlight=False)

    rng_flat = np.random.default_rng(101)
    rng_steep = np.random.default_rng(101)
    n_trials = 1500
    flat_injuries = sum(
        1
        for _ in range(n_trials)
        if sim.evaluate_injury_risk("FlatA", "FlatB", flat_state, good_weather, rng_flat)
        != InjurySeverity.NONE
    )
    steep_injuries = sum(
        1
        for _ in range(n_trials)
        if sim.evaluate_injury_risk("SteepA", "SteepB", steep_state, bad_weather, rng_steep)
        != InjurySeverity.NONE
    )
    assert steep_injuries > flat_injuries * 5


def test_darkness_without_flashlight_causes_staying_put_and_keeps_trail_memory():
    G = _build_trail_line_graph(steps=5)
    sim = LPBLostPersonSimulator(G)
    dark_weather = WeatherConditions(visibility_m=10.0)
    rng = np.random.default_rng(99)

    stay_count = 0
    for _ in range(200):
        state = RescueeState(
            starting_node="N0",
            has_flashlight=False,
            is_on_trail=True,
            behavior_state=RescueeBehaviorState.ROUTE_TRAVELING,
        )
        new_mode = sim.resolve_behavior_state(state, weather=dark_weather, rng=rng)
        if new_mode == RescueeBehaviorState.STAYING_PUT:
            stay_count += 1
            # Tymczasowe zatrzymanie nie wymazuje faktu, że osoba była na szlaku
            assert state.is_on_trail is True

    assert stay_count >= 130  # >65% przy teoretycznym >=75%

    # Po wyjściu z STAYING_PUT w dzień pamięć is_on_trail pozwala wrócić na szlak
    resumed_state = RescueeState(
        starting_node="N0",
        has_flashlight=True,
        is_on_trail=True,
        behavior_state=RescueeBehaviorState.STAYING_PUT,
    )
    resumed_modes = [
        sim.resolve_behavior_state(resumed_state, weather=WeatherConditions(), rng=np.random.default_rng(i))
        for i in range(40)
    ]
    assert RescueeBehaviorState.ROUTE_TRAVELING in resumed_modes


def test_categories_and_lost_person_adapter_and_gorce_graph():
    G = _build_trail_line_graph(steps=30, step_m=100.0)
    sim = LPBLostPersonSimulator(G)

    runner = sim.predict_final_location(
        "N0",
        time_until_patrol_min=20.0,
        category=LostPersonCategory.TRAIL_RUNNER,
        rng=np.random.default_rng(5),
    )
    gatherer = sim.predict_final_location(
        "N0",
        time_until_patrol_min=20.0,
        category=LostPersonCategory.GATHERER,
        rng=np.random.default_rng(5),
    )
    assert runner.base_speed_factor > gatherer.base_speed_factor
    assert int(runner.current_node[1:]) >= int(gatherer.current_node[1:])

    lp = LostPerson(
        lkp_node="N0",
        category=LostPersonCategory.BACKCOUNTRY_SKIER,
        lpb_simulator=sim,
    )
    resolved = lp.resolve_final_location(
        time_until_patrol_min=15.0,
        rng=np.random.default_rng(11),
    )
    assert lp.current_node == resolved.current_node
    assert resolved.elapsed_time_min <= 15.0 + 1e-9

    gorce_routing = GorceTrailRoutingService()
    gorce_sim = LPBLostPersonSimulator(routing_service=gorce_routing)
    gorce_final = gorce_sim.predict_final_location(
        "Schronisko_Turbacz",
        time_until_patrol_min=45.0,
        category=LostPersonCategory.HIKER,
        rng=np.random.default_rng(2026),
    )
    assert gorce_final.current_node in gorce_routing.graph
    assert gorce_final.elapsed_time_min <= 45.0 + 1e-9


def test_search_manager_detection_radius_distance_and_pod():
    G = nx.DiGraph()
    G.add_node("R0", x_metric=0.0, y_metric=0.0, z=800.0)
    G.add_node("Near50", x_metric=30.0, y_metric=40.0, z=800.0)      # dist = 50 m
    G.add_node("Mid200", x_metric=200.0, y_metric=0.0, z=800.0)      # dist = 200 m
    G.add_node("Far300", x_metric=300.0, y_metric=0.0, z=800.0)      # dist = 300 m

    manager = SearchManager(SearchConfig(base_pod=1.0))
    day = WeatherConditions(visibility_m=1000.0)
    fog = WeatherConditions(visibility_m=20.0)

    assert manager.get_detection_radius_m(day) == pytest.approx(250.0)
    assert manager.get_detection_radius_m(fog) == pytest.approx(100.0)
    assert manager.calculate_distance_m("R0", "Near50", G) == pytest.approx(50.0)
    assert manager.calculate_distance_m("R0", "R0", G) == pytest.approx(0.0)

    rescuee_200 = RescueeState(starting_node="Mid200")
    assert manager.check_detection("R0", rescuee_200, G, weather=day) is True
    assert manager.check_detection("R0", rescuee_200, G, weather=fog) is False

    rescuee_300 = RescueeState(starting_node="Far300")
    assert manager.check_detection("R0", rescuee_300, G, weather=day) is False

    zero_pod_mgr = SearchManager(SearchConfig(base_pod=0.0))
    assert zero_pod_mgr.check_detection("R0", RescueeState(starting_node="R0"), G, weather=day) is False

    prob_mgr = SearchManager(SearchConfig(base_pod=0.85))
    rng_day = np.random.default_rng(77)
    rng_fog = np.random.default_rng(77)
    rescuee_50 = RescueeState(starting_node="Near50")
    day_hits = sum(prob_mgr.check_detection("R0", rescuee_50, G, day, rng_day) for _ in range(1000))
    fog_hits = sum(prob_mgr.check_detection("R0", rescuee_50, G, fog, rng_fog) for _ in range(1000))
    assert 780 <= day_hits <= 920
    assert fog_hits < day_hits


def test_drainage_tactic_choose_next_node_prefers_unvisited_valleys():
    G = nx.DiGraph()
    G.add_node("Start", x_metric=0.0, y_metric=0.0, z=1000.0)
    G.add_node("VisitedValley", x_metric=0.0, y_metric=-100.0, z=900.0, near_water=True)
    G.add_node("UnvisitedValley", x_metric=100.0, y_metric=0.0, z=910.0, near_water=True)
    G.add_node("UnvisitedPeak", x_metric=-100.0, y_metric=0.0, z=1150.0)

    _add_edge(G, "Start", "VisitedValley", is_stream=True)
    _add_edge(G, "Start", "UnvisitedValley", is_stream=True)
    _add_edge(G, "Start", "UnvisitedPeak", is_stream=False)

    routing = GorceTrailRoutingService(graph=G)
    tactic = DrainageSearchTactic(max_radius_m=1000.0)
    ctx = SearchOperationContext(
        lkp_node="Start",
        spec=LostPersonSpec(category=LostPersonCategory.HIKER),
        visited_nodes={"Start", "VisitedValley"},
    )

    # Deterministyczny wybór wybiera nieodwiedzoną dolinę ze strumieniem
    best = tactic.choose_next_node("P1", "Start", context=ctx, routing_service=routing, rng=None)
    assert best == "UnvisitedValley"

    # Stochastyczny również omija odwiedzone i silnie preferuje dolinę względem szczytu
    rng = np.random.default_rng(55)
    choices = [
        tactic.choose_next_node("P1", "Start", context=ctx, routing_service=routing, rng=rng)
        for _ in range(200)
    ]
    assert "VisitedValley" not in choices
    assert choices.count("UnvisitedValley") > choices.count("UnvisitedPeak")

    # Gdy wszystkie węzły odwiedzone, taktyka zgłasza wyczerpanie (przełączenie TacticPipeline -> BayesianPOA)
    ctx.visited_nodes.update({"UnvisitedValley", "UnvisitedPeak"})
    assert tactic.is_exhausted("Start", context=ctx, routing_service=routing) is True
    assert tactic.choose_next_node("P1", "Start", context=ctx, routing_service=routing) is None


def test_consume_energy_move_rest_and_depletion():
    G = _build_trail_line_graph(steps=2, step_m=200.0)
    sim = LPBLostPersonSimulator(G)

    rest_state = RescueeState(starting_node="N0", initial_energy=500.0)
    spent_rest = sim.consume_energy(rest_state, "N0", "N0", travel_time_min=10.0)
    assert spent_rest == pytest.approx(PandolfEnergyModel().calculate_rest_energy(10.0, WeatherConditions()))
    assert rest_state.energy == pytest.approx(500.0 - spent_rest)
    assert rest_state.is_mobile is True

    move_state = RescueeState(starting_node="N0", initial_energy=5.0)
    spent_move = sim.consume_energy(move_state, "N0", "N1", travel_time_min=5.0)
    assert spent_move == pytest.approx(5.0)
    assert move_state.energy == pytest.approx(0.0)
    assert move_state.is_mobile is False
    assert move_state.behavior_state == RescueeBehaviorState.IMMOBILIZED
