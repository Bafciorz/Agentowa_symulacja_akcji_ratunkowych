import copy
import json
from pathlib import Path
import tempfile

import pytest

from src.core import (
    DEFAULT_SIMULATION_CONFIG_PATH,
    PatrolPolicy,
    Priority,
    SimulationConfig,
)
from src.core.stochastic_generator import ConstantArrivalProcess, PoissonArrivalProcess
from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation


def test_load_default_simulation_config_structure_and_paths():
    """Weryfikacja wczytania domyślnego config/simulation_config.json i wszystkich sekcji."""
    assert DEFAULT_SIMULATION_CONFIG_PATH.exists()

    cfg = SimulationConfig.load_default()
    assert cfg.paths.candidate_bases_path.exists()
    assert cfg.paths.terrain_graph_pkl_path.name == "gorce_terrain_grid.pkl"
    assert cfg.paths.terrain_graph_pkl_path.parent.name == "graphs"
    assert cfg.paths.terrain_graph_graphml_path.parent.name == "graphs"
    assert cfg.arrival_process.process_type == "poisson_nhpp"
    assert cfg.arrival_process.peak_mean_min == pytest.approx(120.0)
    assert cfg.arrival_process.off_peak_mean_min == pytest.approx(480.0)

    assert len(cfg.incident_types) == 4
    codes = {t.category_code for t in cfg.incident_types}
    assert codes == {"LOW", "HIGH", "CRITICAL", "SEARCH"}

    assert cfg.default_weather_profile == "default"
    assert {"default", "summer", "winter", "winter_blizzard"}.issubset(cfg.weather_profiles.keys())
    assert cfg.get_weather("summer").env_modifier > cfg.get_weather("winter").env_modifier

    assert cfg.default_patrol_profile == "gopr_standard"
    std_policy = cfg.get_patrol_policy()
    assert isinstance(std_policy, PatrolPolicy)
    assert std_policy.min_patrol_size == 2
    assert std_policy.search_team_size == 3
    assert std_policy.stretcher_team_size == 4
    assert std_policy.disable_quads is True

    assert len(cfg.spatial.trail_hotspots) >= 10
    assert len(cfg.spatial.search_hotspots) >= 5
    assert cfg.staffing.max_active_bases == 4
    assert cfg.staffing.professionals == 6
    assert cfg.staffing.volunteers == 6
    assert cfg.staffing.quads == 0


def test_simulation_config_json_roundtrip():
    """Zapisanie i ponowne wczytanie konfiguracji daje identyczny słownik."""
    cfg = SimulationConfig.load_default()

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "roundtrip_config.json"
        cfg.save_to_json(out_path)
        reloaded = SimulationConfig.from_json(out_path)

    assert reloaded.to_dict() == cfg.to_dict()


def test_weather_copy_isolation_and_unknown_profiles():
    """get_weather zwraca kopię (brak mutacji konfiguracji), a nieznany profil rzuca KeyError."""
    cfg = SimulationConfig.load_default()
    summer = cfg.get_weather("summer")
    summer.snow_cm = 99.0
    assert cfg.get_weather("summer").snow_cm == 0.0

    with pytest.raises(KeyError):
        cfg.get_weather("tropical_monsoon")

    with pytest.raises(KeyError):
        cfg.get_patrol_policy("non_existent_policy")


def test_build_incident_generator_and_plug_and_play_override():
    """
    Zmiana parametrów wyłącznie w JSON (wagi kategorii, proces stały, wagi lokalizacji,
    rozkład opóźnienia zgłoszenia SEARCH) bez dotykania kodu zmienia strumień zdarzeń.
    """
    raw = SimulationConfig.load_default().to_dict()
    raw["arrival_process"]["type"] = "constant"
    raw["arrival_process"]["constant_interval_min"] = 12.5
    raw["incident_types"] = [
        {
            "name": "SEARCH",
            "category_code": "SEARCH",
            "priority": "MEDIUM",
            "weight": 1.0,
            "required_rescuers": 1,
            "duration_triangular_min": [40.0, 50.0, 60.0],
            "report_delay_triangular_min": [30.0, 45.0, 90.0],
            "description": "Testowe poszukiwanie",
        }
    ]
    raw["spatial"]["search_node_weights"] = {"Kudlon": 100.0, "Obidowiec": 0.0}

    with tempfile.TemporaryDirectory() as tmp_dir:
        custom_path = Path(tmp_dir) / "empirical_gopr.json"
        custom_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        cfg = SimulationConfig.from_json(custom_path)

    gen = cfg.build_incident_generator(seed=7)
    assert isinstance(gen.arrival_process, ConstantArrivalProcess)
    assert gen.get_next_delay(0.0) == pytest.approx(12.5)

    for i in range(10):
        inc = gen.generate_incident(sim_time_minutes=i * 12.5)
        assert inc.incident_type == "SEARCH"
        assert inc.priority == Priority.MEDIUM
        assert inc.target_node == "Kudlon"
        assert 40.0 <= inc.rescue_duration <= 60.0
        assert 30.0 <= inc.report_delay_min <= 90.0

    # Domyślny generator NHPP również buduje się poprawnie i dla non-SEARCH zachowuje report_delay_min == 0
    default_cfg = SimulationConfig.load_default()
    default_gen = default_cfg.build_incident_generator(seed=42)
    assert isinstance(default_gen.arrival_process, PoissonArrivalProcess)
    generated = [default_gen.generate_incident(float(i * 20)) for i in range(40)]
    non_search = [inc for inc in generated if inc.incident_type != "SEARCH"]
    search_incs = [inc for inc in generated if inc.incident_type == "SEARCH"]
    assert non_search and all(inc.report_delay_min == 0.0 for inc in non_search)
    assert search_incs and all(30.0 <= inc.report_delay_min <= 120.0 for inc in search_incs)


def test_status_quo_bases_and_budget_validation():
    """Układ Status Quo z JSON-a mieści się w budżecie i ograniczeniach fizycznych baz."""
    cfg = SimulationConfig.load_default()
    status_quo = cfg.build_status_quo_bases()
    assert len(status_quo) == 4
    assert cfg.validate_staffing_against_budget(status_quo) == []

    # Przekroczenie budżetu zawodowców i quadów jest wykrywane
    catalog = cfg.load_base_catalog()
    over_budget = catalog.build_configuration(
        {
            "Schronisko_Turbacz": {"professionals": 4, "quads": 1},
            "Kowaniec_NowyTarg": {"professionals": 4, "volunteers": 2, "quads": 0},
        }
    )
    violations = cfg.validate_staffing_against_budget(over_budget)
    assert any("zawodowych" in v for v in violations)
    assert any("quadów" in v for v in violations)


def test_invalid_configs_raise_value_error():
    """Walidacja wykrywa błędne parametry w pliku JSON."""
    base_data = SimulationConfig.load_default().to_dict()

    bad_weather = copy.deepcopy(base_data)
    bad_weather["default_weather_profile"] = "missing"
    with pytest.raises(ValueError, match="Domyślny profil pogody"):
        SimulationConfig.from_dict(bad_weather)

    bad_patrol = copy.deepcopy(base_data)
    bad_patrol["default_patrol_profile"] = "missing"
    with pytest.raises(ValueError, match="Domyślny profil patroli"):
        SimulationConfig.from_dict(bad_patrol)

    bad_tri = copy.deepcopy(base_data)
    bad_tri["incident_types"][0]["duration_triangular_min"] = [30.0, 10.0, 20.0]
    with pytest.raises(ValueError, match="min <= mode <= max"):
        SimulationConfig.from_dict(bad_tri)

    bad_arrival = copy.deepcopy(base_data)
    bad_arrival["arrival_process"]["type"] = "weibull"
    with pytest.raises(ValueError, match="Nieobsługiwany typ procesu napływu"):
        SimulationConfig.from_dict(bad_arrival)


def test_end_to_end_simulation_runner_with_config_profiles():
    """
    Integracja SimulationConfig z BenchmarkDataset.generate() i run_simulation_evaluation():
    profil 'winter' wydłuża średni czas reakcji względem 'summer' dla tego samego zbioru wypadków.
    """
    cfg = SimulationConfig.load_default()
    dataset = BenchmarkDataset.generate(num_incidents=8, seed=11, peak_mean=30.0, config=cfg)
    assert len(dataset) == 8

    bases = cfg.build_status_quo_bases()
    res_summer = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        config=cfg,
        weather_profile="summer",
        patrol_profile="gopr_pairs",
    )
    res_winter = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        config=cfg,
        weather_profile="winter",
        patrol_profile="gopr_pairs",
    )

    assert res_summer.total_incidents == 8
    assert res_winter.total_incidents == 8
    assert res_summer.resolved_count >= 1
    assert res_winter.mean_response_time > res_summer.mean_response_time


def test_search_dispatch_and_quads_config_sections():
    """Weryfikacja nowych sekcji 'search', 'dispatch', 'gopr_standard_quads' oraz walidacji."""
    cfg = SimulationConfig.load_default()

    search_cfg = cfg.build_search_config()
    assert search_cfg.day_detection_radius_m == pytest.approx(250.0)
    assert search_cfg.fog_detection_radius_m == pytest.approx(100.0)
    assert search_cfg.base_pod == pytest.approx(0.85)
    assert search_cfg.poa_num_samples == 48
    assert cfg.build_search_manager().config == search_cfg

    disp_cfg = cfg.build_dispatch_eligibility_config()
    assert disp_cfg.first_responder_min_eta_gain_min == pytest.approx(5.0)
    assert disp_cfg.enforce_energy_threshold is True
    assert disp_cfg.enforce_equipment_check is True
    assert cfg.build_dispatch_eligibility_evaluator().config == disp_cfg

    quad_policy = cfg.get_patrol_policy("gopr_standard_quads")
    assert quad_policy.disable_quads is False
    assert quad_policy.min_patrol_size == 2
    assert quad_policy.search_team_size == 3
    assert quad_policy.stretcher_team_size == 4

    sq_quads = cfg.build_status_quo_quads_bases()
    assert len(sq_quads) == 4
    assert sum(b.quads for b in sq_quads) > 0
    for b in sq_quads:
        assert b.validate_allocation() == []

    # Walidacja błędnych wartości w sekcjach search i dispatch
    raw = cfg.to_dict()
    bad_pod = copy.deepcopy(raw)
    bad_pod["search"]["base_pod"] = 1.5
    with pytest.raises(ValueError, match="base_pod"):
        SimulationConfig.from_dict(bad_pod)

    bad_disp = copy.deepcopy(raw)
    bad_disp["dispatch"]["first_responder_min_eta_gain_min"] = -1.0
    with pytest.raises(ValueError, match="first_responder_min_eta_gain_min"):
        SimulationConfig.from_dict(bad_disp)
