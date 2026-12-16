import tempfile
from pathlib import Path
import pytest

from src.core.incident import Priority
from src.metrics.simulation_runner import (
    BenchmarkDataset,
    BaseStaffing,
    run_simulation_evaluation,
    SimulationResults
)


def test_benchmark_dataset_class_features():
    """
    Weryfikacja obiektowych możliwości klasy BenchmarkDataset:
    - generowanie, długość, iteracja, indeksowanie,
    - metryki zbioru: total_duration_hours, priority_breakdown,
    - klonowanie,
    - zapis i odczyt z pliku JSON z metadanymi.
    """
    dataset = BenchmarkDataset.generate(num_incidents=30, seed=123)

    # Protokół kolekcji
    assert len(dataset) == 30
    assert dataset[0].incident_id == "BENCH_001"
    assert sum(1 for _ in dataset) == 30

    # Metadane i analizy
    assert dataset.total_duration_hours > 0.0
    breakdown = dataset.priority_breakdown
    assert isinstance(breakdown, dict)
    assert sum(breakdown.values()) == 30

    # Klonowanie (głęboka kopia obiektów Incident)
    cloned = dataset.clone()
    assert len(cloned) == 30
    cloned[0].is_resolved = True
    assert dataset[0].is_resolved is False  # Oryginał nie może zostać zmutowany!

    # Zapis i odczyt z JSON
    with tempfile.TemporaryDirectory() as tmp_dir:
        json_path = Path(tmp_dir) / "bench_dataset.json"
        dataset.save_to_json(json_path)

        loaded = BenchmarkDataset.load_from_json(json_path)
        assert len(loaded) == 30
        assert loaded.seed == 123
        assert loaded[0].incident_id == "BENCH_001"
        assert loaded.priority_breakdown == dataset.priority_breakdown


def test_benchmark_generation_and_reproducibility():
    """
    Weryfikacja generowania wzorcowego zbioru 100 wypadków (Common Random Numbers):
    - liczba zdarzeń: dokładnie 100,
    - czasy zgłoszeń są ściśle rosnące (oś czasu SimPy),
    - determinizm z ziarna (seed=42): dwa wywołania dają identyczne zdarzenia.
    """
    bench1 = BenchmarkDataset.generate(num_incidents=100, seed=42)
    bench2 = BenchmarkDataset.generate(num_incidents=100, seed=42)

    assert len(bench1) == 100
    assert len(bench2) == 100

    # Sprawdzenie monotoniczności czasu
    for i in range(len(bench1) - 1):
        assert bench1[i].created_at < bench1[i + 1].created_at

    # Sprawdzenie pełnej powtarzalności (Common Random Numbers)
    for inc1, inc2 in zip(bench1, bench2):
        assert inc1.incident_id == inc2.incident_id
        assert inc1.target_node == inc2.target_node
        assert inc1.priority == inc2.priority
        assert inc1.created_at == inc2.created_at


def test_base_staffing_structure_and_conversion():
    """Weryfikacja uniwersalnego konwertera BaseStaffing.from_any()."""
    # 1. Z int
    s1 = BaseStaffing.from_any(3)
    assert s1.professionals == 3
    assert s1.volunteers == 0
    assert s1.quads == 0
    assert s1.total_rescuers == 3

    # 2. Ze słownika
    s2 = BaseStaffing.from_any({"professionals": 2, "volunteers": 1, "quads": 1})
    assert s2.professionals == 2
    assert s2.volunteers == 1
    assert s2.quads == 1
    assert s2.total_rescuers == 4

    # 3. Z obiektu
    s3 = BaseStaffing.from_any(s2)
    assert s3 is s2


def test_run_simulation_evaluation_metrics():
    """
    Weryfikacja uruchomienia symulacji dla zadanej dyslokacji baz:
    sprawdzamy wyliczenie średnich czasów reakcji i funkcji kosztu J.
    """
    incidents = BenchmarkDataset.generate(num_incidents=5, seed=7, peak_mean=10.0, off_peak_mean=15.0)

    # Elastyczna obsada: na Turbaczu 2 zawodowców, na Starych Wierchach 1 ochotnik, w Kowańcu 1 quad
    allocation = {
        "Schronisko_Turbacz": BaseStaffing(professionals=2),
        "Stare_Wierchy": BaseStaffing(volunteers=1),
        "Kowaniec_NowyTarg": BaseStaffing(quads=1)
    }

    results = run_simulation_evaluation(allocation=allocation, benchmark_incidents=incidents)

    assert isinstance(results, SimulationResults)
    assert results.total_incidents == 5
    assert results.resolved_count > 0
    assert len(results.response_times) > 0
    assert results.mean_response_time > 0.0

    fitness = results.compute_fitness()
    assert fitness > 0.0

    summary = results.summary_dict()
    assert "fitness_score_J" in summary
    assert "mean_response_time_min" in summary


def test_flexible_base_staffing_with_quads_and_volunteers():
    """
    Weryfikacja pełnej elastyczności:
    testujemy umieszczenie quada na Turbaczu (szczyt) i miksu ochotników na Knurowskiej.
    """
    incidents = BenchmarkDataset.generate(num_incidents=6, seed=88, peak_mean=10.0)

    # Zaawansowana konfiguracja: quad na Turbaczu!
    flexible_alloc = {
        "Schronisko_Turbacz": BaseStaffing(professionals=1, quads=1),
        "Przelecz_Knurowska": BaseStaffing(volunteers=2)
    }

    results = run_simulation_evaluation(allocation=flexible_alloc, benchmark_incidents=incidents)

    assert results.total_incidents == 6
    assert results.resolved_count >= 1
    assert results.mean_response_time > 0.0


def test_allocation_comparison_sensitivity():
    """
    Weryfikacja wrażliwości silnika:
    sprawdzamy, czy obsadzenie głównego węzła na Turbaczu (gdzie jest najwięcej wypadków)
    daje lepszy (niższy) czas reakcji niż obsadzenie wyłącznie odległej bazy dolnej.
    """
    incidents = BenchmarkDataset.generate(num_incidents=6, seed=123, peak_mean=12.0)

    # Konfiguracja Dobra: ratownicy na szczycie w Stacji Centralnej (Turbacz)
    good_alloc = {"Schronisko_Turbacz": 3}
    res_good = run_simulation_evaluation(allocation=good_alloc, benchmark_incidents=incidents)

    # Konfiguracja Gorsza: brak ratowników na szczycie, tylko 1 ratownik w Kowańcu
    poor_alloc = {"Kowaniec_NowyTarg": 1}
    res_poor = run_simulation_evaluation(allocation=poor_alloc, benchmark_incidents=incidents)

    assert res_good.mean_response_time < res_poor.mean_response_time
    assert res_good.compute_fitness() < res_poor.compute_fitness()


def test_zero_staffing_penalizes_censored_response_times():
    """
    Weryfikacja braku przekłamania średniej przy nieobsłużonych wezwaniach (cenzurowanie prawostronne):
    gdy obsada wynosi 0 ratowników, średni czas dotarcia i P95 muszą odzwierciedlać pełną karę oczekiwania.
    """
    incidents = BenchmarkDataset.generate(num_incidents=5, seed=19, peak_mean=15.0)
    empty_alloc = {"Schronisko_Turbacz": 0}
    res_empty = run_simulation_evaluation(allocation=empty_alloc, benchmark_incidents=incidents)

    assert res_empty.resolved_count == 0
    assert res_empty.unresolved_count == 5
    assert len(res_empty.response_times) == 0
    assert res_empty.mean_response_time >= 240.0
    assert res_empty.p95_response_time >= 240.0


def test_benchmark_dataset_json_preserves_report_delay_min():
    """Zapis i odczyt BenchmarkDataset do JSON zachowuje pole report_delay_min dla akcji SEARCH."""
    from src.core import SimulationConfig

    cfg = SimulationConfig.load_default()
    dataset = BenchmarkDataset.generate(num_incidents=25, seed=42, config=cfg)
    search_originals = [inc for inc in dataset if inc.incident_type == "SEARCH"]
    assert search_originals and any(inc.report_delay_min > 0.0 for inc in search_originals)

    with tempfile.TemporaryDirectory() as tmp_dir:
        json_path = Path(tmp_dir) / "bench_with_delays.json"
        dataset.save_to_json(json_path)
        loaded = BenchmarkDataset.load_from_json(json_path)

    for orig, rec in zip(dataset, loaded):
        assert rec.report_delay_min == pytest.approx(orig.report_delay_min)


def test_simulation_runner_verbose_mode_controls_stdout(capsys):
    """Domyślne verbose=False wycisza stdout w run_simulation_evaluation, a verbose=True wypisuje logi."""
    incidents = BenchmarkDataset.generate(num_incidents=3, seed=7, peak_mean=15.0)
    alloc = {"Schronisko_Turbacz": BaseStaffing(professionals=2)}

    run_simulation_evaluation(allocation=alloc, benchmark_incidents=incidents, verbose=False)
    captured_silent = capsys.readouterr()
    assert captured_silent.out == ""

    run_simulation_evaluation(allocation=alloc, benchmark_incidents=incidents, verbose=True)
    captured_verbose = capsys.readouterr()
    assert "[DYSPOZYTOR]" in captured_verbose.out


def test_simulation_results_reports_sar_and_evacuation_metrics():
    """SimulationResults zlicza metryki poszukiwań WiSAR (SEARCH) oraz ewakuacji do PRM."""
    from src.core import SimulationConfig

    cfg = SimulationConfig.load_default()
    dataset = BenchmarkDataset.generate(num_incidents=16, seed=42, peak_mean=40.0, config=cfg)
    bases = cfg.build_status_quo_bases()

    res = run_simulation_evaluation(
        allocation=bases,
        benchmark_incidents=dataset,
        config=cfg,
        weather_profile="summer",
        patrol_profile="gopr_pairs",
    )

    summary = res.summary_dict()
    assert res.search_total_count >= 1
    assert res.search_found_count <= res.search_total_count
    assert res.evacuated_count >= 1
    assert res.mean_evacuation_time > 0.0
    assert "search_found_count" in summary
    assert "mean_search_response_time_min" in summary
    assert "evacuated_count" in summary
    assert "mean_evacuation_time_min" in summary
