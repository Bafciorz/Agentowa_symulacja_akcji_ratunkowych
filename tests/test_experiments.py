import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from experiments.framework import (
    DefaultFitnessEvaluator,
    ExperimentScenario,
    ExperimentVariant,
    JsonAllocationProvider,
    MetricSpec,
    MonteCarloRunner,
    RandomBudgetAllocationProvider,
    StaticAllocationProvider,
    build_default_metrics,
    compute_metric_stats,
    recompute_fitness_from_raw,
)
from experiments.run_experiments import run_experiment_campaign
from src.core import SimulationConfig


def test_random_budget_allocation_provider_respects_all_constraints():
    """Losowy generator baz zawsze zwraca konfigurację mieszczącą się w budżecie i ograniczeniach baz."""
    cfg = SimulationConfig.load_default()
    catalog = cfg.load_base_catalog()
    provider = RandomBudgetAllocationProvider(catalog=catalog, config=cfg)

    for rep in range(30):
        rng = np.random.default_rng(100 + rep)
        bases = provider(rep, rng)
        assert len(bases) >= 1
        assert len(bases) <= cfg.staffing.max_active_bases
        assert sum(b.professionals for b in bases) == cfg.staffing.professionals
        assert sum(b.volunteers for b in bases) == cfg.staffing.volunteers
        assert sum(b.quads for b in bases) == cfg.staffing.quads
        assert cfg.validate_staffing_against_budget(bases) == []


def test_json_allocation_provider_supports_three_formats_and_validates_budget():
    """JsonAllocationProvider wczytuje płaski słownik, słownik z 'allocation' oraz listę baz i pilnuje budżetu."""
    cfg = SimulationConfig.load_default()
    catalog = cfg.load_base_catalog()

    flat_payload = {
        "Schronisko_Turbacz": {"professionals": 4, "volunteers": 0, "quads": 0},
        "Kowaniec_NowyTarg": {"professionals": 2, "volunteers": 6, "quads": 0},
    }
    wrapped_payload = {
        "metadata": {"optimizer": "simulated_annealing", "best_J": 52.1},
        "allocation": flat_payload,
    }
    list_payload = [
        {"base_id": "Schronisko_Turbacz", "professionals": 4, "volunteers": 0, "quads": 0},
        {"base_id": "Kowaniec_NowyTarg", "professionals": 2, "volunteers": 6, "quads": 0},
    ]
    over_budget_payload = {
        "Schronisko_Turbacz": {"professionals": 6, "volunteers": 0, "quads": 0},
        "Kowaniec_NowyTarg": {"professionals": 2, "volunteers": 2, "quads": 0},
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        for name, data in [
            ("flat.json", flat_payload),
            ("wrapped.json", wrapped_payload),
            ("list.json", list_payload),
        ]:
            p = tmp / name
            p.write_text(json.dumps(data), encoding="utf-8")
            provider = JsonAllocationProvider(p, catalog=catalog, config=cfg)
            bases = provider(0, np.random.default_rng(1))
            assert len(bases) == 2
            assert sum(b.professionals for b in bases) == 6
            assert sum(b.volunteers for b in bases) == 6

        bad_path = tmp / "over_budget.json"
        bad_path.write_text(json.dumps(over_budget_payload), encoding="utf-8")
        with pytest.raises(ValueError, match="narusza budżet"):
            JsonAllocationProvider(bad_path, catalog=catalog, config=cfg)


def test_custom_fitness_custom_metric_and_recompute_from_raw():
    """
    Weryfikuje abstrakcję:
    1. Podmianę funkcji celu J (custom fitness_fn + DefaultFitnessEvaluator z fixed_cost_weight).
    2. Dodanie własnej metryki do rejestru MetricSpec.
    3. Przeliczenie nowego wzoru J z zapisanych surowych replikacji bez ponownego uruchamiania SimPy.
    """
    cfg = SimulationConfig.load_default()
    catalog = cfg.load_base_catalog()
    sq_bases = cfg.build_status_quo_bases(catalog=catalog)

    custom_fitness = DefaultFitnessEvaluator(w_critical=2.0, fixed_cost_weight=0.5)
    custom_metrics = build_default_metrics(fitness_fn=custom_fitness) + [
        MetricSpec(
            key="resolved_ratio",
            label="Skuteczność obsługi",
            unit="%",
            extractor=lambda res, _c: 100.0 * res.resolved_count / max(res.total_incidents, 1),
            lower_is_better=False,
        )
    ]

    scenario = ExperimentScenario(
        scenario_id="custom_test",
        title="Test niestandardowej funkcji celu",
        variants=[
            ExperimentVariant(
                name="Status Quo",
                allocation_provider=StaticAllocationProvider(sq_bases),
                weather_profile="summer",
                patrol_profile="gopr_pairs",
            )
        ],
    )

    runner = MonteCarloRunner(config=cfg, fitness_fn=custom_fitness, metrics=custom_metrics)
    res = runner.run_scenario(scenario, replications=3, num_incidents=6, base_seed=42, peak_mean=25.0)

    var = res.get_variant("Status Quo")
    assert "resolved_ratio" in var.metrics
    assert var.metrics["resolved_ratio"].n == 3
    assert len(var.raw_replications) == 3

    # Przeliczenie alternatywnego J wyłącznie na podstawie surowych replikacji
    recomputed = recompute_fitness_from_raw(
        res,
        raw_fitness_fn=lambda row: row["mean_response_time"] + 3.0 * row["p95_critical_response_time"],
    )
    rec_var = recomputed.get_variant("Status Quo")
    expected_vals = [
        row["mean_response_time"] + 3.0 * row["p95_critical_response_time"]
        for row in var.raw_replications
    ]
    assert rec_var.metrics["fitness_J"].mean == pytest.approx(compute_metric_stats(expected_vals).mean)


def test_full_campaign_end_to_end_exports_json_csv_and_png():
    """
    Pełny przebieg 3 eksperymentów (bases + optimized JSON, bhp, weather) na lekkim grafie:
    - zapisuje summary.json, summary.csv i 3 wykresy PNG,
    - zachowuje fizyczny trend: zamieć zimowa ma dłuższy średni czas reakcji niż suche lato.
    """
    cfg = SimulationConfig.load_default()
    opt_payload = {
        "allocation": {
            "Schronisko_Turbacz": {"professionals": 4, "volunteers": 0, "quads": 0},
            "Stare_Wierchy": {"professionals": 1, "volunteers": 3, "quads": 0},
            "Kowaniec_NowyTarg": {"professionals": 1, "volunteers": 3, "quads": 0},
        }
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        opt_json = tmp / "optimized_bases.json"
        opt_json.write_text(json.dumps(opt_payload), encoding="utf-8")
        out_dir = tmp / "output"

        results = run_experiment_campaign(
            config=cfg,
            selected_experiments=("bases", "bhp", "weather", "quads"),
            replications=2,
            num_incidents=6,
            base_seed=42,
            use_light_graph=True,
            optimized_bases_path=opt_json,
            output_dir=out_dir,
            generate_plots=True,
            peak_mean=25.0,
        )

        assert len(results) == 4
        exp_bases, exp_bhp, exp_weather, exp_quads = results

        # Eksperyment 1 zawiera 3 warianty (Status Quo, Losowe, Zoptymalizowane), a Eksperyment 4 zawiera 4 warianty
        assert len(exp_bases.variants) == 3
        assert len(exp_bhp.variants) == 3
        assert len(exp_weather.variants) == 4
        assert len(exp_quads.variants) == 4

        # Fizyczna poprawność pogody
        summer_mean = exp_weather.get_variant("Lato (suche)").metrics["mean_response_time"].mean
        blizzard_mean = exp_weather.get_variant("Zima (zamieć)").metrics["mean_response_time"].mean
        assert blizzard_mean > summer_mean

        # Sprawdzenie wygenerowanych plików JSON, CSV i 4x PNG
        summary_json = out_dir / "summary.json"
        summary_csv = out_dir / "summary.csv"
        assert summary_json.exists() and summary_json.stat().st_size > 100
        assert summary_csv.exists() and summary_csv.stat().st_size > 100

        parsed_json = json.loads(summary_json.read_text(encoding="utf-8"))
        assert len(parsed_json["experiments"]) == 4

        with open(summary_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3 + 3 + 4 + 4  # łączna liczba wariantów we wszystkich 4 eksperymentach
        assert "search_found_rate_mean" in rows[0]
        assert "evacuated_count_mean" in rows[0]

        for png_name in (
            "exp1_bases_comparison.png",
            "exp2_patrol_policy_bhp.png",
            "exp3_weather_impact.png",
            "exp4_quads_park_and_hike.png",
        ):
            png_path = out_dir / png_name
            assert png_path.exists() and png_path.stat().st_size > 10_000
