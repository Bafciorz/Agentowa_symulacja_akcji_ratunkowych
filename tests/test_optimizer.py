"""
Testy jednostkowe i integracyjne modułu optymalizacji baz GOPR (`src/optimization/`):
- walidacja konfiguracji `SAConfig`, harmonogram chłodzenia geometrycznego i klucze kanoniczne,
- niezmienniki budżetu i więzów terenowych dla generatora losowego oraz 4 operatorów sąsiedztwa
  (zarówno w wariancie pieszym, jak i z quadami ATV),
- memoizacja `O(1)` w `AllocationObjectiveEvaluator`, wstrzykiwanie własnej funkcji celu `J`
  oraz automatyczny dobór profilu `gopr_standard_quads` dla budżetu z quadami,
- monotoniczność rekordu `best_J`, determinizm ziaren i powrót ze stagnacji w `SimulatedAnnealingOptimizer`,
- pełny potok CLI (`run_optimization_cli`) generujący JSON/CSV/PNG i integracja z `experiments/`.
"""

import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from experiments.framework import DefaultFitnessEvaluator, JsonAllocationProvider
from experiments.run_experiments import run_experiment_campaign
from src.core import SimulationConfig
from src.optimization import (
    AllocationObjectiveEvaluator,
    FeasibleNeighborhoodExplorer,
    SAConfig,
    SimulatedAnnealingOptimizer,
    apply_budget_overrides,
    canonical_allocation_key,
    normalize_allocation_dict,
    resolve_optimizer_routing,
)
from src.optimization.cli import run_optimization_cli


# ==============================================================================
# 1. MODELE I KONFIGURACJA (models.py)
# ==============================================================================

def test_sa_config_validation_and_cooling_schedule():
    """Weryfikuje walidację hiperparametrów SAConfig, chłodzenie geometryczne i klucz kanoniczny."""
    with pytest.raises(ValueError, match="iterations"):
        SAConfig(iterations=0)

    with pytest.raises(ValueError, match="final_temp"):
        SAConfig(initial_temp=5.0, final_temp=10.0)

    with pytest.raises(ValueError, match="Temperatury"):
        SAConfig(initial_temp=0.0, final_temp=0.0)

    with pytest.raises(ValueError, match="start_mode"):
        SAConfig(start_mode="nieznany_tryb")

    with pytest.raises(ValueError, match="Wagi operatorów"):
        SAConfig(
            weight_transfer=0.0,
            weight_swap_roles=0.0,
            weight_relocate_base=0.0,
            weight_split_merge=0.0,
        )

    sa = SAConfig(iterations=50, initial_temp=20.0, final_temp=0.5)
    temps = [sa.temperature_at(k) for k in range(51)]
    assert temps[0] == pytest.approx(20.0)
    assert temps[-1] == pytest.approx(0.5)
    for t_prev, t_next in zip(temps[:-1], temps[1:]):
        assert t_next < t_prev

    # Klucz kanoniczny ignoruje kolejność baz oraz wpisy z zerową obsadą
    alloc_a = {
        "Kowaniec_NowyTarg": {"professionals": 2, "volunteers": 4, "quads": 0},
        "Schronisko_Turbacz": {"professionals": 4, "volunteers": 0, "quads": 0},
        "CSR_Rabka": {"professionals": 0, "volunteers": 0, "quads": 0},
    }
    alloc_b = {
        "Schronisko_Turbacz": {"professionals": 4, "volunteers": 0, "quads": 0},
        "Kowaniec_NowyTarg": {"professionals": 2, "volunteers": 4, "quads": 0},
    }
    assert canonical_allocation_key(alloc_a) == canonical_allocation_key(alloc_b)
    assert "CSR_Rabka" not in normalize_allocation_dict(alloc_a)


# ==============================================================================
# 2. PRZESTRZEŃ DOPUSZCZALNA I 4 OPERATORY SĄSIEDZTWA (neighborhood.py)
# ==============================================================================

def test_random_allocation_and_all_operators_preserve_budget_and_base_constraints():
    """
    Przez 300 kolejnych kroków (dla budżetu pieszego oraz quadowego) sprawdza:
    - zachowanie dokładnej sumy zawodowców, ochotników i quadów,
    - poszanowanie allow_volunteers, allow_quads, max_staff, max_quads oraz max_active_bases,
    - brak quadów w pustych bazach bez ratowników,
    - aktywację wszystkich 4 operatorów sąsiedztwa.
    """
    base_cfg = SimulationConfig.load_default()
    catalog = base_cfg.load_base_catalog()
    base_meta = {b.base_id: b for b in catalog.all_candidates()}

    for quad_budget in (0, 2):
        cfg = apply_budget_overrides(base_cfg, quads=quad_budget)
        explorer = FeasibleNeighborhoodExplorer(catalog=catalog, config=cfg, min_active_bases=2)
        rng = np.random.default_rng(2026 + quad_budget)

        current = explorer.random_feasible_allocation(rng)
        assert explorer.validate_allocation_dict(current) == []

        operator_counts: dict[str, int] = {}
        for _ in range(300):
            prev_key = canonical_allocation_key(current)
            neighbor, op_name = explorer.propose_neighbor(current, rng)
            new_key = canonical_allocation_key(neighbor)

            assert new_key != prev_key
            assert explorer.validate_allocation_dict(neighbor) == []
            operator_counts[op_name] = operator_counts.get(op_name, 0) + 1

            assert 2 <= len(neighbor) <= cfg.staffing.max_active_bases
            assert sum(s["professionals"] for s in neighbor.values()) == cfg.staffing.professionals
            assert sum(s["volunteers"] for s in neighbor.values()) == cfg.staffing.volunteers
            assert sum(s["quads"] for s in neighbor.values()) == quad_budget

            for bid, spec in neighbor.items():
                meta = base_meta[bid]
                staff_cnt = spec["professionals"] + spec["volunteers"]
                assert staff_cnt >= 1  # brak pustych garaży z samymi quadami
                assert staff_cnt <= meta.max_staff
                assert spec["quads"] <= meta.max_quads
                if not meta.allow_volunteers:
                    assert spec["volunteers"] == 0
                if not meta.allow_quads:
                    assert spec["quads"] == 0

            bases = catalog.build_configuration(neighbor, max_active_bases=cfg.staffing.max_active_bases)
            assert cfg.validate_staffing_against_budget(bases) == []
            current = neighbor

        expected_ops = {
            "transfer_resource",
            "swap_staff_roles",
            "relocate_base",
            "split_or_merge_base",
        }
        assert expected_ops.issubset(set(operator_counts.keys()))


def test_validate_allocation_dict_detects_constraint_violations():
    """Weryfikuje odrzucanie błędnych konfiguracji: nadmiar budżetu, ochotnik na szczycie i sam quad bez ludzi."""
    base_cfg = SimulationConfig.load_default()
    cfg = apply_budget_overrides(base_cfg, quads=1)
    catalog = cfg.load_base_catalog()
    explorer = FeasibleNeighborhoodExplorer(catalog=catalog, config=cfg, min_active_bases=2)

    # 1. Ochotnik na wysokogórskiej stacji Schronisko_Turbacz (allow_volunteers=False)
    bad_volunteer_on_peak = {
        "Schronisko_Turbacz": {"professionals": 2, "volunteers": 2, "quads": 1},
        "Kowaniec_NowyTarg": {"professionals": 4, "volunteers": 4, "quads": 0},
    }
    assert explorer.validate_allocation_dict(bad_volunteer_on_peak) != []

    # 2. Quad pozostawiony w bazie z 0 ratowników
    orphan_quad = {
        "Schronisko_Turbacz": {"professionals": 4, "volunteers": 0, "quads": 0},
        "Kowaniec_NowyTarg": {"professionals": 2, "volunteers": 6, "quads": 0},
        "CSR_Rabka": {"professionals": 0, "volunteers": 0, "quads": 1},
    }
    violations_orphan = explorer.validate_allocation_dict(orphan_quad)
    assert any("bez obsady ludzkiej" in msg for msg in violations_orphan)

    # 3. Niepełne lub nadmierne wykorzystanie budżetu kadrowego
    wrong_budget = {
        "Schronisko_Turbacz": {"professionals": 5, "volunteers": 0, "quads": 1},
        "Kowaniec_NowyTarg": {"professionals": 2, "volunteers": 6, "quads": 0},
    }
    violations_budget = explorer.validate_allocation_dict(wrong_budget)
    assert any("budżet zawodowców" in msg for msg in violations_budget)


# ==============================================================================
# 3. EWALUATOR CRN, MEMOIZACJA I DOBÓR PROFILU QUADÓW (evaluator.py)
# ==============================================================================

def test_objective_evaluator_caching_custom_fitness_and_quad_profile_switch():
    """
    Sprawdza:
    - memoizację O(1) odwiedzonych układów bez ponownego uruchamiania SimPy,
    - wstrzykiwanie niestandardowej funkcji celu J,
    - automatyczne przełączenie na `gopr_standard_quads` przy budżecie z quadami (> 0).
    """
    cfg = SimulationConfig.load_default()
    catalog = cfg.load_base_catalog()
    routing, _ = resolve_optimizer_routing(cfg, catalog, use_light_graph=True)

    custom_fitness = DefaultFitnessEvaluator(w_critical=2.0, fixed_cost_weight=0.5)
    evaluator = AllocationObjectiveEvaluator(
        config=cfg,
        catalog=catalog,
        routing_service=routing,
        train_replications=2,
        num_incidents=6,
        train_base_seed=500,
        fitness_fn=custom_fitness,
        peak_mean_min=25.0,
    )
    assert evaluator.patrol_profile == "gopr_standard"

    sq_bases = cfg.build_status_quo_bases(catalog=catalog)
    m1 = evaluator.evaluate(sq_bases)
    assert m1.from_cache is False
    assert evaluator.unique_evaluations == 1
    assert evaluator.total_simulations_run == 2
    assert evaluator.cache_hits == 0

    # Ponowna ewaluacja tej samej konfiguracji przekazanej jako słownik -> 100% trafienie w cache
    sq_dict = normalize_allocation_dict(sq_bases)
    m2 = evaluator.evaluate(sq_dict)
    assert m2.from_cache is True
    assert m2.mean_J == pytest.approx(m1.mean_J)
    assert evaluator.unique_evaluations == 1
    assert evaluator.total_simulations_run == 2
    assert evaluator.cache_hits == 1

    # Dla budżetu z quadami (> 0) i braku jawnego patrol_profile -> automatycznie wybiera gopr_standard_quads
    cfg_quads = apply_budget_overrides(cfg, quads=2)
    eval_quads = AllocationObjectiveEvaluator(
        config=cfg_quads,
        catalog=catalog,
        routing_service=routing,
        train_replications=1,
        num_incidents=4,
    )
    assert eval_quads.patrol_profile == "gopr_standard_quads"


# ==============================================================================
# 4. PĘTLA SYMULOWANEGO WYŻARZANIA (base_optimizer.py)
# ==============================================================================

def test_simulated_annealing_monotonic_best_and_deterministic_seed():
    """
    Sprawdza:
    - nierosnący przebieg `best_J` w kolejnych iteracjach oraz wycenę `status_quo_J`,
    - 100% powtarzalność deterministyczną dla identycznych ziaren losowości.
    """
    cfg = SimulationConfig.load_default()
    sa_cfg = SAConfig(
        iterations=10,
        train_replications=2,
        num_incidents=8,
        train_base_seed=700,
        optimizer_seed=1234,
        initial_random_candidates=2,
        peak_mean_min=25.0,
    )

    opt_1 = SimulatedAnnealingOptimizer(config=cfg, sa_config=sa_cfg, use_light_graph=True)
    res_1 = opt_1.optimize()

    assert len(res_1.history) == 10
    assert res_1.status_quo_J is not None
    assert res_1.best_J <= res_1.initial_metrics.mean_J + 1e-9

    prev_best = res_1.initial_metrics.mean_J
    for step in res_1.history:
        assert step.best_J <= prev_best + 1e-9
        prev_best = step.best_J

    # Drugie niezależne uruchomienie z tym samym seedem musi dać identyczny wynik
    opt_2 = SimulatedAnnealingOptimizer(config=cfg, sa_config=sa_cfg, use_light_graph=True)
    res_2 = opt_2.optimize()

    assert res_2.best_allocation == res_1.best_allocation
    assert res_2.best_J == pytest.approx(res_1.best_J)


def test_stagnation_limit_recenters_to_best_solution():
    """Gdy przez `stagnation_limit` kroków brak nowego rekordu, kursor wraca do najlepszego znanego układu."""
    cfg = SimulationConfig.load_default()
    sa_cfg = SAConfig(
        iterations=8,
        initial_temp=500.0,  # wysoka temperatura chętnie akceptuje gorsze stany
        final_temp=100.0,
        stagnation_limit=2,
        train_replications=1,
        num_incidents=6,
        optimizer_seed=99,
        initial_random_candidates=2,
        peak_mean_min=25.0,
    )
    # Sztuczna funkcja celu z unikalnym minimum na układzie startowym Status Quo -> wymusza stagnację
    sq_key = canonical_allocation_key(cfg.staffing.status_quo_allocation)

    def synthetic_fitness(sim_res, _cfg):
        key = canonical_allocation_key(
            {
                bid: {
                    "professionals": st.professionals,
                    "volunteers": st.volunteers,
                    "quads": st.quads,
                }
                for bid, st in sim_res.allocation.items()
            }
        )
        return 10.0 if key == sq_key else 100.0 + float(sim_res.mean_response_time)

    opt = SimulatedAnnealingOptimizer(
        config=cfg,
        sa_config=sa_cfg,
        use_light_graph=True,
        fitness_fn=synthetic_fitness,
    )
    res = opt.optimize(initial_allocation=cfg.staffing.status_quo_allocation)

    recentered_steps = [s for s in res.history if s.recentered_to_best]
    assert len(recentered_steps) >= 2
    for s in recentered_steps:
        assert s.current_J == pytest.approx(s.best_J)


# ==============================================================================
# 5. EKSPORT ARTEFAKTÓW, CLI I INTEGRACJA Z EXPERIMENTS (reporting.py + cli.py)
# ==============================================================================

def test_cli_end_to_end_exports_artifacts_and_integrates_with_experiments():
    """
    Test end-to-end:
    1. Uruchamia `run_optimization_cli` na lekkim grafie w katalogu tymczasowym.
    2. Weryfikuje zapisane pliki `optimized_bases.json`, `convergence_history.csv` i `convergence.png`.
    3. Przekazuje zapisany JSON bezpośrednio do `JsonAllocationProvider` oraz `run_experiment_campaign`
       i sprawdza, że Eksperyment 1 porównuje 3 warianty (Status Quo, Losowe, Zoptymalizowane).
    """
    cfg = SimulationConfig.load_default()
    catalog = cfg.load_base_catalog()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        opt_out_dir = tmp / "opt_artifacts"
        custom_json_path = tmp / "results" / "optimized_bases.json"
        exp_out_dir = tmp / "exp_artifacts"

        opt_res = run_optimization_cli(
            [
                "--light-graph",
                "--iterations",
                "6",
                "--train-replications",
                "2",
                "--incidents",
                "6",
                "--peak-mean",
                "25.0",
                "--initial-candidates",
                "2",
                "--output-dir",
                str(opt_out_dir),
                "--output-json",
                str(custom_json_path),
                "--quiet",
            ]
        )

        assert custom_json_path.is_file()
        csv_path = opt_out_dir / "convergence_history.csv"
        png_path = opt_out_dir / "convergence.png"
        assert csv_path.is_file()
        assert png_path.is_file()

        # Weryfikacja sygnatury binarnej pliku PNG (\x89PNG\r\n\x1a\n)
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # Weryfikacja CSV (wiersz początkowy iteration=0 + 6 iteracji = 7 wierszy danych)
        with open(csv_path, "r", encoding="utf-8") as f:
            csv_rows = list(csv.DictReader(f))
        assert len(csv_rows) == 7
        assert int(csv_rows[0]["iteration"]) == 0
        assert int(csv_rows[-1]["iteration"]) == 6

        # Weryfikacja struktury JSON i bezbłędnego wczytania przez JsonAllocationProvider
        payload = json.loads(custom_json_path.read_text(encoding="utf-8"))
        assert "metadata" in payload and "allocation" in payload and "history" in payload
        assert payload["allocation"] == opt_res.best_allocation

        provider = JsonAllocationProvider(custom_json_path, catalog=catalog, config=cfg)
        loaded_bases = provider(0, np.random.default_rng(1))
        assert cfg.validate_staffing_against_budget(loaded_bases) == []

        # Pełna integracja z kampanią eksperymentalną (Eksperyment 1: 3 słupki)
        exp_results = run_experiment_campaign(
            config=cfg,
            selected_experiments=("bases",),
            replications=2,
            num_incidents=6,
            use_light_graph=True,
            optimized_bases_path=custom_json_path,
            output_dir=exp_out_dir,
            generate_plots=False,
            peak_mean=25.0,
            show_progress=False,
        )
        assert len(exp_results) == 1
        variant_names = [v.variant_name for v in exp_results[0].variants]
        assert variant_names == [
            "Status Quo GOPR",
            "Losowe bazy (budżet)",
            "Bazy zoptymalizowane",
        ]
