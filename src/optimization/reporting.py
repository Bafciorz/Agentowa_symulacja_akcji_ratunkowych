"""
Warstwa raportowania, eksportu wyników oraz wizualizacji zbieżności dla optymalizatora baz GOPR.

Zawiera:
- `OptimizationExporter`: zapis najlepszej alokacji do JSON, historii iteracji do CSV
  oraz formatowanie tabel podsumowujących przebieg i obsadę stacji na konsolę.
- `OptimizationPlotter`: bezokienkowy generator wykresu zbieżności `convergence.png` (300 DPI,
  backend `Agg`) z przebiegiem `candidate_J`, `current_J`, `best_J`, linią odniesienia
  `Status Quo GOPR` oraz dolnym panelem harmonogramu temperatury T_k.
"""

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.base import RescueBase, RescueBaseCatalog
from src.optimization.models import EvaluationMetrics, OptimizationResult


COLOR_NAVY = "#2B5C8F"       # temperatura / punkty kandydatów
COLOR_ORANGE = "#D97724"     # current_J
COLOR_GREEN = "#2E8B57"      # best_J / rekordy
COLOR_RED = "#B8332A"        # linia odniesienia Status Quo


class OptimizationExporter:
    """Eksport artefaktów optymalizacji (JSON, CSV) oraz podsumowań tekstowych."""

    @staticmethod
    def save_history_csv(
        result: OptimizationResult,
        filepath: Union[str, Path],
    ) -> Path:
        """
        Zapisuje pełną historię iteracji (wraz ze stanem początkowym iteration=0)
        do pliku CSV pod analizę w Excelu lub wykresy pgfplots w LaTeX.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "iteration",
            "operator",
            "temperature",
            "candidate_J",
            "current_J",
            "best_J",
            "accepted",
            "is_new_best",
            "from_cache",
            "recentered_to_best",
        ]

        init_j = round(result.initial_metrics.mean_J, 4)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(
                {
                    "iteration": 0,
                    "operator": "initial",
                    "temperature": round(result.sa_config.initial_temp, 4),
                    "candidate_J": init_j,
                    "current_J": init_j,
                    "best_J": init_j,
                    "accepted": True,
                    "is_new_best": True,
                    "from_cache": False,
                    "recentered_to_best": False,
                }
            )
            for step in result.history:
                writer.writerow(step.to_dict())

        return path

    @classmethod
    def save_artifacts(
        cls,
        result: OptimizationResult,
        output_dir: Union[str, Path],
        output_json: Optional[Union[str, Path]] = None,
        json_filename: str = "optimized_bases.json",
        csv_filename: str = "convergence_history.csv",
        plot_filename: str = "convergence.png",
        generate_plot: bool = True,
        dpi: int = 300,
    ) -> Dict[str, Path]:
        """Zapisuje komplet plików wyjściowych optymalizacji i zwraca słownik ich ścieżek."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        json_target = Path(output_json) if output_json is not None else (out_dir / json_filename)
        saved_json = result.save_json(json_target, include_history=True)
        saved_csv = cls.save_history_csv(result, out_dir / csv_filename)

        saved: Dict[str, Path] = {
            "json": saved_json,
            "csv": saved_csv,
        }
        if generate_plot:
            plotter = OptimizationPlotter(dpi=dpi)
            saved["png"] = plotter.plot_convergence(result, out_dir / plot_filename)

        return saved

    @staticmethod
    def format_console_summary(
        result: OptimizationResult,
        catalog: Optional[RescueBaseCatalog] = None,
    ) -> str:
        """Formatuje czytelne zestawienie wyników optymalizacji i obsady baz na terminal."""
        lines: List[str] = []
        meta = result.metadata
        budget = meta.get("budget", {})

        lines.append("=" * 98)
        lines.append(
            "WYNIK OPTYMALIZACJI LOKALIZACJI I OBSADY BAZ GOPR (Symulowane Wyżarzanie)"
        )
        lines.append(
            f"Tryb grafu: {meta.get('graph_mode', 'unknown')} | "
            f"Pogoda: {meta.get('weather_profile', '-')} | "
            f"Patrole: {meta.get('patrol_profile', '-')} | "
            f"Iteracje: {result.sa_config.iterations} (M={result.sa_config.train_replications} CRN)"
        )
        lines.append(
            f"Budżet: max_bases={budget.get('max_active_bases', '-')}, "
            f"zawodowi={budget.get('professionals', '-')}, "
            f"ochotnicy={budget.get('volunteers', '-')}, "
            f"quady={budget.get('quads', '-')} | "
            f"Symulacje SimPy: {result.total_simulations_run} "
            f"(unikalne układy: {result.unique_evaluations}, trafienia cache: {result.cache_hits}, "
            f"czas: {result.elapsed_seconds:.2f} s)"
        )
        lines.append("-" * 98)

        # Tabela 1: Porównanie wskaźników J
        lines.append(
            f"{'Układ porównawczy':<28s} | {'Mean [min]':>12s} | {'P95 CRIT [min]':>14s} | "
            f"{'Unres [%]':>10s} | {'Koszt baz':>10s} | {'Funkcja celu J':>14s}"
        )
        lines.append("-" * 98)

        def _fmt_metrics_row(label: str, m: EvaluationMetrics) -> str:
            return (
                f"{label:<28s} | {m.mean_response_time:12.2f} | {m.p95_critical_response_time:14.2f} | "
                f"{m.unresolved_rate:9.2f}% | {m.total_fixed_cost:10.1f} | {m.mean_J:14.2f}"
            )

        if result.status_quo_metrics is not None:
            lines.append(_fmt_metrics_row("Status Quo GOPR (referencja)", result.status_quo_metrics))
        lines.append(_fmt_metrics_row("Punkt początkowy SA (k=0)", result.initial_metrics))
        lines.append(_fmt_metrics_row("Najlepsza znaleziona alokacja", result.best_metrics))

        imp = result.improvement_vs_status_quo_pct
        if imp is not None:
            direction = "poprawa" if imp >= 0.0 else "zmiana"
            lines.append(
                f"--> Względem Status Quo GOPR: {direction} o {imp:+.2f}% "
                f"(J: {result.status_quo_J:.2f} -> {result.best_J:.2f})"
            )

        # Tabela 2: Szczegóły wybranej dyslokacji baz
        lines.append("-" * 98)
        lines.append(
            f"{'ID Bazy':<22s} | {'Nazwa stacji':<30s} | {'Wys. [m]':>8s} | "
            f"{'Zaw.':>5s} | {'Och.':>5s} | {'Quad':>5s} | {'PRM':>5s}"
        )
        lines.append("-" * 98)

        base_lookup: Dict[str, RescueBase] = {b.base_id: b for b in result.best_bases}
        if catalog is not None:
            for b in catalog.all_candidates():
                base_lookup.setdefault(b.base_id, b)

        tot_pro = 0
        tot_vol = 0
        tot_quad = 0
        for bid, spec in sorted(result.best_allocation.items(), key=lambda kv: kv[0]):
            b_obj = base_lookup.get(bid)
            name = (b_obj.name if b_obj is not None else bid)[:30]
            elev = f"{b_obj.elevation_m:8.0f}" if b_obj is not None else f"{'-':>8s}"
            prm = ("TAK" if b_obj.has_ambulance_access else "NIE") if b_obj is not None else "-"
            pro = int(spec.get("professionals", 0))
            vol = int(spec.get("volunteers", 0))
            quad = int(spec.get("quads", 0))
            tot_pro += pro
            tot_vol += vol
            tot_quad += quad
            lines.append(
                f"{bid:<22s} | {name:<30s} | {elev:>8s} | "
                f"{pro:5d} | {vol:5d} | {quad:5d} | {prm:>5s}"
            )

        lines.append("-" * 98)
        lines.append(
            f"{'SUMA ZASOBÓW':<22s} | {f'Aktywne bazy: {len(result.best_allocation)}':<30s} | {'':>8s} | "
            f"{tot_pro:5d} | {tot_vol:5d} | {tot_quad:5d} | {'':>5s}"
        )
        lines.append("=" * 98)
        return "\n".join(lines)


class OptimizationPlotter:
    """Generator dwupanelowego wykresu zbieżności Symulowanego Wyżarzania (PNG, 300 DPI)."""

    def __init__(self, dpi: int = 300):
        self.dpi = int(dpi)

    def plot_convergence(
        self,
        result: OptimizationResult,
        output_path: Union[str, Path],
    ) -> Path:
        """
        Rysuje i zapisuje wykres zbieżności funkcji celu J oraz harmonogramu chłodzenia T_k.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        init_j = float(result.initial_metrics.mean_J)
        steps_x = [0] + [s.iteration for s in result.history]
        curr_y = [init_j] + [float(s.current_J) for s in result.history]
        best_y = [init_j] + [float(s.best_J) for s in result.history]
        temps_y = [float(result.sa_config.initial_temp)] + [
            float(result.sa_config.temperature_at(s.iteration)) for s in result.history
        ]

        cand_x = [s.iteration for s in result.history]
        cand_y = [float(s.candidate_J) for s in result.history]

        new_best_x = [0] + [s.iteration for s in result.history if s.is_new_best]
        new_best_y = [init_j] + [float(s.best_J) for s in result.history if s.is_new_best]

        fig, (ax_j, ax_t) = plt.subplots(
            2,
            1,
            figsize=(10.5, 6.6),
            sharex=True,
            gridspec_kw={"height_ratios": [3.3, 1.0], "hspace": 0.12},
        )

        # 1. Panel górny: przebieg funkcji celu J
        if cand_x:
            ax_j.scatter(
                cand_x,
                cand_y,
                s=18,
                color=COLOR_NAVY,
                alpha=0.28,
                edgecolors="none",
                label="Kandydat sąsiedztwa $J(x')$",
                zorder=2,
            )

        ax_j.step(
            steps_x,
            curr_y,
            where="post",
            color=COLOR_ORANGE,
            linewidth=1.4,
            alpha=0.88,
            label="Aktualny stan $J(x_{\\mathrm{curr}})$",
            zorder=3,
        )

        ax_j.step(
            steps_x,
            best_y,
            where="post",
            color=COLOR_GREEN,
            linewidth=2.4,
            label=f"Najlepsze znalezione $J(x_{{\\mathrm{{best}}}}) = {result.best_J:.2f}$",
            zorder=4,
        )

        ax_j.scatter(
            new_best_x,
            new_best_y,
            s=46,
            color=COLOR_GREEN,
            edgecolors="#163e27",
            linewidths=0.9,
            zorder=5,
        )

        if result.status_quo_J is not None:
            sq_val = float(result.status_quo_J)
            imp = result.improvement_vs_status_quo_pct
            sq_label = f"Status Quo GOPR ($J_{{\\mathrm{{SQ}}}} = {sq_val:.2f}$"
            if imp is not None:
                sq_label += f", $\\Delta = {-imp:+.1f}\\%$" if imp != 0 else ", $\\Delta = 0.0\\%$"
            sq_label += ")"
            ax_j.axhline(
                sq_val,
                color=COLOR_RED,
                linestyle="--",
                linewidth=1.6,
                alpha=0.9,
                label=sq_label,
                zorder=3,
            )

        # Inteligentne skalowanie osi Y (odporność na pojedyncze odrzucone piki kar w candidate_J)
        y_low, y_high = self._compute_smart_ylim(curr_y, best_y, cand_y, result.status_quo_J)
        ax_j.set_ylim(y_low, y_high)

        ax_j.set_ylabel("Funkcja celu $J$ [pkt]", fontsize=10.5, fontweight="bold")
        ax_j.grid(True, linestyle="--", alpha=0.38)
        ax_j.set_axisbelow(True)
        ax_j.spines["top"].set_visible(False)
        ax_j.spines["right"].set_visible(False)
        ax_j.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9)

        # 2. Panel dolny: harmonogram temperatury T_k
        ax_t.plot(
            steps_x,
            temps_y,
            color=COLOR_NAVY,
            linewidth=1.8,
            label="Temperatura $T_k$",
        )
        ax_t.fill_between(steps_x, 0.0, temps_y, color=COLOR_NAVY, alpha=0.12)
        ax_t.set_ylim(0.0, max(temps_y, default=1.0) * 1.12)
        ax_t.set_xlabel("Iteracja Symulowanego Wyżarzania $k$", fontsize=10.5, fontweight="bold")
        ax_t.set_ylabel("Temp. $T_k$", fontsize=9.5, fontweight="bold")
        ax_t.grid(True, linestyle="--", alpha=0.38)
        ax_t.set_axisbelow(True)
        ax_t.spines["top"].set_visible(False)
        ax_t.spines["right"].set_visible(False)

        max_x = max(steps_x) if len(steps_x) > 1 else 1
        ax_t.set_xlim(0, max_x)

        budget = result.metadata.get("budget", {})
        subtitle = (
            f"CRN: M={result.sa_config.train_replications} replikacji | "
            f"Budżet: max {budget.get('max_active_bases', '-')} baz "
            f"({budget.get('professionals', '-')} zaw., {budget.get('volunteers', '-')} och., "
            f"{budget.get('quads', '-')} quad) | "
            f"Tryb: {result.metadata.get('graph_mode', 'unknown')}"
        )
        fig.suptitle(
            f"Zbieżność optymalizacji lokalizacji i obsady baz GOPR (Symulowane Wyżarzanie)\n{subtitle}",
            fontsize=11.5,
            fontweight="bold",
            y=0.98,
        )

        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return path

    @staticmethod
    def _compute_smart_ylim(
        curr_y: List[float],
        best_y: List[float],
        cand_y: List[float],
        sq_j: Optional[float],
    ) -> Tuple[float, float]:
        core = list(curr_y) + list(best_y)
        if sq_j is not None:
            core.append(float(sq_j))

        core_min = min(core) if core else 0.0
        core_max = max(core) if core else 1.0

        if cand_y:
            cand_min = min(cand_y)
            cand_p90 = float(np.percentile(cand_y, 90))
            eff_min = min(core_min, cand_min)
            eff_max = max(core_max, min(max(cand_y), max(core_max * 1.28, cand_p90 * 1.06)))
        else:
            eff_min = core_min
            eff_max = core_max

        span = max(eff_max - eff_min, max(abs(core_max) * 0.08, 1.0))
        y_low = max(0.0, eff_min - 0.12 * span)
        y_high = eff_max + 0.16 * span
        return y_low, y_high
