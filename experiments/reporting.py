"""
Warstwa raportowania i wizualizacji dla kampanii eksperymentalnej Monte Carlo GOPR.

Zawiera:
- `ExperimentExporter`: zapis wyników (JSON z surowymi replikacjami, CSV pod Excel/LaTeX)
  oraz czytelne formatowanie tabel na konsolę.
- `ExperimentPlotter`: generowanie wykresów PNG (300 DPI, headless `matplotlib.use("Agg")`)
  z wąsami 95% przedziałów ufności (Student-t).
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.framework import ExperimentResult


PALETTE = (
    "#2B5C8F",  # granat GOPR
    "#D97724",  # pomarańczowy ratunkowy
    "#2E8B57",  # zieleń leśna (optymalizacja / lato)
    "#B8332A",  # czerwień alarmowa (zima / krytyczne)
    "#6A51A3",  # fiolet pomocniczy
    "#4B7F78",  # morski pomocniczy
)


class ExperimentExporter:
    """Eksport zagregowanych i surowych wyników eksperymentów do JSON, CSV oraz tekstu."""

    @staticmethod
    def save_json(
        results: Sequence[ExperimentResult],
        filepath: Union[str, Path],
        include_raw: bool = True,
    ) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "experiments": [res.to_dict(include_raw=include_raw) for res in results],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return path

    @staticmethod
    def save_csv(
        results: Sequence[ExperimentResult],
        filepath: Union[str, Path],
    ) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        metric_keys: List[str] = []
        seen = set()
        for res in results:
            for k in res.metric_specs.keys():
                if k not in seen:
                    metric_keys.append(k)
                    seen.add(k)

        fieldnames = ["scenario_id", "variant", "replications", "num_incidents"]
        for key in metric_keys:
            fieldnames.extend([f"{key}_mean", f"{key}_std", f"{key}_ci95"])

        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for res in results:
                for var in res.variants:
                    row: Dict[str, object] = {
                        "scenario_id": res.scenario_id,
                        "variant": var.variant_name,
                        "replications": res.replications,
                        "num_incidents": res.num_incidents,
                    }
                    for key in metric_keys:
                        m = var.metrics.get(key)
                        if m is not None:
                            row[f"{key}_mean"] = round(m.mean, 4)
                            row[f"{key}_std"] = round(m.std, 4)
                            row[f"{key}_ci95"] = round(m.ci95_half_width, 4)
                    writer.writerow(row)
        return path

    @staticmethod
    def format_console_table(result: ExperimentResult) -> str:
        lines: List[str] = []
        lines.append("=" * 96)
        lines.append(
            f"{result.title}  (N={result.replications} replikacji, "
            f"{result.num_incidents} wypadków/replikację, tryb={result.metadata.get('graph_mode', 'unknown')})"
        )
        lines.append("-" * 96)
        header = (
            f"{'Wariant':<30s} | {'Mean [min]':>15s} | {'P95 CRIT [min]':>15s} | "
            f"{'Unres [%]':>10s} | {'Fitness J':>16s}"
        )
        lines.append(header)
        lines.append("-" * 96)

        for var in result.variants:
            m_mean = var.metrics.get("mean_response_time")
            m_p95c = var.metrics.get("p95_critical_response_time")
            m_unres = var.metrics.get("unresolved_rate")
            m_j = var.metrics.get("fitness_J")

            s_mean = f"{m_mean.mean:6.2f} ± {m_mean.ci95_half_width:<5.2f}" if m_mean else "-"
            s_p95c = f"{m_p95c.mean:6.2f} ± {m_p95c.ci95_half_width:<5.2f}" if m_p95c else "-"
            s_unres = f"{m_unres.mean:6.2f}%" if m_unres else "-"
            s_j = f"{m_j.mean:7.2f} ± {m_j.ci95_half_width:<5.2f}" if m_j else "-"
            lines.append(
                f"{var.variant_name:<30s} | {s_mean:>15s} | {s_p95c:>15s} | {s_unres:>10s} | {s_j:>16s}"
            )
        lines.append("=" * 96)
        return "\n".join(lines)


class ExperimentPlotter:
    """Generator czytelnych wielopanelowych wykresów PNG (300 DPI) z 95% CI do raportu."""

    def __init__(self, dpi: int = 300, palette: Tuple[str, ...] = PALETTE):
        self.dpi = int(dpi)
        self.palette = palette

    def plot_experiment(
        self,
        result: ExperimentResult,
        output_path: Union[str, Path],
        metric_keys: Optional[Sequence[str]] = None,
    ) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        keys = [
            k for k in (metric_keys if metric_keys is not None else result.plot_metrics)
            if k in result.metric_specs
        ]
        if not keys:
            keys = list(result.metric_specs.keys())[:3]

        n_panels = len(keys)
        n_variants = len(result.variants)
        fig_width = max(5.2 * n_panels, 11.0)
        fig_height = 5.4

        fig, axes = plt.subplots(1, n_panels, figsize=(fig_width, fig_height), squeeze=False)
        axes_flat = axes[0]

        variant_names = [v.variant_name for v in result.variants]
        x = np.arange(n_variants)
        colors = [self.palette[i % len(self.palette)] for i in range(n_variants)]

        for ax, key in zip(axes_flat, keys):
            label, unit = result.metric_specs[key]
            means = [v.metrics[key].mean for v in result.variants]
            cis = [v.metrics[key].ci95_half_width for v in result.variants]

            bars = ax.bar(
                x,
                means,
                yerr=cis if result.replications >= 2 else None,
                capsize=5,
                color=colors,
                alpha=0.90,
                edgecolor="#222222",
                linewidth=0.8,
                error_kw={"ecolor": "#222222", "elinewidth": 1.2},
            )

            max_top = max((m + c for m, c in zip(means, cis)), default=1.0)
            y_top = max_top * 1.22 if max_top > 0 else 1.0
            ax.set_ylim(0.0, y_top)

            for bar, m_val, ci_val in zip(bars, means, cis):
                text_y = m_val + ci_val + (y_top * 0.025)
                annotation = f"{m_val:.1f}\n±{ci_val:.1f}" if result.replications >= 2 else f"{m_val:.1f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    text_y,
                    annotation,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1a1a1a",
                )

            ax.set_title(f"{label} [{unit}]", fontsize=11, fontweight="bold", pad=10)
            ax.set_xticks(x)
            ax.set_xticklabels(variant_names, rotation=15, ha="right", fontsize=9)
            ax.set_ylabel(f"{label} [{unit}]", fontsize=9.5)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        subtitle = (
            f"Monte Carlo (N={result.replications} replikacji CRN, {result.num_incidents} wypadków/replikację, "
            f"wąsy błędu = 95% CI)"
        )
        fig.suptitle(f"{result.title}\n{subtitle}", fontsize=12.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.90])
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_all(
        self,
        results: Sequence[ExperimentResult],
        output_dir: Union[str, Path],
    ) -> List[Path]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        generated: List[Path] = []
        for res in results:
            filename = res.plot_filename or f"{res.scenario_id}.png"
            generated.append(self.plot_experiment(res, out_dir / filename))
        return generated
