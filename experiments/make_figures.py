"""
make_figures.py

Generates the 2 publication-ready figures for the SOCTECSOL 2027 extended abstract:
  - figures/fig1_pareto_frontier.(pdf|png): Recall@10 vs CPU Latency & Avg Rescores
  - figures/fig2_crc_validation.(pdf|png): Conformal Risk Control validation
    (in-domain + cross-domain shift) and per-query adaptive depth M(q) histogram.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def load_results(datasets: List[str]) -> Dict[str, Dict]:
    out = {}
    for ds in datasets:
        p = RESULTS_DIR / f"{ds}_results.json"
        if p.exists():
            out[ds] = json.loads(p.read_text(encoding="utf-8"))
    return out


def plot_fig1_pareto(results: Dict[str, Dict]) -> None:
    ds_names = list(results.keys())
    n = len(ds_names)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4.0), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, ds in zip(axes, ds_names):
        res = results[ds]
        # Static curves
        s768 = res["static_sweep"]["BQ-768"]
        sfun256 = res["static_sweep"].get("MRL-Funnel-256-768", [])
        sfun128 = res["static_sweep"]["MRL-Funnel-128-768"]
        ax.plot(
            [p["M"] for p in s768],
            [p["recall_at_k"] for p in s768],
            "--o",
            color="#64748b",
            linewidth=1.5,
            markersize=4,
            label="Static BQ-768",
        )
        if sfun256:
            ax.plot(
                [p["M"] for p in sfun256],
                [p["recall_at_k"] for p in sfun256],
                "-s",
                color="#0284c7",
                linewidth=1.6,
                markersize=4,
                label="Static MRL Funnel (256→768)",
            )
        ax.plot(
            [p["M"] for p in sfun128],
            [p["recall_at_k"] for p in sfun128],
            ":v",
            color="#94a3b8",
            linewidth=1.4,
            markersize=4,
            label="Static MRL Funnel (128→768)",
        )

        # CRC adaptive operating points across alphas (plot unsaturated operating points)
        for m_name, marker, color, label in (
            ("BQ-Band-CRC-768", "D", "#dc2626", "BQ-Band-CRC (768-bit)"),
            ("MRL256-Funnel-Band-CRC", "^", "#16a34a", "MRL256-Funnel + Band-CRC"),
            ("MRL-Funnel-Band-CRC", "*", "#9333ea", "MRL128-Funnel + Band-CRC"),
        ):
            xs, ys = [], []
            for a_key in sorted(res["crc_100_splits"].keys()):
                st = res["crc_100_splits"][a_key].get(m_name)
                if st is None or st.get("saturated_frac", 0.0) > 0.5:
                    continue
                xs.append(st["mean_M"])
                ys.append(st["mean_recall"])
            if xs:
                ax.scatter(xs, ys, marker=marker, s=70, color=color, zorder=5, label=label)

        exact_ms = res["timings"]["exact_fp32"]["p50_ms"]
        ax.set_title(f"{ds.upper()} (N={res['n_docs']:,}, Q={res['n_queries']:,})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Average Float32 Rescored Candidates M(q)", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_ylim(0.75, 1.005)

    axes[0].set_ylabel("Recall@10 (vs. Exact Float32)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "fig1_pareto_frontier.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig1_pareto_frontier.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIGURES_DIR / 'fig1_pareto_frontier.png'}")


def plot_fig2_crc_validation(results: Dict[str, Dict], focus_ds: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Left panel: Empirical risk vs Target alpha across datasets
    alphas = [0.01, 0.02, 0.05, 0.10]
    ax1.plot([0, 0.12], [0, 0.12], "k--", linewidth=1.2, label="Guarantee boundary (risk = α)")

    colors = {"nfcorpus": "#0284c7", "scifact": "#dc2626", "arguana": "#16a34a", "fiqa": "#7c3aed"}
    for ds, res in results.items():
        ys, errs = [], []
        for a in alphas:
            st = res["crc_100_splits"][f"{a:.2f}"]["BQ-Band-CRC-768"]
            ys.append(st["mean_risk"])
            errs.append(1.96 * st["std_risk"])
        ax1.errorbar(
            alphas,
            ys,
            yerr=errs,
            marker="o",
            capsize=3,
            linewidth=1.6,
            color=colors.get(ds, "#334155"),
            label=f"{ds.upper()} (BQ-Band-CRC)",
        )

    shift_path = RESULTS_DIR / "cross_domain_shift.json"
    if shift_path.exists():
        shift = json.loads(shift_path.read_text(encoding="utf-8"))
        # Highlight hard domain shift (scifact -> nfcorpus) comparing Band-CRC vs Fixed-CRC
        hard_pair = "scifact_to_nfcorpus" if "scifact_to_nfcorpus" in shift else next(iter(shift.keys()), None)
        if hard_pair:
            sa = [0.02, 0.05, 0.10]
            sy_fix = [shift[hard_pair][f"{a:.2f}"]["CRC-Fixed-768"]["target_risk"] for a in sa]
            sy_band = [shift[hard_pair][f"{a:.2f}"]["MRL256-Funnel-Band-CRC"]["target_risk"] for a in sa]
            ax1.plot(sa, sy_fix, "x:", color="#f97316", markersize=7, linewidth=1.6, label=f"Shift Fixed-CRC ({hard_pair.replace('_to_', '→')})")
            ax1.plot(sa, sy_band, "^--", color="#9333ea", markersize=6, linewidth=1.6, label=f"Shift MRL256-Band ({hard_pair.replace('_to_', '→')})")

    ax1.set_title("Conformal Risk Control Validation (100 Splits)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Target Risk Budget α (Max Expected 1 − Recall@10)", fontsize=9)
    ax1.set_ylabel("Empirical Test Risk (1 − Recall@10)", fontsize=9)
    ax1.set_xlim(0.0, 0.115)
    ax1.set_ylim(0.0, 0.14)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=7.8, loc="upper left")

    # Right panel: Adaptive per-query rescore depth distribution at alpha=0.05
    res_focus = results[focus_ds]
    snap = res_focus.get("sample_depths_alpha_0.05", {})
    if snap:
        d_band = np.array(snap.get("BQ-Band-CRC-768", snap.get("MRL256-Funnel-Band-CRC", [])))
        d_fix = np.array(snap.get("CRC-Fixed-768", []))
        if d_band.size > 0:
            ax2.hist(d_band, bins=25, color="#0284c7", alpha=0.72, edgecolor="white", label="BQ-Band-CRC M(q)")
            ax2.axvline(float(d_band.mean()), color="#0369a1", linestyle="-", linewidth=2.0, label=f"Adaptive mean ({d_band.mean():.1f})")
        if d_fix.size > 0:
            ax2.axvline(float(d_fix.mean()), color="#dc2626", linestyle="--", linewidth=2.0, label=f"CRC-Fixed-768 ({d_fix.mean():.0f})")

    ax2.set_title(f"Per-Query Adaptive Rescore Depth M(q) — {focus_ds.upper()} (α = 0.05)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Float32 Rescored Candidates M(q)", fontsize=9)
    ax2.set_ylabel("Number of Test Queries", fontsize=9)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "fig2_crc_validation.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig2_crc_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIGURES_DIR / 'fig2_crc_validation.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SOCTECSOL 2027 publication figures.")
    parser.add_argument("--datasets", nargs="+", default=["nfcorpus", "scifact", "fiqa"])
    parser.add_argument("--focus", default="fiqa")
    args = parser.parse_args()

    results = load_results(args.datasets)
    if not results:
        raise SystemExit("No benchmark JSON results found in results/. Run experiments/run_benchmark.py first.")

    focus = args.focus if args.focus in results else next(iter(results.keys()))
    plot_fig1_pareto(results)
    plot_fig2_crc_validation(results, focus_ds=focus)


if __name__ == "__main__":
    main()
