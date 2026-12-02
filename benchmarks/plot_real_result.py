import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "results" / "real_experiment.json"
FIGURE_PATH = ROOT / "results" / "real_experiment_analysis.png"


def main() -> None:
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    weights = np.asarray(result["weights"], dtype=float)
    if not np.isfinite(weights).all() or len(weights) == 0:
        raise ValueError("experiment weights must be a non-empty finite vector")

    gower = result["all_feature_gower_distortion"]
    fidelity = result["kernelshap_fidelity"]["results"]
    names = list(gower)
    if set(names) != set(fidelity):
        raise ValueError("Gower and KernelSHAP results must cover the same baselines")
    uniform_weight = 1.0 / len(weights)
    effective_clusters = 1.0 / float(np.sum(weights**2))

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9.5),
        gridspec_kw={"height_ratios": [1.0, 0.9]},
    )
    fig.suptitle(
        "DP-CLARA: Adult Census experiment",
        fontsize=17,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.93,
        f'{result["rows"]:,} rows  |  k={result["k"]}  |  '
        f'R={result["r"]}  |  q={result["q"]}  |  '
        f'{len(result["features"])} configured features',
        ha="center",
        color="#52606d",
    )

    colors = ["#64748b", "#2f855a", "#2878b5"]
    ax = axes[0, 0]
    values = [float(gower[name]) for name in names]
    order = np.arange(len(names))
    bars = ax.barh(order, values, color=colors, height=0.62)
    ax.set_yticks(order, labels=names)
    ax.invert_yaxis()
    ax.set_xlabel("Mean nearest-center Gower distance")
    ax.set_title("All-feature clustering distortion (lower is better)")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(values) * 1.28)
    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            ha="left",
            va="center",
            fontweight="bold",
        )

    ax = axes[0, 1]
    shap_errors = [
        float(fidelity[name]["attribution_rmse"]) for name in names
    ]
    bars = ax.barh(order, shap_errors, color=colors, height=0.62)
    ax.set_yticks(order, labels=names)
    ax.invert_yaxis()
    ax.set_xlabel("Attribution RMSE (model probability)")
    ax.set_title("KernelSHAP fidelity vs reference (lower is better)")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(shap_errors) * 1.65)
    for bar, value, name in zip(bars, shap_errors, names):
        score = fidelity[name]["attribution_r2"]
        ax.text(
            value + max(shap_errors) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}  |  R² {score:.3f}",
            ha="left",
            va="center",
            fontsize=9,
        )

    ax = axes[1, 0]
    colors = ["#2878b5" if w >= uniform_weight else "#9bbbd3" for w in weights]
    ax.bar(np.arange(1, len(weights) + 1), weights, color=colors)
    ax.axhline(
        uniform_weight,
        color="#d97706",
        linestyle="--",
        linewidth=1.5,
    )
    ax.text(
        len(weights) + 0.15,
        uniform_weight,
        f"Uniform ({uniform_weight:.3f})",
        va="center",
        color="#b45309",
        fontsize=9,
    )
    ax.set_xlim(0.5, len(weights) + 1.7)
    ax.set_xticks(np.arange(1, len(weights) + 1))
    ax.set_xlabel("Released center")
    ax.set_ylabel("Weight")
    ax.set_title("Released cluster weights")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("Run summary and scope", loc="left")
    dp_shap = fidelity["DP-CLARA"]["attribution_rmse"]
    no_noise_shap = fidelity["No-noise CLARA"]["attribution_rmse"]
    dp_gower = gower["DP-CLARA"]
    no_noise_gower = gower["No-noise CLARA"]
    summary = (
        f'Private fit runtime: {result["runtime_seconds"]:.2f} s\n'
        f'Reported epsilon: {result["epsilon_total"]:.4f}\n'
        f'Effective released centers: {effective_clusters:.2f} / {len(weights)}\n'
        f'KernelSHAP: {result["kernelshap_fidelity"]["explained_rows"]} held-out '
        f'rows; {result["kernelshap_fidelity"]["reference_background_rows"]} '
        'reference rows; all configured features.\n\n'
        f'DP vs no-noise Gower: {dp_gower:.4f} vs {no_noise_gower:.4f}\n'
        f'DP vs no-noise attribution RMSE: {dp_shap:.4f} vs {no_noise_shap:.4f}\n\n'
        'Baselines and all utility metrics are non-private host-side '
        'diagnostics.\nOne stochastic run; not a privacy certification.'
    )
    ax.text(
        0.02,
        0.95,
        summary,
        va="top",
        wrap=True,
        linespacing=1.55,
        fontsize=10,
        bbox={
            "boxstyle": "round,pad=0.7",
            "facecolor": "#f8fafc",
            "edgecolor": "#cbd5e1",
        },
    )

    fig.text(
        0.5,
        0.015,
        "Prototype result; full privacy proof and deployment review remain.",
        ha="center",
        color="#9b2c2c",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.03, 0.05, 0.97, 0.90))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(FIGURE_PATH)


if __name__ == "__main__":
    main()
