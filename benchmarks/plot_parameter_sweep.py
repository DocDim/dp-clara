import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "results" / "real_experiment_sweep.json"
FIGURE_PATH = ROOT / "results" / "real_experiment_sweep.png"


def main():
    payload = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    if payload["status"] != "completed":
        raise ValueError("the parameter sweep has not completed")
    summaries = payload["summary"]
    if not summaries or any(row["replicates"] < 10 for row in summaries):
        raise ValueError("each sweep setting must contain at least 10 replicates")

    labels = [
        f'ε_run={row["epsilon_run"]:g}\nq={row["q"]:g}'
        for row in summaries
    ]
    x = np.arange(len(summaries))
    width = 0.24
    methods = ("Random rows", "No-noise CLARA", "DP-CLARA")
    colors = ("#64748b", "#2f855a", "#2878b5")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(
        f'Adult Census sweep: {payload["seed_count"]} replicates per setting',
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0]
    for index, (method, color) in enumerate(zip(methods, colors)):
        means = [
            row["all_feature_gower_distortion"][method]["mean"]
            for row in summaries
        ]
        deviations = [
            row["all_feature_gower_distortion"][method]["sample_std"]
            for row in summaries
        ]
        positions = x + (index - 1) * width
        ax.bar(
            positions,
            means,
            width,
            yerr=deviations,
            capsize=3,
            label=method,
            color=color,
            alpha=0.92,
        )
    ax.set_xticks(x, labels=labels)
    ax.set_ylabel("Mean all-feature Gower distance")
    ax.set_title("Utility by ε/q setting (bars: mean; whiskers: SD)")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)

    ax = axes[1]
    means = [row["runtime_seconds"]["mean"] for row in summaries]
    deviations = [row["runtime_seconds"]["sample_std"] for row in summaries]
    ax.bar(
        x,
        means,
        yerr=deviations,
        capsize=4,
        color="#805ad5",
        alpha=0.9,
    )
    ax.set_xticks(x, labels=labels)
    ax.set_ylabel("DP fit runtime (seconds)")
    ax.set_title("Database runtime (mean ± sample SD)")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.02,
        "Replicate seeds control host-side baselines only; DP noise remains independently OS-backed.",
        ha="center",
        color="#52606d",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.03, 0.07, 0.97, 0.91))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(FIGURE_PATH)


if __name__ == "__main__":
    main()
