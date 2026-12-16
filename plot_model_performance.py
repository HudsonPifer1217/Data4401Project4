"""Plot baseline and team model performance across project phases."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def pooled_oof_accuracy(path: Path) -> float:
    frame = pd.read_csv(path)
    return float((frame["actual"] == frame["predicted"]).mean())


def main() -> None:
    phase1_oof = pd.read_csv(RESULTS_DIR / "pretrained/oof_predictions.csv")
    phase2_oof = pd.read_csv(
        RESULTS_DIR / "pretrained_and_manual_features/oof_predictions.csv"
    )
    phase2_five_feature_oof = pd.read_csv(
        RESULTS_DIR / "pretrained_five_features_holdout1_cv/oof_predictions.csv"
    )

    baseline_accuracy = float(phase1_oof["actual"].value_counts(normalize=True).max())
    phase1_accuracy = pooled_oof_accuracy(RESULTS_DIR / "pretrained/oof_predictions.csv")
    phase2_accuracy = float((phase2_oof["actual"] == phase2_oof["predicted"]).mean())
    phase2_five_feature_accuracy = float(
        (phase2_five_feature_oof["actual"] == phase2_five_feature_oof["predicted"]).mean()
    )

    fig, ax = plt.subplots(figsize=(13, 7))
    positions = [0, 1, 2, 3]
    accuracies = [
        baseline_accuracy,
        phase1_accuracy,
        phase2_accuracy,
        phase2_five_feature_accuracy,
    ]
    labels = [
        "Baseline\nMajority class",
        "Phase 1\nMobileNetV2",
        "Phase 2\nAll 20 manual features\n(23 encoded inputs)\n485 images",
        "Phase 2\n5 selected features\n505 images*",
        "Phase 3\nFinal class ensemble",
    ]
    bars = ax.bar(
        positions,
        accuracies,
        width=0.62,
        color=["#A5A5A5", "#4472C4", "#70AD47", "#A5C98B"],
    )

    for bar, accuracy in zip(bars, accuracies):
        ax.annotate(
            f"{accuracy:.1%}",
            (bar.get_x() + bar.get_width() / 2, accuracy),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xticks(positions + [4], labels)
    ax.tick_params(axis="x", labelsize=10, pad=8)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Performance by Project Phase")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=0.27, top=0.9)
    fig.text(
        0.5,
        0.08,
        "Pooled 5-fold OOF accuracy. Phase 1 and all-feature Phase 2 use the same "
        "485 images and folds.\n"
        "*Five-feature Phase 2 uses 505 images, including labeled Holdout Set 1, "
        "which was also used for feature selection; not directly comparable.",
        ha="center",
        va="center",
        fontsize=9,
        color="#555555",
    )
    fig.savefig(RESULTS_DIR / "model_performance_by_phase.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
