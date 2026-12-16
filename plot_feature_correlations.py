"""Plot the strongest interpretable Phase 1 probability associations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "phase2_prob_kelly"

FEATURE_LABELS = {
    "people_main_subject": "Person is main subject",
    "person_scale_large": "Large person in frame",
    "close_up": "Close-up",
    "street_or_road": "Street or road",
    "nature_or_city": "Nature or city",
    "leading_lines": "Leading lines",
}


def main() -> None:
    correlations = pd.read_csv(
        RESULTS_DIR / "prob_kelly_vs_actual_correlations.csv", index_col=0
    )
    correlations = correlations.loc[list(FEATURE_LABELS)]

    y = np.arange(len(correlations))
    height = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        y + height / 2,
        correlations["corr_with_prob_kelly"],
        height=height,
        label="Phase 1 model P(Kelly)",
        color="darkorange",
    )
    ax.barh(
        y - height / 2,
        correlations["corr_with_actual"],
        height=height,
        label="Actual author (1 = Kelly)",
        color="steelblue",
    )
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(y, [FEATURE_LABELS[name] for name in correlations.index])
    ax.invert_yaxis()
    ax.set_xlim(-0.5, 0.5)
    ax.set_xlabel("Pearson correlation (r)")
    ax.set_title("Hand-Labeled Features Associated with Kelly vs. Alex")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.text(
        0.5,
        -0.18,
        "Positive r aligns with Kelly; negative r aligns with Alex. "
        "n = 485; associations are not causal.",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "top_feature_correlations.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
