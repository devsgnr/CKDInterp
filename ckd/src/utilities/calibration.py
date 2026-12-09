import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import brier_score_loss

def bin_stats(p, y, EDGES, N_BINS):
    """Per-bin count, mean predicted P(CKD), observed CKD fraction."""
    idx = np.digitize(p, EDGES[1:-1])  # values 0 .. N_BINS-1
    count = np.array([(idx == b).sum() for b in range(N_BINS)])
    conf = np.array([p[idx == b].mean() if (idx == b).any() else np.nan for b in range(N_BINS)])
    obs = np.array([y[idx == b].mean() if (idx == b).any() else np.nan for b in range(N_BINS)])
    return count, conf, obs


def ece(p, y, EDGES, N_BINS):
    count, conf, obs = bin_stats(p, y, EDGES, N_BINS)
    ok = count > 0
    return float(np.sum(count[ok] / count.sum() * np.abs(obs[ok] - conf[ok])))


def plot(model_name, runs, edges, n_bins, path):
    """
    Calibration check for ONE model.

    model_name: str, used for the title and the output file name
    runs:       list of (p_ckd, is_ckd) array pairs, one pair per run
    Returns the ECE and Brier summaries so they can be saved with the other results.
    """
    eces = [ece(p, y, edges, n_bins) for p, y in runs]
    briers = [float(brier_score_loss(y, p)) for p, y in runs]

    # Summarize the ECE and Brier scores over all runs
    summary = {
        "model_name": model_name,
        "ece": {"mean": float(np.mean(eces)), "std": float(np.std(eces, ddof=1))},
        "brier": {"mean": float(np.mean(briers)), "std": float(np.std(briers, ddof=1))},
    }

    # Pool all runs for the diagram (same 120 patients repeated, so this is a
    # visual summary, not 1,200 independent observations)
    p_all = np.concatenate([p for p, _ in runs])
    y_all = np.concatenate([y for _, y in runs])
    count, conf, obs = bin_stats(p_all, y_all, edges, n_bins)

    # Create the reliability diagram
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ok = count > 0
    ax.plot(conf[ok], obs[ok], "o", label="model")

    # Annotate each point with the number of patients in that bin
    for c, o, n in zip(conf[ok], obs[ok], count[ok]):
        ax.annotate(str(n), (c, o), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)

    # Plot formatting
    ax.set_title(model_name, fontsize=9)
    ax.set_xlabel("Mean predicted P(CKD)")
    ax.set_ylabel("Observed fraction with CKD")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    fig.tight_layout()

    fig.savefig(os.path.join(path, f"calibration_{model_name}.pdf"), dpi=600, bbox_inches="tight")
    plt.close(fig)

    return summary