"""Publication-quality scaling law plots."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fit import power_law


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def _setup_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


def _annotate(ax, names, xs, ys):
    for i, name in enumerate(names):
        ax.annotate(name, (xs[i], ys[i]), textcoords="offset points",
                     xytext=(8, 4), fontsize=8, alpha=0.7)


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_scaling_curve(param_counts, val_losses, fit_result, model_names, path=None):
    """Log-log plot of parameter count vs validation loss with fitted curve."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(param_counts, val_losses, s=80, zorder=5, label="Measured")
    _annotate(ax, model_names, param_counts, val_losses)

    x_fit = np.logspace(np.log10(min(param_counts) * 0.5), np.log10(max(param_counts) * 2), 200)
    y_fit = power_law(x_fit, *fit_result["params"])
    a, b, c, r2 = fit_result["a"], fit_result["b"], fit_result["c"], fit_result["r_squared"]
    ax.plot(x_fit, y_fit, "--", color="tab:red", alpha=0.8,
            label=f"$L(N) = {a:.2f} \\cdot N^{{-{b:.3f}}} + {c:.2f}$\n$R^2 = {r2:.4f}$")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Parameter Count"); ax.set_ylabel("Validation Loss")
    ax.set_title("Loss vs Model Size"); ax.legend(fontsize=9)
    _save(fig, path or os.path.join(RESULTS_DIR, "scaling_curve.png"))


def plot_loss_trajectories(trajectories, path=None):
    """Training loss curves for all model sizes."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, traj in trajectories.items():
        window = max(1, len(traj) // 50)
        if window > 1 and len(traj) > window:
            smooth = np.convolve(traj, np.ones(window) / window, mode="valid")
            ax.plot(np.arange(len(smooth)), smooth, label=name, alpha=0.85)
        else:
            ax.plot(np.arange(len(traj)), traj, label=name, alpha=0.85)
    ax.set_xlabel("Training Step"); ax.set_ylabel("Loss")
    ax.set_title("Training Loss Trajectories"); ax.legend(title="Model Size")
    _save(fig, path or os.path.join(RESULTS_DIR, "loss_trajectories.png"))


def plot_compute_optimal(param_counts, token_counts, val_losses, model_names, path=None):
    """Plot parameter count vs token count, colored by loss. Show Chinchilla-optimal line."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(param_counts, token_counts, c=val_losses, cmap="viridis_r",
                    s=100, edgecolors="black", linewidths=0.5, zorder=5)
    _annotate(ax, model_names, param_counts, token_counts)
    fig.colorbar(sc, ax=ax, label="Validation Loss")

    n_range = np.logspace(np.log10(min(param_counts) * 0.5), np.log10(max(param_counts) * 2), 100)
    ax.plot(n_range, 20 * n_range, "--", color="tab:red", alpha=0.6,
            label="Chinchilla optimal ($D = 20N$)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Parameter Count (N)"); ax.set_ylabel("Training Tokens (D)")
    ax.set_title("Compute-Optimal Frontier"); ax.legend(fontsize=9)
    _save(fig, path or os.path.join(RESULTS_DIR, "compute_optimal.png"))
