import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

__all__ = [
    "plot_metric_over_time",
    "compare_models",
    "plot_predictions_vs_ground_truth",
    "plot_confusion_matrix",
    "plot_buffer_size_tradeoff",
]

SERIES = ("#2a78d6", "#eb6834")
GOOD = "#0ca30c"
CRITICAL = "#d03b3b"
NEUTRAL = "#8a8983"
TEXT = "#3a3a38"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"
SEQUENTIAL = ("#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b")


def _as_series(values, name):
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric ({exc})") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence, got shape {arr.shape}")
    return arr


def _new_axes(ax, figsize):
    if ax is not None:
        return ax.figure, ax
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=12, loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT, fontsize=10)


def _mark_retrains(ax, retrain_points, label=True):
    if retrain_points is None:
        return
    points = np.asarray(retrain_points).reshape(-1)
    for i, x in enumerate(points):
        ax.axvline(x, color=NEUTRAL, linewidth=0.8, linestyle=(0, (3, 3)), alpha=0.7,
                   label="retrain" if (label and i == 0) else None, zorder=1)


def _finish(fig, save_path, show):
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    if save_path is not None:
        folder = os.path.dirname(os.fspath(save_path))
        if folder:
            os.makedirs(folder, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    if show:
        plt.show()
    return fig


def plot_metric_over_time(metric_values, title="Metric over time", ylabel="Accuracy",
                          xlabel="Chunk", label=None, retrain_points=None, ylim=None,
                          ax=None, save_path=None, show=False):
    values = _as_series(metric_values, "metric_values")
    fig, ax = _new_axes(ax, (8, 3.6))
    x = np.arange(values.size)
    _mark_retrains(ax, retrain_points)
    ax.plot(x, values, color=SERIES[0], linewidth=2, label=label, zorder=3)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size:
        last = finite[-1]
        ax.plot(x[last], values[last], "o", color=SERIES[0], markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
        text = f"{values[last]:.3f}" if label is None else f"{label}: {values[last]:.3f}"
        ax.annotate(text, (x[last], values[last]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    if ylim is not None:
        ax.set_ylim(*ylim)
    _style(ax, title, xlabel, ylabel)
    if retrain_points is not None:
        ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                  labelcolor=TEXT)
    return _finish(fig, save_path, show)


def compare_models(metric1, metric2, labels=("Model 1", "Model 2"), title="Model comparison",
                   ylabel="Accuracy", xlabel="Chunk", ylim=None, ax=None, save_path=None,
                   show=False):
    series = [_as_series(metric1, "metric1"), _as_series(metric2, "metric2")]
    labels = list(labels)
    if len(labels) != 2:
        raise ValueError(f"labels must hold exactly two names, got {len(labels)}")
    fig, ax = _new_axes(ax, (8, 3.6))
    for values, name, color in zip(series, labels, SERIES):
        mean = np.nanmean(values) if np.isfinite(values).any() else np.nan
        ax.plot(np.arange(values.size), values, color=color, linewidth=2,
                label=f"{name} (mean {mean:.3f})", zorder=3)
    if ylim is not None:
        ax.set_ylim(*ylim)
    _style(ax, title, xlabel, ylabel)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, labelcolor=TEXT)
    return _finish(fig, save_path, show)


def plot_confusion_matrix(cm, labels=None, title="Confusion matrix", normalize=False, ax=None,
                          save_path=None, show=False):
    cm = np.asarray(cm, dtype=np.float64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"cm must be a square 2-D array, got shape {cm.shape}")
    k = cm.shape[0]
    names = [str(v) for v in (range(k) if labels is None else labels)]
    if len(names) != k:
        raise ValueError(f"labels has {len(names)} entries, expected {k}")
    shown = cm
    if normalize:
        rows = cm.sum(axis=1, keepdims=True)
        shown = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
    fig, ax = _new_axes(ax, (4.2, 3.8))
    cmap = LinearSegmentedColormap.from_list("nc_blue", SEQUENTIAL)
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=shown.max() if shown.max() > 0 else 1)
    threshold = (shown.max() if shown.max() > 0 else 1) * 0.55
    for i in range(k):
        for j in range(k):
            text = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color=SURFACE if shown[i, j] > threshold else TEXT)
    ax.set_xticks(range(k), names)
    ax.set_yticks(range(k), names)
    ax.set_xlabel("Predicted", color=TEXT, fontsize=10)
    ax.set_ylabel("True", color=TEXT, fontsize=10)
    ax.tick_params(colors=TEXT, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left", pad=10)
    return _finish(fig, save_path, show)


def plot_predictions_vs_ground_truth(y_true, y_pred, title="Predictions vs ground truth",
                                     max_points=200, save_path=None, show=False):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1 or yt.size == 0 or yt.size != yp.size:
        raise ValueError(
            f"y_true and y_pred must be non-empty 1-D arrays of equal length, "
            f"got shapes {yt.shape} and {yp.shape}"
        )
    if isinstance(max_points, (bool, np.bool_)) or not isinstance(max_points, (int, np.integer)) \
            or max_points < 1:
        raise ValueError(f"max_points must be a positive integer, got {max_points!r}")
    classes = np.unique(np.concatenate([yt, yp]))
    t_idx, p_idx = np.searchsorted(classes, yt), np.searchsorted(classes, yp)
    k = classes.size
    cm = np.bincount(t_idx * k + p_idx, minlength=k * k).reshape(k, k)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8),
                                      gridspec_kw={"width_ratios": [2.4, 1]})
    n = int(np.minimum(max_points, yt.size))
    x = np.arange(n)
    ok = t_idx[:n] == p_idx[:n]
    left.scatter(x, t_idx[:n], s=70, facecolors="none", edgecolors=NEUTRAL, linewidths=1.2,
                 label="ground truth", zorder=2)
    left.scatter(x[ok], p_idx[:n][ok], s=18, color=GOOD, label=f"correct ({ok.sum()})", zorder=3)
    left.scatter(x[~ok], p_idx[:n][~ok], s=34, color=CRITICAL, marker="X", edgecolors=SURFACE,
                 linewidths=0.8, label=f"wrong ({(~ok).sum()})", zorder=4)
    left.set_ylim(-0.6, k - 0.4)
    left.set_yticks(range(k), [str(c) for c in classes])
    accuracy = float(np.mean(t_idx == p_idx))
    _style(left, f"{title} (accuracy {accuracy:.3f})", "Sample in chunk", "Class")
    left.legend(frameon=False, fontsize=9, loc="upper right", ncol=3, labelcolor=TEXT,
                bbox_to_anchor=(1.0, 1.16))
    plot_confusion_matrix(cm, classes, title="Confusion matrix (latest chunk)", ax=right)
    return _finish(fig, save_path, show)


def plot_buffer_size_tradeoff(buffer_sizes, accuracy, retrain_time, title=None,
                              accuracy_label="Mean prequential accuracy",
                              time_label="Total retrain time (s)", save_path=None, show=False):
    sizes = _as_series(buffer_sizes, "buffer_sizes")
    acc = _as_series(accuracy, "accuracy")
    cost = _as_series(retrain_time, "retrain_time")
    if not sizes.size == acc.size == cost.size:
        raise ValueError("buffer_sizes, accuracy and retrain_time must have the same length")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, values, label, color in ((axes[0], acc, accuracy_label, SERIES[0]),
                                     (axes[1], cost, time_label, SERIES[1])):
        ax.plot(sizes, values, color=color, linewidth=2, zorder=3)
        ax.plot(sizes, values, "o", color=color, markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{int(s)}" for s in sizes])
        ax.minorticks_off()
        _style(ax, label, "buffer_size", None)
    if title:
        fig.suptitle(title, color=TEXT, fontsize=13, x=0.01, ha="left")
    return _finish(fig, save_path, show)