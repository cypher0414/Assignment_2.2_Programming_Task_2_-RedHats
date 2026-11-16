"""Tests for numcompute_stream.visualise, run with the non-interactive Agg backend:
every plot returns a Figure, saves to file and validates its input."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from numcompute_stream import visualise as V


@pytest.fixture(autouse=True)
def close_figures():
    """Close all figures after each test."""
    yield
    plt.close("all")


def test_plot_metric_over_time_returns_figure_and_handles_nan():
    values = [np.nan, np.nan, 0.8, 0.85, 0.9]
    fig = V.plot_metric_over_time(values, title="Accuracy", ylabel="acc", retrain_points=[1, 3])
    ax = fig.axes[0]
    assert ax.get_title(loc="left") == "Accuracy"
    assert ax.get_legend() is not None


def test_plot_metric_over_time_saves_file(tmp_path):
    path = tmp_path / "nested" / "metric.png"
    V.plot_metric_over_time([0.1, 0.2, 0.3], save_path=path)
    assert path.exists() and path.stat().st_size > 0


def test_plot_metric_over_time_draws_into_given_axes():
    fig, ax = plt.subplots()
    assert V.plot_metric_over_time([1.0, 2.0], ax=ax) is fig


def test_compare_models_two_lines_with_means_in_legend():
    fig = V.compare_models([0.5, 0.7, 0.9], [0.6, 0.6], labels=("small", "large"))
    texts = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert texts == ["small (mean 0.700)", "large (mean 0.600)"]


def test_compare_models_requires_two_labels():
    with pytest.raises(ValueError, match="two names"):
        V.compare_models([1.0], [1.0], labels=("only",))


def test_plot_predictions_vs_ground_truth_string_labels(tmp_path):
    y_true = np.array(["a", "b", "b", "c", "a"])
    y_pred = np.array(["a", "b", "c", "c", "b"])
    fig = V.plot_predictions_vs_ground_truth(y_true, y_pred, save_path=tmp_path / "p.svg")
    assert len(fig.axes) == 2
    assert "accuracy 0.600" in fig.axes[0].get_title(loc="left")


def test_plot_predictions_vs_ground_truth_validates_input():
    with pytest.raises(ValueError, match="equal length"):
        V.plot_predictions_vs_ground_truth([1, 2], [1])
    with pytest.raises(ValueError, match="max_points"):
        V.plot_predictions_vs_ground_truth([1], [1], max_points=0)


def test_plot_confusion_matrix_normalized_text():
    fig = V.plot_confusion_matrix([[3, 1], [0, 4]], labels=["no", "yes"], normalize=True)
    texts = {t.get_text() for t in fig.axes[0].texts}
    assert {"0.75", "0.25", "1.00"} <= texts


def test_plot_confusion_matrix_rejects_non_square():
    with pytest.raises(ValueError, match="square"):
        V.plot_confusion_matrix(np.ones((2, 3)))


def test_plot_buffer_size_tradeoff_two_panels():
    fig = V.plot_buffer_size_tradeoff([100, 500, 1000], [0.8, 0.85, 0.83], [0.5, 0.3, 0.2])
    assert len(fig.axes) == 2
    with pytest.raises(ValueError, match="same length"):
        V.plot_buffer_size_tradeoff([100, 500], [0.8], [0.1, 0.2])


@pytest.mark.parametrize("bad", [[], [[1.0, 2.0]], ["x", "y"]])
def test_invalid_metric_values_raise(bad):
    with pytest.raises(ValueError):
        V.plot_metric_over_time(bad)