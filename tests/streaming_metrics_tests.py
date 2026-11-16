"""Tests for the streaming metrics in numcompute_stream.metrics: streaming results
equal the batch metrics, rolling windows, growing label sets, AUC and validation."""
import numpy as np
import pytest

from numcompute_stream import metrics as M


def labelled_stream(n=1200, k=3, seed=0):
    """Seeded true and predicted labels, about 70 % correct."""
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, k, size=n)
    y_pred = np.where(rng.random(n) < 0.7, y_true, rng.integers(0, k, size=n))
    return y_true, y_pred


def feed(metric, a, b, size=97):
    """Update a metric chunk by chunk and return it."""
    for i in range(0, len(a), size):
        metric.update(a[i:i + size], b[i:i + size])
    return metric


@pytest.mark.parametrize("average", ["macro", "micro", "weighted", None])
@pytest.mark.parametrize("cls, batch", [
    (M.StreamingPrecision, M.precision),
    (M.StreamingRecall, M.recall),
    (M.StreamingF1, M.f1),
])
def test_streaming_prf_equals_batch(cls, batch, average):
    y_true, y_pred = labelled_stream()
    got = feed(cls(average=average), y_true, y_pred).result()
    np.testing.assert_allclose(got, batch(y_true, y_pred, average=average))


def test_streaming_binary_precision_equals_batch():
    y_true, y_pred = labelled_stream(k=2)
    got = feed(M.StreamingPrecision(average="binary", pos_label=1), y_true, y_pred).result()
    assert got == pytest.approx(M.precision(y_true, y_pred, average="binary"))


def test_streaming_binary_with_three_classes_raises():
    y_true, y_pred = labelled_stream(k=3)
    metric = feed(M.StreamingRecall(average="binary"), y_true, y_pred)
    with pytest.raises(ValueError, match="binary"):
        metric.result()


def test_streaming_accuracy_equals_batch_and_nan_before_data():
    y_true, y_pred = labelled_stream()
    metric = M.StreamingAccuracy()
    assert np.isnan(metric.result())
    assert feed(metric, y_true, y_pred).result() == pytest.approx(M.accuracy(y_true, y_pred))


def test_rolling_accuracy_uses_only_last_window_chunks():
    metric = M.StreamingAccuracy(window=2)
    metric.update([1, 1], [1, 1]).update([1, 1], [0, 0]).update([1, 1, 1, 1], [1, 1, 1, 1])
    assert metric.result() == pytest.approx(4 / 6)
    assert metric.n_samples_ == 6


def test_streaming_confusion_matrix_equals_batch_with_growing_labels():
    y_true = np.array(["a", "b", "a", "c", "d", "b", "d", "a"])
    y_pred = np.array(["a", "a", "b", "c", "d", "b", "c", "a"])
    cm = M.StreamingConfusionMatrix()
    cm.update(y_true[:3], y_pred[:3]).update(y_true[3:], y_pred[3:])
    np.testing.assert_array_equal(cm.result(), M.confusion_matrix(y_true, y_pred))
    assert cm.labels_.tolist() == ["a", "b", "c", "d"]
    assert cm.n_samples_ == 8 and cm.n_updates_ == 2


def test_rolling_confusion_matrix_realigns_old_chunks_to_new_labels():
    cm = M.StreamingConfusionMatrix(window=2)
    cm.update([0, 0], [0, 1]).update([1, 1], [1, 1]).update([2, 1], [2, 1])
    expected = M.confusion_matrix([1, 1, 2, 1], [1, 1, 2, 1], labels=[0, 1, 2])
    np.testing.assert_array_equal(cm.result(), expected)


def test_confusion_matrix_fixed_labels_reject_unknown():
    cm = M.StreamingConfusionMatrix(labels=[0, 1])
    assert cm.result().shape == (2, 2)
    with pytest.raises(ValueError, match="not in labels"):
        cm.update([0, 2], [0, 1])


def test_empty_chunk_is_no_op_for_every_metric():
    for metric in (M.StreamingAccuracy(), M.StreamingF1(), M.StreamingConfusionMatrix(),
                   M.StreamingAUC()):
        metric.update([], [])
    cm = M.StreamingConfusionMatrix().update([], [])
    assert cm.n_updates_ == 0 and cm.result().shape == (0, 0)


def test_reset_clears_state():
    y_true, y_pred = labelled_stream()
    metric = feed(M.StreamingF1(), y_true, y_pred).reset()
    assert np.isnan(metric.result())


def test_prf_nan_before_any_data():
    assert np.isnan(M.StreamingPrecision().result())


def test_mismatched_or_nan_chunks_raise():
    with pytest.raises(ValueError, match="same length"):
        M.StreamingAccuracy().update([1, 2], [1])
    with pytest.raises(ValueError, match="NaN"):
        M.StreamingConfusionMatrix().update([1.0, np.nan], [1.0, 1.0])


def test_streaming_auc_exact_on_bin_centred_scores():
    rng = np.random.default_rng(1)
    scores = (rng.integers(0, 100, size=2000) + 0.5) / 100
    y = (rng.random(2000) < scores).astype(int)
    metric = feed(M.StreamingAUC(n_bins=100), y, scores, size=250)
    assert metric.result() == pytest.approx(M.roc_auc_score(y, scores))


def test_streaming_auc_close_to_batch_on_continuous_scores():
    rng = np.random.default_rng(2)
    scores = rng.random(3000)
    y = (rng.random(3000) < scores).astype(int)
    metric = feed(M.StreamingAUC(n_bins=2000), y, scores, size=300)
    assert metric.result() == pytest.approx(M.roc_auc_score(y, scores), abs=1e-3)


def test_streaming_auc_undefined_with_one_class_and_ties_give_half():
    metric = M.StreamingAUC().update([1, 1], [0.2, 0.9])
    assert np.isnan(metric.result())
    metric.update([0, 0], [0.2, 0.9])
    assert metric.result() == pytest.approx(0.5)


def test_rolling_auc_forgets_old_chunks():
    metric = M.StreamingAUC(window=1)
    metric.update([0, 1], [0.9, 0.1])
    metric.update([0, 1], [0.1, 0.9])
    assert metric.result() == 1.0


def test_streaming_auc_rejects_bad_scores_and_config():
    with pytest.raises(ValueError, match="finite"):
        M.StreamingAUC().update([0, 1], [0.1, np.inf])
    with pytest.raises(ValueError):
        M.StreamingAUC(n_bins=1)
    with pytest.raises(ValueError):
        M.StreamingAUC(score_range=(1.0, 0.0))


@pytest.mark.parametrize("window, error", [(0, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_window_raises(window, error):
    with pytest.raises(error):
        M.StreamingAccuracy(window=window)


def test_invalid_average_raises():
    with pytest.raises(ValueError, match="average"):
        M.StreamingF1(average="samples")
