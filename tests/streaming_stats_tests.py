"""Tests for StreamStats.update_stats and StreamingHistogram: exact streaming
moments, quantile error bounds, sliding windows and adaptive histogram ranges."""
import numpy as np
import pytest

from numcompute_stream import stats
from numcompute_stream.stats import StreamingHistogram, StreamStats


def chunks(X, size):
    """Split X into consecutive chunks of the given size."""
    return [X[i:i + size] for i in range(0, len(X), size)]


def test_stream_stats_moments_equal_batch():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 3)) * [1, 10, 1000] + [0, 5, 1e6]
    X[rng.random(X.shape) < 0.03] = np.nan
    st = StreamStats()
    for c in chunks(X, 250):
        st.update_stats(c)
    np.testing.assert_allclose(st.mean(), stats.mean(X, axis=0))
    np.testing.assert_allclose(st.var(), stats.var(X, axis=0))
    np.testing.assert_allclose(st.var(ddof=1), stats.var(X, axis=0, ddof=1))
    np.testing.assert_array_equal(st.count(), stats.count(X, axis=0))
    np.testing.assert_allclose(st.min(), np.nanmin(X, axis=0))
    np.testing.assert_allclose(st.max(), np.nanmax(X, axis=0))


def test_stream_stats_quantiles_within_one_bin_width():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5000, 2)) * [1, 50]
    st = StreamStats(bins=128)
    for c in chunks(X, 400):
        st.update_stats(c)
    got = st.quantile([0.1, 0.5, 0.9])
    expected = np.quantile(X, [0.1, 0.5, 0.9], axis=0)
    assert np.all(np.abs(got - expected) <= st._hist.width_)


def test_stream_stats_one_dimensional_returns_scalars():
    st = StreamStats().update_stats(np.arange(10.0)).update_stats(np.arange(10.0, 20.0))
    assert st.mean() == pytest.approx(9.5)
    assert np.ndim(st.median()) == 0
    assert set(st.summary()) == {"count", "mean", "std", "min", "max", "q0.25", "q0.5", "q0.75"}


def test_sliding_window_moments_use_last_chunks_only():
    st = StreamStats(range=(0.0, 100.0), window=2)
    st.update_stats(np.full(5, 90.0)).update_stats(np.array([1.0, 3.0])).update_stats(
        np.array([5.0, 7.0]))
    assert st.mean() == pytest.approx(4.0)
    assert st.var() == pytest.approx(np.var([1.0, 3.0, 5.0, 7.0]))
    assert st.max() == 7.0 and st.count() == 4


def test_window_without_range_raises():
    with pytest.raises(ValueError, match="fixed range"):
        StreamStats(window=3)


def test_zero_variance_chunk_is_stable():
    st = StreamStats()
    st.update_stats(np.full((50, 2), 3.0))
    np.testing.assert_allclose(st.var(), 0.0)
    np.testing.assert_allclose(st.median(), 3.0, atol=1.0 / st._hist.bins + 1e-12)


def test_all_nan_and_empty_chunks_change_nothing():
    st = StreamStats().update_stats(np.array([[1.0, 2.0], [3.0, 4.0]]))
    before = st.mean()
    st.update_stats(np.full((3, 2), np.nan)).update_stats(np.empty((0, 2)))
    np.testing.assert_allclose(st.mean(), before)


def test_stream_stats_before_data_raises_and_bad_input_rejected():
    with pytest.raises(RuntimeError):
        StreamStats().mean()
    with pytest.raises(ValueError, match="infinity"):
        StreamStats().update_stats([1.0, np.inf])
    with pytest.raises(ValueError):
        StreamStats(quantiles=(0.5, 1.5))


def test_histogram_fixed_range_counts_equal_batch_histogram():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 10, size=2000)
    h = StreamingHistogram(bins=10, range=(0.0, 10.0))
    for c in chunks(x, 300):
        h.update(c)
    counts, edges = stats.histogram(x, bins=10, range=(0.0, 10.0))
    np.testing.assert_array_equal(h.counts_, counts)
    np.testing.assert_allclose(h.edges_, edges)


def test_histogram_out_of_range_values_counted_separately():
    h = StreamingHistogram(bins=4, range=(0.0, 4.0)).update([-1.0, 0.0, 4.0, 9.0, np.nan])
    assert h.counts_.tolist() == [1, 0, 0, 1]
    assert h.underflow_.tolist() == [1] and h.overflow_.tolist() == [1]


def test_adaptive_histogram_expands_and_keeps_every_count():
    h = StreamingHistogram(bins=8)
    h.update(np.linspace(0.0, 1.0, 50))
    h.update(np.linspace(-20.0, 100.0, 50))
    counts, edges = h.counts_, h.edges_
    assert counts.sum() == 100
    assert edges[0] <= -20.0 and edges[-1] >= 100.0
    assert h.underflow_.sum() == 0 and h.overflow_.sum() == 0


def test_adaptive_histogram_per_column_ranges_differ():
    X = np.column_stack([np.linspace(0, 1, 100), np.linspace(-500, 500, 100)])
    h = StreamingHistogram(bins=10).update(X)
    assert h.counts_.shape == (2, 10)
    assert h.edges_[0, -1] < 2 and h.edges_[1, -1] >= 500


def test_histogram_density_integrates_to_one():
    h = StreamingHistogram(bins=10, range=(0.0, 1.0)).update(np.random.default_rng(3).random(500))
    density, edges = h.histogram(density=True)
    assert np.sum(density * np.diff(edges)) == pytest.approx(1.0)


def test_histogram_sliding_window():
    h = StreamingHistogram(bins=2, range=(0.0, 2.0), window=1)
    h.update([0.5, 0.5]).update([1.5])
    assert h.counts_.tolist() == [0, 1]


def test_histogram_layout_change_raises():
    h = StreamingHistogram(bins=4).update(np.ones((3, 2)))
    with pytest.raises(ValueError, match="layout"):
        h.update(np.ones((3, 3)))


@pytest.mark.parametrize("kwargs", [{"bins": 1}, {"bins": 5}, {"bins": 4, "range": (2, 1)},
                                    {"bins": 4, "window": 2}])
def test_histogram_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        StreamingHistogram(**kwargs)


def test_quantile_out_of_range_level_raises():
    h = StreamingHistogram(bins=4).update([1.0, 2.0])
    with pytest.raises(ValueError):
        h.quantile(1.2)
