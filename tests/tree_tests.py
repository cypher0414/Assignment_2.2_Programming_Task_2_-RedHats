"""Tests for numcompute_stream.tree: impurity, the vectorised split search,
DecisionTreeClassifier fitting and prediction, buffered partial_fit, and edge cases
(ties, adjacent floats, huge values, NaN, unseen classes, invalid input)."""
import numpy as np
import pytest

from numcompute_stream.tree import DecisionTreeClassifier, best_split,impurity


def make_blobs(n=300, seed=0):
    """Two separable classes in 3 features, seeded."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return X, y


def brute_force_split(X, y, n_classes, criterion="gini"):
    """Reference split search that tries every cut with plain loops."""
    best = (np.inf, -1, np.nan)
    n = len(y)
    parent = impurity(np.bincount(y, minlength=n_classes), criterion)
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        for a, b in zip(values[:-1], values[1:]):
            thr = a / 2 + b / 2
            mask = X[:, j] <= thr
            left = np.bincount(y[mask], minlength=n_classes)
            right = np.bincount(y[~mask], minlength=n_classes)
            score = (mask.sum() * impurity(left, criterion)
                     + (~mask).sum() * impurity(right, criterion)) / n
            if score < best[0] - 1e-12:
                best = (score, j, thr)
    return best[1], best[2], parent - best[0]


def per_row_predict(tree, X):
    """Reference prediction that walks the tree one row at a time."""
    t = tree.tree_
    out = []
    for row in X:
        node = 0
        while t.feature[node] >= 0:
            node = (t.children_left[node] if row[t.feature[node]] <= t.threshold[node]
                    else t.children_right[node])
        out.append(tree._tree_classes[np.argmax(t.value[node])])
    return np.array(out)


def test_impurity_known_values():
    assert impurity([5, 5]) == pytest.approx(0.5)
    assert impurity([5, 5], "entropy") == pytest.approx(1.0)
    assert impurity([7, 0]) == 0.0
    assert impurity([7, 0], "entropy") == 0.0
    assert impurity([0, 0]) == 0.0


def test_impurity_is_vectorised_over_leading_axes():
    counts = np.array([[[5, 5], [10, 0]], [[1, 3], [0, 0]]])
    out = impurity(counts)
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out, [[0.5, 0.0], [0.375, 0.0]])


def test_impurity_unknown_criterion_raises():
    with pytest.raises(ValueError, match="criterion"):
        impurity([1, 2], "mse")


def test_best_split_separable_midpoint():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])
    f, thr, gain = best_split(X, y, 2)
    assert (f, thr) == (0, 2.5)
    assert gain == pytest.approx(0.5)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_best_split_matches_brute_force(criterion):
    rng = np.random.default_rng(3)
    X = np.round(rng.normal(size=(120, 4)), 1)
    y = rng.integers(0, 3, size=120)
    f, thr, gain = best_split(X, y, 3, criterion)
    bf, bthr, bgain = brute_force_split(X, y, 3, criterion)
    assert f == bf
    assert thr == pytest.approx(bthr)
    assert gain == pytest.approx(bgain)


def test_best_split_tie_goes_to_first_feature():
    X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    y = np.array([0, 0, 1, 1])
    assert best_split(X, y, 2)[0] == 0
    assert best_split(X, y, 2, features=[1, 0])[0] == 1


def test_best_split_constant_feature_gives_no_split():
    X = np.full((10, 2), 3.0)
    y = np.array([0, 1] * 5)
    assert best_split(X, y, 2)[0] == -1


def test_best_split_never_separates_tied_values():
    X = np.array([[1.0], [1.0], [1.0], [2.0]])
    y = np.array([0, 1, 0, 1])
    f, thr, _ = best_split(X, y, 2)
    assert f == 0 and 1.0 <= thr < 2.0


def test_best_split_adjacent_floats_keep_partition():
    a = 1.0
    b = np.nextafter(a, 2.0)
    X = np.array([[a], [a], [b], [b]])
    y = np.array([0, 0, 1, 1])
    f, thr, _ = best_split(X, y, 2)
    assert f == 0
    np.testing.assert_array_equal(X[:, 0] <= thr, [True, True, False, False])


def test_best_split_huge_values_do_not_overflow():
    X = np.array([[-1e308], [-1e308], [1e308], [1e308]])
    y = np.array([0, 0, 1, 1])
    f, thr, _ = best_split(X, y, 2)
    assert f == 0 and np.isfinite(thr)


def test_best_split_sends_nan_right():
    X = np.array([[1.0], [2.0], [np.nan], [np.nan]])
    y = np.array([0, 0, 1, 1])
    f, thr, gain = best_split(X, y, 2)
    assert (f, thr) == (0, 2.0)
    assert gain == pytest.approx(0.5)


def test_best_split_respects_min_samples_leaf():
    X = np.arange(10.0).reshape(-1, 1)
    y = np.array([0] + [1] * 9)
    f, thr, _ = best_split(X, y, 2, min_samples_leaf=3)
    assert f == 0 and (X[:, 0] <= thr).sum() >= 3


def test_fit_predict_separable_data():
    X, y = make_blobs()
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.score(X, y) == 1.0


def test_predict_proba_rows_sum_to_one():
    X, y = make_blobs()
    proba = DecisionTreeClassifier(max_depth=3).fit(X, y).predict_proba(X)
    assert proba.shape == (len(X), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_vectorised_predict_equals_per_row_traversal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    X[rng.random(X.shape) < 0.05] = np.nan
    y = rng.integers(0, 3, size=400)
    tree = DecisionTreeClassifier(max_depth=6).fit(X, y)
    np.testing.assert_array_equal(tree.predict(X), per_row_predict(tree, X))


def test_string_labels():
    X, y = make_blobs()
    labels = np.where(y == 1, "spam", "ham")
    tree = DecisionTreeClassifier(max_depth=4).fit(X, labels)
    assert set(tree.predict(X)) <= {"ham", "spam"}
    assert tree.classes_.tolist() == ["ham", "spam"]


def test_max_depth_is_respected():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 4))
    y = rng.integers(0, 4, size=500)
    for depth in (1, 2, 5):
        assert DecisionTreeClassifier(max_depth=depth).fit(X, y).get_depth() <= depth


def test_min_samples_split_makes_single_leaf():
    X, y = make_blobs(n=10)
    tree = DecisionTreeClassifier(min_samples_split=11).fit(X, y)
    assert tree.get_n_leaves() == 1 and tree.get_depth() == 0


def test_min_samples_leaf_is_respected():
    X, y = make_blobs(n=200)
    tree = DecisionTreeClassifier(min_samples_leaf=15).fit(X, y)
    t = tree.tree_
    assert t.n_node_samples[t.feature < 0].min() >= 15


def test_single_class_gives_pure_leaf():
    X = np.random.default_rng(0).normal(size=(20, 2))
    tree = DecisionTreeClassifier().fit(X, np.full(20, 7))
    assert tree.get_n_leaves() == 1
    assert np.all(tree.predict(X) == 7)
    np.testing.assert_allclose(tree.predict_proba(X), 1.0)


def test_xor_needs_zero_gain_first_split():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] * 5)
    y = np.array([0, 1, 1, 0] * 5)
    assert DecisionTreeClassifier(max_depth=2).fit(X, y).score(X, y) == 1.0


def test_entropy_criterion_fits():
    X, y = make_blobs()
    assert DecisionTreeClassifier(criterion="entropy").fit(X, y).score(X, y) == 1.0


def test_max_features_reproducible_with_seed():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 8))
    y = (X[:, 3] > 0).astype(int) + (X[:, 6] > 0.5)
    a = DecisionTreeClassifier(max_features="sqrt", random_state=1, max_depth=4).fit(X, y)
    b = DecisionTreeClassifier(max_features="sqrt", random_state=1, max_depth=4).fit(X, y)
    np.testing.assert_array_equal(a.tree_.feature, b.tree_.feature)
    np.testing.assert_array_equal(a.tree_.threshold, b.tree_.threshold)


def test_nan_features_train_and_predict():
    X, y = make_blobs()
    X = X.copy()
    X[::7, 0] = np.nan
    tree = DecisionTreeClassifier(max_depth=5).fit(X, y)
    assert tree.predict(X).shape == y.shape
    assert tree.score(X, y) > 0.9


def test_feature_importances_sum_to_one_and_find_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    y = (X[:, 2] > 0).astype(int)
    imp = DecisionTreeClassifier(max_depth=3).fit(X, y).feature_importances_
    assert imp.sum() == pytest.approx(1.0)
    assert np.argmax(imp) == 2


def test_export_text_uses_feature_names():
    X, y = make_blobs()
    text = DecisionTreeClassifier(max_depth=2).fit(X, y).export_text(["a", "b", "c"])
    assert "a <=" in text and "class:" in text


def test_partial_fit_predict_before_first_retrain_raises():
    X, y = make_blobs()
    tree = DecisionTreeClassifier(buffer_size=500).partial_fit(X[:100], y[:100])
    assert tree.buffer_count_ == 100 and tree.n_retrains_ == 0
    with pytest.raises(RuntimeError, match="no trained tree"):
        tree.predict(X)


def test_partial_fit_retrains_when_buffer_full_and_clears_buffer():
    X, y = make_blobs(n=300)
    tree = DecisionTreeClassifier(buffer_size=200)
    flags = []
    for i in range(0, 300, 50):
        tree.partial_fit(X[i:i + 50], y[i:i + 50])
        flags.append(tree.retrained_)
    assert flags == [False, False, False, True, False, False]
    assert tree.n_retrains_ == 1 and tree.buffer_count_ == 100
    assert tree.last_train_size_ == 200 and len(tree.retrain_times_) == 1


def test_predictions_unchanged_between_retrains():
    X, y = make_blobs(n=600)
    tree = DecisionTreeClassifier(buffer_size=200).partial_fit(X[:200], y[:200])
    before = tree.predict(X)
    tree.partial_fit(X[200:350], 1 - y[200:350])
    np.testing.assert_array_equal(tree.predict(X), before)


def test_large_chunk_triggers_one_retrain_on_whole_buffer():
    X, y = make_blobs(n=300)
    tree = DecisionTreeClassifier(buffer_size=100).partial_fit(X, y)
    assert tree.n_retrains_ == 1 and tree.last_train_size_ == 300


def test_retrain_uses_only_latest_buffer_and_adapts_to_drift():
    X, y = make_blobs(n=400)
    tree = DecisionTreeClassifier(buffer_size=200)
    tree.partial_fit(X[:200], y[:200])
    tree.partial_fit(X[200:], 1 - y[200:])
    assert tree.last_train_size_ == 200
    assert tree.score(X[200:], 1 - y[200:]) == 1.0


def test_flush_trains_on_leftover_buffer():
    X, y = make_blobs(n=150)
    tree = DecisionTreeClassifier(buffer_size=1000).partial_fit(X, y).flush()
    assert tree.n_retrains_ == 1 and tree.buffer_count_ == 0 and tree.retrained_
    assert DecisionTreeClassifier().flush().n_retrains_ == 0


def test_empty_chunk_is_no_op():
    X, y = make_blobs(n=50)
    tree = DecisionTreeClassifier(buffer_size=10).partial_fit(X, y)
    leaves = tree.get_n_leaves()
    tree.partial_fit(np.empty((0, 3)), np.empty(0))
    assert not tree.retrained_ and tree.buffer_count_ == 0 and tree.get_n_leaves() == leaves


def test_partial_fit_one_chunk_equals_fit():
    X, y = make_blobs()
    a = DecisionTreeClassifier(max_depth=4).fit(X, y)
    b = DecisionTreeClassifier(max_depth=4, buffer_size=len(X)).partial_fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_buffer_is_a_copy_of_the_chunk():
    X, y = make_blobs(n=100)
    tree = DecisionTreeClassifier(buffer_size=150)
    chunk = X[:100].copy()
    tree.partial_fit(chunk, y[:100])
    chunk[:] = 0.0
    tree.partial_fit(X[:50], y[:50])
    assert tree.tree_.feature[0] >= 0


def test_fixed_classes_keep_proba_width_and_reject_unknown():
    X, y = make_blobs(n=100)
    tree = DecisionTreeClassifier(buffer_size=50, classes=[0, 1, 2])
    tree.partial_fit(X[:50], np.zeros(50, dtype=int))
    assert tree.predict_proba(X).shape == (100, 3)
    with pytest.raises(ValueError, match="not in classes"):
        tree.partial_fit(X[:5], np.full(5, 9))


def test_new_class_mid_stream_extends_proba_with_zero_column():
    X, y = make_blobs(n=200)
    tree = DecisionTreeClassifier(buffer_size=100).partial_fit(X[:100], y[:100])
    tree.partial_fit(X[100:110], np.full(10, 5))
    proba = tree.predict_proba(X)
    assert tree.classes_.tolist() == [0, 1, 5]
    assert proba.shape == (200, 3)
    np.testing.assert_allclose(proba[:, 2], 0.0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_feature_count_mismatch_raises():
    X, y = make_blobs(n=50)
    tree = DecisionTreeClassifier(buffer_size=10).partial_fit(X, y)
    with pytest.raises(ValueError, match="features"):
        tree.partial_fit(X[:, :2], y)
    with pytest.raises(ValueError, match="features"):
        tree.predict(X[:, :2])


@pytest.mark.parametrize("X, y, match", [
    (np.array([[1.0, np.inf]]), [0], "infinity"),
    (np.array([1.0, 2.0]), [0, 1], "dimension"),
    (np.ones((3, 2)), [0, 1], "same number of samples"),
    (np.ones((2, 2)), [0.0, np.nan], "NaN"),
    (np.array([["a", "b"]]), [0], "numeric"),
])
def test_invalid_inputs_raise_value_error(X, y, match):
    with pytest.raises(ValueError, match=match):
        DecisionTreeClassifier().fit(X, y)


@pytest.mark.parametrize("kwargs, error", [
    ({"buffer_size": 0}, ValueError),
    ({"buffer_size": 2.5}, TypeError),
    ({"max_depth": 0}, ValueError),
    ({"min_samples_split": 1}, ValueError),
    ({"criterion": "mse"}, ValueError),
    ({"max_features": 0}, ValueError),
    ({"max_features": 1.5}, ValueError),
    ({"max_features": "half"}, ValueError),
    ({"classes": [1, 1]}, ValueError),
    ({"min_impurity_decrease": -1.0}, ValueError),
])
def test_invalid_hyperparameters_raise(kwargs, error):
    with pytest.raises(error):
        DecisionTreeClassifier(**kwargs)


def test_reset_forgets_everything():
    X, y = make_blobs()
    tree = DecisionTreeClassifier(buffer_size=100).partial_fit(X, y).reset()
    assert not tree.is_fitted_ and tree.n_retrains_ == 0 and tree.n_samples_seen_ == 0
