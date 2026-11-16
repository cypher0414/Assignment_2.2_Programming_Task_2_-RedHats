"""
tree.py
Decision tree classifier built from scratch with NumPy, with buffered
retraining for streaming data.

DecisionTreeClassifier grows a depth-limited CART-style tree using Gini or
entropy impurity. fit(X, y) trains from scratch. partial_fit(X_chunk, y_chunk)
appends the chunk to an internal buffer, and once the buffer holds at least
`buffer_size` samples the tree is retrained on the buffered data and the
buffer is cleared. Between retrains, predict uses the most recent tree.
"""

import time
import numpy as np
from .metrics import accuracy
from .pipeline import Estimator
from .utils import as_float_array

__all__ = ["DecisionTreeClassifier", "impurity", "best_split"]
_CRITERIA = ("gini", "entropy")
_MAX_FEATURES_STRINGS = ("sqrt", "log2")

def _check_int(value, name, minimum, allow_none=False):
    """
    Validate an integer hyperparameter.

    Parameters
    ----------
    value : object
        Value to check.
    name : str
        Parameter name used in error messages.
    minimum : int
        Smallest allowed value.
    allow_none : bool, default False
        Accept None and return it unchanged.

    Returns
    -------
    int or None
        The validated value.

    Raises
    ------
    TypeError
        If `value` is not an integer (booleans are rejected).
    ValueError
        If `value` is smaller than `minimum`.
    """
    if value is None and allow_none:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)

def _check_X(X, n_features=None, name="X"):
    """
    Validate a feature matrix.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
        Numeric features. NaN means missing; infinity is rejected.
    n_features : int, optional
        Expected number of columns.
    name : str, default "X"
        Name used in error messages.

    Returns
    -------
    np.ndarray of float64, shape (n_samples, n_features)

    Raises
    ------
    ValueError
        If `X` is not numeric, not 2-D, contains infinity, or has the wrong
        number of columns.
    """
    X = as_float_array(X, name, ndim=2, allow_inf=False).astype(np.float64, copy=False)
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(
            f"{name} has {X.shape[1]} features, but the tree expects {n_features}"
        )
    return X

def _check_y(y, n_samples):
    """
    Validate a label vector against the number of samples.

    Parameters
    ----------
    y : array_like, shape (n_samples,) or (n_samples, 1)
        Class labels of any type (integers, strings, ...).
    n_samples : int
        Number of rows of the matching X.

    Returns
    -------
    np.ndarray, shape (n_samples,)

    Raises
    ------
    ValueError
        If `y` is not 1-D, its length differs from `n_samples`, or it
        contains NaN.
    """
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D (n_samples,), got shape {y.shape}")
    if y.shape[0] != n_samples:
        raise ValueError(
            f"X and y must have the same number of samples, got {n_samples} and {y.shape[0]}"
        )
    if y.dtype.kind == "f" and np.isnan(y).any():
        raise ValueError("y contains NaN; drop unlabelled samples before training")
    return y

def impurity(counts, criterion="gini"):
    """
    Impurity of one or many class-count vectors.

    Parameters
    ----------
    counts : array_like, shape (..., n_classes)
        Class counts; the last axis holds one count per class.
    criterion : {"gini", "entropy"}, default "gini"
        Gini impurity 1 - sum(p^2), or entropy -sum(p log2 p).

    Returns
    -------
    float or np.ndarray, shape counts.shape[:-1]
        Impurity of every count vector. An empty vector (all zeros) has
        impurity 0.

    Raises
    ------
    ValueError
        If `criterion` is unknown.

    Notes
    -----
    Fully vectorised: the same call scores every candidate split of every
    feature at once. 0 * log(0) is taken as 0 without evaluating log(0).
    Time: O(N). Space: O(N) for N count entries.
    """
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}, got {criterion!r}")
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    if criterion == "gini":
        out = 1.0 - np.sum(p * p, axis=-1)
    else:
        # log2(p) is only evaluated where p > 0, so 0 * log(0) contributes 0
        logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
        out = -np.sum(p * logp, axis=-1)
    out = np.where(total[..., 0] > 0, out, 0.0)
    # rounding can leave values like -1e-17 for pure nodes
    return np.maximum(out, 0.0)

def best_split(X, y, n_classes, criterion="gini", features=None, min_samples_leaf=1):
    """
    Find the best axis-aligned split of one node, vectorised over all
    candidate thresholds and features.

    Parameters
    ----------
    X : np.ndarray of float, shape (n, d)
        Samples in the node. NaN means missing.
    y : np.ndarray of int, shape (n,)
        Class codes in [0, n_classes).
    n_classes : int
        Number of classes.
    criterion : {"gini", "entropy"}, default "gini"
        Impurity measure.
    features : array_like of int, optional
        Columns to consider (default: all). Ties are broken in this order.
    min_samples_leaf : int, default 1
        Minimum number of samples each child must keep.

    Returns
    -------
    feature : int
        Best column, or -1 if no valid split exists.
    threshold : float
        Samples with X[:, feature] <= threshold go left; NaN never satisfies
        the comparison, so missing values go right. NaN if no split.
    gain : float
        Impurity decrease (parent impurity minus weighted child impurity),
        0.0 if no split.

    Notes
    -----
    For every feature the column is sorted once (NaN last) and the class
    counts on the left of every cut are a cumulative sum of one-hot labels,
    so all n - 1 thresholds of all features are scored in one array
    expression instead of a Python loop. A cut is only valid between two
    different finite values (ties can never be separated) or between the
    last finite value and the missing values. Thresholds are midpoints
    computed as a/2 + b/2, which cannot overflow; if the midpoint rounds up
    to the larger value (adjacent floats), the smaller value is used, so
    the split always separates exactly the intended samples.

    Ties between equally good splits go to the earliest feature in
    `features`, then to the smallest threshold, so results are deterministic.

    Time: O(m n log n + m n k) for m features and k classes.
    Space: O(m n k).
    """
    n = X.shape[0]
    feats = np.arange(X.shape[1]) if features is None else np.asarray(features, dtype=np.int64)
    if n < 2 or feats.size == 0:
        return -1, np.nan, 0.0
    cols = X[:, feats]
    order = np.argsort(cols, axis=0, kind="stable")
    xs = np.take_along_axis(cols, order, axis=0)
    onehot = np.zeros((n, n_classes))
    onehot[np.arange(n), y] = 1.0
    # left[i, j] = class counts of the first i + 1 sorted samples of feature j
    left = np.cumsum(onehot[order], axis=0)[:-1]
    total = onehot.sum(axis=0)
    right = total - left
    n_left = np.arange(1, n, dtype=np.float64)[:, None]
    n_right = n - n_left
    child = (n_left * impurity(left, criterion) + n_right * impurity(right, criterion)) / n
    lo, hi = xs[:-1], xs[1:]
    lo_ok = ~np.isnan(lo)
    with np.errstate(invalid="ignore"):
        valid = lo_ok & (np.isnan(hi) | (lo < hi))
    if min_samples_leaf > 1:
        valid &= (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
    if not valid.any():
        return -1, np.nan, 0.0
    child = np.where(valid, child, np.inf)
    # feature-major argmin: ties go to the first feature, then the lowest cut
    flat = int(np.argmin(child.T))
    j, i = divmod(flat, n - 1)
    gain = max(float(impurity(total, criterion) - child[i, j]), 0.0)
    a, b = lo[i, j], hi[i, j]
    if np.isnan(b):
        threshold = a
    else:
        threshold = a / 2.0 + b / 2.0
        if not a <= threshold < b:
            threshold = a
    return int(feats[j]), float(threshold), gain

class _TreeArrays:
    """
    Flat-array storage of a fitted tree.

    Node i is a leaf when feature[i] == -1. Internal nodes send a sample to
    children_left[i] when x[feature[i]] <= threshold[i] and to
    children_right[i] otherwise. value[i] holds the class counts of the
    training samples that reached node i.

    Attributes
    ----------
    feature : np.ndarray of int64, shape (n_nodes,)
    threshold : np.ndarray of float64, shape (n_nodes,)
    children_left, children_right : np.ndarray of int64, shape (n_nodes,)
    value : np.ndarray of float64, shape (n_nodes, n_classes)
    impurity : np.ndarray of float64, shape (n_nodes,)
    n_node_samples : np.ndarray of int64, shape (n_nodes,)
    depth : np.ndarray of int64, shape (n_nodes,)
    """

    def __init__(self, feature, threshold, left, right, value, impurity_, n_samples, depth):
        """
        Pack Python lists built during growth into NumPy arrays.

        Parameters
        ----------
        feature, threshold, left, right, value, impurity_, n_samples, depth : list
            One entry per node, in creation order.
        """
        self.feature = np.asarray(feature, dtype=np.int64)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.children_left = np.asarray(left, dtype=np.int64)
        self.children_right = np.asarray(right, dtype=np.int64)
        self.value = np.asarray(value, dtype=np.float64)
        self.impurity = np.asarray(impurity_, dtype=np.float64)
        self.n_node_samples = np.asarray(n_samples, dtype=np.int64)
        self.depth = np.asarray(depth, dtype=np.int64)

    @property
    def node_count(self):
        """Number of nodes (internal + leaves)."""
        return int(self.feature.size)

    @property
    def max_depth(self):
        """Depth of the deepest node (the root has depth 0)."""
        return int(self.depth.max())

    @property
    def n_leaves(self):
        """Number of leaves."""
        return int(np.count_nonzero(self.feature < 0))

    @property
    def nbytes(self):
        """Memory used by the node arrays, in bytes."""
        return int(sum(a.nbytes for a in (self.feature, self.threshold, self.children_left,
                                          self.children_right, self.value, self.impurity,
                                          self.n_node_samples, self.depth)))

class DecisionTreeClassifier(Estimator):
    """
    Depth-limited decision tree classifier with buffered streaming retraining.

    Parameters
    ----------
    max_depth : int or None, default None
        Maximum depth of the tree (root = depth 0). None grows until the
        leaves are pure or another stopping rule applies.
    min_samples_split : int, default 2
        Minimum number of samples a node needs to be split.
    min_samples_leaf : int, default 1
        Minimum number of samples each child must keep.
    max_features : int, float, {"sqrt", "log2"} or None, default None
        Number of features drawn at random (without replacement) at each
        node: an int, a fraction of the features, sqrt(d), log2(d), or all
        features when None.
    criterion : {"gini", "entropy"}, default "gini"
        Impurity used to score splits.
    buffer_size : int, default 500
        Number of buffered samples that triggers a retrain in partial_fit.
    classes : array_like, optional
        All class labels the stream can contain. Fixes the width of
        predict_proba from the start; labels outside it raise ValueError.
        Without it, classes are learned from the data as they appear.
    min_impurity_decrease : float, default 0.0
        A node is split only if the impurity decrease is at least this.
    random_state : int or None, default None
        Seed for the feature sampling used when max_features is set.

    Attributes
    ----------
    classes_ : np.ndarray
        Sorted class labels seen (or given) so far.
    n_features_in_ : int or None
        Number of features, fixed by the first non-empty chunk.
    tree_ : _TreeArrays or None
        The most recently trained tree.
    n_retrains_ : int
        Number of times a tree has been trained.
    retrain_times_ : list of float
        Wall-clock seconds of every training run.
    last_train_size_ : int
        Number of samples used by the latest training run.
    n_samples_seen_ : int
        Samples passed to partial_fit (and fit) so far.
    retrained_ : bool
        True if the latest partial_fit call triggered a retrain.

    Notes
    -----
    Growth is depth-first with an explicit stack; the only Python loop is
    over nodes. Split search is fully vectorised (see `best_split`), and
    prediction routes all samples together one tree level at a time, so its
    loop runs at most `max_depth` times regardless of the number of samples.

    Missing values (NaN) are allowed in X and always go to the right child.
    Infinity is rejected. Zero-variance (constant) features can never be
    split on, and a node whose samples all share one class becomes a leaf.
    The predicted class of a leaf is the majority class; ties go to the
    smallest label.

    Because the buffer is cleared after every retrain, each tree is trained
    on the most recent `buffer_size` (or more) samples only. This makes the
    model adapt to concept drift, at the cost of forgetting older data.

    Examples
    --------
    >>> tree = DecisionTreeClassifier(max_depth=5, buffer_size=500)  # doctest: +SKIP
    >>> for X_chunk, y_chunk in stream:                               # doctest: +SKIP
    ...     tree.partial_fit(X_chunk, y_chunk)
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, criterion="gini", buffer_size=500, classes=None,
                 min_impurity_decrease=0.0, random_state=None):
        """
        Validate the hyperparameters and create an untrained tree.

        Raises
        ------
        TypeError
            If an integer hyperparameter is not an integer.
        ValueError
            If a hyperparameter is out of range or `criterion` is unknown.
        """
        self.max_depth = _check_int(max_depth, "max_depth", 1, allow_none=True)
        self.min_samples_split = _check_int(min_samples_split, "min_samples_split", 2)
        self.min_samples_leaf = _check_int(min_samples_leaf, "min_samples_leaf", 1)
        self.buffer_size = _check_int(buffer_size, "buffer_size", 1)
        if criterion not in _CRITERIA:
            raise ValueError(f"criterion must be one of {_CRITERIA}, got {criterion!r}")
        self.criterion = criterion
        self.max_features = self._validate_max_features(max_features)
        if isinstance(min_impurity_decrease, (bool, np.bool_)) or not np.isscalar(
                min_impurity_decrease) or not min_impurity_decrease >= 0:
            raise ValueError(
                f"min_impurity_decrease must be a number >= 0, got {min_impurity_decrease!r}"
            )
        self.min_impurity_decrease = float(min_impurity_decrease)
        if random_state is not None:
            _check_int(random_state, "random_state", 0)
        self.random_state = random_state
        self.classes = None if classes is None else self._validate_classes(classes)
        self.reset()

    @staticmethod
    def _validate_max_features(max_features):
        """
        Check that `max_features` is None, "sqrt", "log2", an int >= 1 or a
        float in (0, 1].

        Returns
        -------
        The value unchanged.

        Raises
        ------
        TypeError, ValueError
            If the value has the wrong type or range.
        """
        if max_features is None or max_features in _MAX_FEATURES_STRINGS:
            return max_features
        if isinstance(max_features, str):
            raise ValueError(
                f"max_features must be an int, a float, None, 'sqrt' or 'log2', got {max_features!r}"
            )
        if isinstance(max_features, (bool, np.bool_)):
            raise TypeError("max_features must not be a bool")
        if isinstance(max_features, (int, np.integer)):
            return _check_int(max_features, "max_features", 1)
        if isinstance(max_features, (float, np.floating)):
            if not 0.0 < max_features <= 1.0:
                raise ValueError(f"a float max_features must be in (0, 1], got {max_features}")
            return float(max_features)
        raise TypeError(f"max_features has an unsupported type {type(max_features).__name__}")

    @staticmethod
    def _validate_classes(classes):
        """
        Turn `classes` into a sorted array of unique labels.

        Raises
        ------
        ValueError
            If `classes` is empty or contains duplicates.
        """
        arr = np.asarray(classes)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("classes must be a non-empty 1-D sequence of labels")
        uniq = np.unique(arr)
        if uniq.size != arr.size:
            raise ValueError("classes must not contain duplicates")
        return uniq

    def reset(self):
        """
        Forget the trained tree, the buffer and all counters.

        Returns
        -------
        DecisionTreeClassifier
            The same object (`self`).
        """
        self.classes_ = None if self.classes is None else self.classes.copy()
        self.n_features_in_ = None
        self.tree_ = None
        self._tree_classes = None
        self._feature_gain = None
        self._buffer_X = []
        self._buffer_y = []
        self._buffer_count = 0
        self.n_retrains_ = 0
        self.retrain_times_ = []
        self.last_train_size_ = 0
        self.n_samples_seen_ = 0
        self.retrained_ = False
        return self

    @property
    def buffer_count_(self):
        """Number of samples waiting in the buffer for the next retrain."""
        return self._buffer_count

    @property
    def is_fitted_(self):
        """True once at least one tree has been trained."""
        return self.tree_ is not None

    @property
    def n_classes_(self):
        """Number of classes known so far (0 before any data)."""
        return 0 if self.classes_ is None else int(self.classes_.size)

    @property
    def nbytes(self):
        """Memory held by the tree arrays and the buffer, in bytes."""
        tree = 0 if self.tree_ is None else self.tree_.nbytes
        buf = sum(a.nbytes for a in self._buffer_X) + sum(a.nbytes for a in self._buffer_y)
        return int(tree + buf)

    def _update_classes(self, y):
        """
        Merge the labels of `y` into `classes_`.

        Raises
        ------
        ValueError
            If `classes` was fixed and `y` holds a label outside it.
        """
        if y.size == 0:
            return
        seen = np.unique(y)
        if self.classes is not None:
            unknown = seen[~np.isin(seen, self.classes_)]
            if unknown.size:
                raise ValueError(
                    f"y contains labels {unknown[:5].tolist()} that are not in classes="
                    f"{self.classes_.tolist()}"
                )
            return
        self.classes_ = seen if self.classes_ is None else np.union1d(self.classes_, seen)

    def _n_features_to_draw(self, d):
        """Resolve `max_features` to a number of columns for d features."""
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d))) if d > 1 else 1
        if isinstance(mf, float):
            return max(1, int(mf * d))
        return min(mf, d)

    def _grow(self, X, y):
        """
        Train a new tree on (X, y) and replace the current one.

        Parameters
        ----------
        X : np.ndarray of float, shape (n, d)
            Validated training features.
        y : np.ndarray, shape (n,)
            Labels; every label must already be in `classes_`.

        Notes
        -----
        Depth-first growth with an explicit stack, so deep trees cannot hit
        Python's recursion limit. Time: O(nodes * m n log n) in the worst
        case. Space: O(n m k) for the split search of the largest node.
        """
        start = time.perf_counter()
        classes = self.classes_
        codes = np.searchsorted(classes, y)
        k = classes.size
        n, d = X.shape
        n_draw = self._n_features_to_draw(d)
        rng = np.random.default_rng(self.random_state)
        max_depth = np.inf if self.max_depth is None else self.max_depth

        feature, threshold, left, right, value, imp, n_samples, depth = ([] for _ in range(8))
        gain_per_feature = np.zeros(d)

        def new_node(idx, node_depth):
            counts = np.bincount(codes[idx], minlength=k).astype(np.float64)
            feature.append(-1)
            threshold.append(np.nan)
            left.append(-1)
            right.append(-1)
            value.append(counts)
            imp.append(float(impurity(counts, self.criterion)))
            n_samples.append(idx.size)
            depth.append(node_depth)
            return len(feature) - 1

        stack = [(new_node(np.arange(n), 0), np.arange(n))]
        while stack:
            node, idx = stack.pop()
            node_depth = depth[node]
            if (node_depth >= max_depth or idx.size < self.min_samples_split
                    or idx.size < 2 * self.min_samples_leaf or imp[node] <= 0.0):
                continue
            if n_draw < d:
                feats = np.sort(rng.choice(d, size=n_draw, replace=False))
            else:
                feats = None
            f, thr, gain = best_split(X[idx], codes[idx], k, self.criterion, feats,
                                      self.min_samples_leaf)
            if f < 0 or gain < self.min_impurity_decrease:
                continue
            go_left = X[idx, f] <= thr
            left_idx, right_idx = idx[go_left], idx[~go_left]
            feature[node], threshold[node] = f, thr
            gain_per_feature[f] += idx.size * gain
            left[node] = new_node(left_idx, node_depth + 1)
            right[node] = new_node(right_idx, node_depth + 1)
            # push right first so the left subtree is grown first
            stack.append((right[node], right_idx))
            stack.append((left[node], left_idx))

        self.tree_ = _TreeArrays(feature, threshold, left, right, value, imp, n_samples, depth)
        self._tree_classes = classes.copy()
        self._feature_gain = gain_per_feature
        self.n_retrains_ += 1
        self.last_train_size_ = n
        self.retrain_times_.append(time.perf_counter() - start)

    def fit(self, X, y):
        """
        Train a tree from scratch on (X, y), discarding any buffered data.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            Training features; NaN allowed, infinity rejected.
        y : array_like, shape (n_samples,)
            Class labels.

        Returns
        -------
        DecisionTreeClassifier
            The same object (`self`).

        Raises
        ------
        ValueError
            On invalid shapes or values, an empty X, or labels outside a
            fixed `classes`.
        """
        self.reset()
        X = _check_X(X)
        y = _check_y(y, X.shape[0])
        if X.shape[0] == 0:
            raise ValueError("cannot fit a tree on 0 samples")
        self._update_classes(y)
        self.n_features_in_ = X.shape[1]
        self.n_samples_seen_ = X.shape[0]
        self._grow(X, y)
        return self

    def partial_fit(self, X, y, classes=None):
        """
        Add a chunk to the buffer and retrain once the buffer is full.

        Parameters
        ----------
        X : array_like, shape (n_chunk, n_features)
            Chunk of features. May have 0 rows (then nothing changes).
        y : array_like, shape (n_chunk,)
            Labels of the chunk.
        classes : array_like, optional
            All labels of the stream; only allowed if no data has been seen
            yet or if it equals the classes already fixed.

        Returns
        -------
        DecisionTreeClassifier
            The same object (`self`).

        Raises
        ------
        ValueError
            On invalid shapes or values, a feature count that differs from
            earlier chunks, or labels outside a fixed `classes`.

        Notes
        -----
        After the call `retrained_` tells whether a retrain happened. The
        chunk is copied into the buffer, so later changes to the caller's
        arrays do not affect training. A chunk larger than `buffer_size`
        triggers one retrain on the whole buffer.
        """
        if classes is not None:
            fixed = self._validate_classes(classes)
            if self.classes is None:
                if self.n_samples_seen_ > 0:
                    raise ValueError("classes can only be given before any data is seen")
                self.classes = fixed
                self.classes_ = fixed.copy()
            elif not np.array_equal(fixed, self.classes):
                raise ValueError("classes differs from the classes given earlier")
        X = _check_X(X, self.n_features_in_)
        y = _check_y(y, X.shape[0])
        self.retrained_ = False
        if X.shape[0] == 0:
            return self
        self._update_classes(y)
        if self.n_features_in_ is None:
            self.n_features_in_ = X.shape[1]
        self._buffer_X.append(X.copy())
        self._buffer_y.append(y.copy())
        self._buffer_count += X.shape[0]
        self.n_samples_seen_ += X.shape[0]
        if self._buffer_count >= self.buffer_size:
            self._retrain_from_buffer()
        return self

    update = partial_fit

    def _retrain_from_buffer(self):
        """Train on everything in the buffer, then clear the buffer."""
        X = np.concatenate(self._buffer_X, axis=0)
        y = np.concatenate(self._buffer_y, axis=0)
        self._buffer_X, self._buffer_y, self._buffer_count = [], [], 0
        self._grow(X, y)
        self.retrained_ = True

    def flush(self):
        """
        Retrain on the samples left in the buffer, even if it is not full.

        Returns
        -------
        DecisionTreeClassifier
            The same object (`self`).

        Notes
        -----
        Useful at the end of a stream. Does nothing if the buffer is empty.
        A small leftover buffer gives a weaker tree than the previous one,
        so call it only when the newest data matters most.
        """
        self.retrained_ = False
        if self._buffer_count > 0:
            self._retrain_from_buffer()
        return self

    def _check_ready(self, X):
        """
        Validate X for prediction.

        Raises
        ------
        RuntimeError
            If no tree has been trained yet.
        ValueError
            If X is invalid or has the wrong number of features.
        """
        if self.tree_ is None:
            raise RuntimeError(
                f"DecisionTreeClassifier has no trained tree yet ({self._buffer_count} of "
                f"{self.buffer_size} samples buffered); call fit, keep calling partial_fit, "
                "or call flush()"
            )
        return _check_X(X, self.n_features_in_)

    def apply(self, X):
        """
        Index of the leaf that every sample ends in.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of int64, shape (n_samples,)

        Raises
        ------
        RuntimeError, ValueError
            As for `_check_ready`.

        Notes
        -----
        All samples move down together, one tree level per iteration, so the
        loop runs at most max_depth times and never over samples.
        Time: O(n * depth). Space: O(n).
        """
        X = self._check_ready(X)
        t = self.tree_
        node = np.zeros(X.shape[0], dtype=np.int64)
        for _ in range(t.max_depth):
            f = t.feature[node]
            rows = np.flatnonzero(f >= 0)
            if rows.size == 0:
                break
            current = node[rows]
            # NaN <= threshold is False, so missing values go right
            go_left = X[rows, f[rows]] <= t.threshold[current]
            node[rows] = np.where(go_left, t.children_left[current], t.children_right[current])
        return node

    def predict_proba(self, X):
        """
        Class probabilities from the leaf class frequencies.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of float, shape (n_samples, n_classes_)
            Columns follow `classes_`. A class first seen after the latest
            retrain gets probability 0 until the next retrain.

        Raises
        ------
        RuntimeError, ValueError
            As for `apply`.
        """
        leaves = self.apply(X)
        counts = self.tree_.value[leaves]
        proba = counts / counts.sum(axis=1, keepdims=True)
        if self._tree_classes.size == self.classes_.size:
            return proba
        out = np.zeros((proba.shape[0], self.classes_.size))
        out[:, np.searchsorted(self.classes_, self._tree_classes)] = proba
        return out

    def predict(self, X):
        """
        Predict the majority class of the leaf each sample falls in.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples,)
            Labels from `classes_`. Ties between classes go to the smallest
            label.

        Raises
        ------
        RuntimeError
            If no tree has been trained yet.
        ValueError
            If X is invalid or has the wrong number of features.
        """
        leaves = self.apply(X)
        counts = self.tree_.value[leaves]
        return self._tree_classes[np.argmax(counts, axis=1)]

    def score(self, X, y):
        """
        Accuracy of `predict(X)` against `y`.

        Returns
        -------
        float
            Fraction of correct predictions.
        """
        return accuracy(y, self.predict(X))

    @property
    def feature_importances_(self):
        """
        Total impurity decrease contributed by each feature, normalised to
        sum to 1 (all zeros if the tree is a single leaf).

        Returns
        -------
        np.ndarray of float, shape (n_features_in_,)

        Raises
        ------
        RuntimeError
            If no tree has been trained yet.
        """
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier has no trained tree yet")
        total = self._feature_gain.sum()
        if total <= 0:
            return np.zeros_like(self._feature_gain)
        return self._feature_gain / total

    def get_depth(self):
        """Depth of the trained tree (0 for a single leaf)."""
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier has no trained tree yet")
        return self.tree_.max_depth

    def get_n_leaves(self):
        """Number of leaves of the trained tree."""
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier has no trained tree yet")
        return self.tree_.n_leaves

    def export_text(self, feature_names=None, decimals=3):
        """
        Human-readable text drawing of the tree.

        Parameters
        ----------
        feature_names : sequence of str, optional
            One name per feature (default "x0", "x1", ...).
        decimals : int, default 3
            Decimals used for thresholds.

        Returns
        -------
        str
            One line per node, indented by depth.

        Raises
        ------
        RuntimeError
            If no tree has been trained yet.
        ValueError
            If `feature_names` has the wrong length.
        """
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier has no trained tree yet")
        names = [f"x{i}" for i in range(self.n_features_in_)] if feature_names is None \
            else list(feature_names)
        if len(names) != self.n_features_in_:
            raise ValueError(
                f"feature_names has {len(names)} entries, expected {self.n_features_in_}"
            )
        t = self.tree_
        lines = []
        stack = [(0, None)]
        while stack:
            node, header = stack.pop()
            if header is not None:
                lines.append(header)
            indent = "|   " * int(t.depth[node])
            if t.feature[node] < 0:
                label = self._tree_classes[int(np.argmax(t.value[node]))]
                lines.append(f"{indent}|--- class: {label} (n={t.n_node_samples[node]})")
                continue
            name, thr = names[t.feature[node]], round(float(t.threshold[node]), decimals)
            stack.append((int(t.children_right[node]), f"{indent}|--- {name} >  {thr}"))
            stack.append((int(t.children_left[node]), f"{indent}|--- {name} <= {thr}"))
        return "\n".join(lines)