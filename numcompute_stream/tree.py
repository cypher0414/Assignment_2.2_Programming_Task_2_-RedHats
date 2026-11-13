import time
import numpy as np
from .metrics import accuracy
from .pipeline import Estimator
from .utils import as_float_array

__all__ = ["DecisionTreeClassifier", "impurity", "best_split"]
_CRITERIA = ("gini", "entropy")
_MAX_FEATURES_STRINGS = ("sqrt", "log2")

def _check_int(value, name, minimum, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)

def _check_X(X, n_features=None, name="X"):
    X = as_float_array(X, name, ndim=2, allow_inf=False).astype(np.float64, copy=False)
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(
            f"{name} has {X.shape[1]} features, but the tree expects {n_features}"
        )
    return X

def _check_y(y, n_samples):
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
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}, got {criterion!r}")
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    if criterion == "gini":
        out = 1.0 - np.sum(p * p, axis=-1)
    else:
        logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
        out = -np.sum(p * logp, axis=-1)
    out = np.where(total[..., 0] > 0, out, 0.0)
    return np.maximum(out, 0.0)

def best_split(X, y, n_classes, criterion="gini", features=None, min_samples_leaf=1):
    n = X.shape[0]
    feats = np.arange(X.shape[1]) if features is None else np.asarray(features, dtype=np.int64)
    if n < 2 or feats.size == 0:
        return -1, np.nan, 0.0
    cols = X[:, feats]
    order = np.argsort(cols, axis=0, kind="stable")
    xs = np.take_along_axis(cols, order, axis=0)
    onehot = np.zeros((n, n_classes))
    onehot[np.arange(n), y] = 1.0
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
    def __init__(self, feature, threshold, left, right, value, impurity_, n_samples, depth):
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
        return int(self.feature.size)

    @property
    def max_depth(self):
        return int(self.depth.max())

    @property
    def n_leaves(self):
        return int(np.count_nonzero(self.feature < 0))

    @property
    def nbytes(self):
        return int(sum(a.nbytes for a in (self.feature, self.threshold, self.children_left,
                                          self.children_right, self.value, self.impurity,
                                          self.n_node_samples, self.depth)))

class DecisionTreeClassifier(Estimator):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, criterion="gini", buffer_size=500, classes=None,
                 min_impurity_decrease=0.0, random_state=None):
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
        arr = np.asarray(classes)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("classes must be a non-empty 1-D sequence of labels")
        uniq = np.unique(arr)
        if uniq.size != arr.size:
            raise ValueError("classes must not contain duplicates")
        return uniq

    def reset(self):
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
        return self._buffer_count

    @property
    def is_fitted_(self):
        return self.tree_ is not None

    @property
    def n_classes_(self):
        return 0 if self.classes_ is None else int(self.classes_.size)

    @property
    def nbytes(self):
        tree = 0 if self.tree_ is None else self.tree_.nbytes
        buf = sum(a.nbytes for a in self._buffer_X) + sum(a.nbytes for a in self._buffer_y)
        return int(tree + buf)

    def _update_classes(self, y):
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
            stack.append((right[node], right_idx))
            stack.append((left[node], left_idx))

        self.tree_ = _TreeArrays(feature, threshold, left, right, value, imp, n_samples, depth)
        self._tree_classes = classes.copy()
        self._feature_gain = gain_per_feature
        self.n_retrains_ += 1
        self.last_train_size_ = n
        self.retrain_times_.append(time.perf_counter() - start)

    def fit(self, X, y):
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
        X = np.concatenate(self._buffer_X, axis=0)
        y = np.concatenate(self._buffer_y, axis=0)
        self._buffer_X, self._buffer_y, self._buffer_count = [], [], 0
        self._grow(X, y)
        self.retrained_ = True

    def flush(self):
        self.retrained_ = False
        if self._buffer_count > 0:
            self._retrain_from_buffer()
        return self

    def _check_ready(self, X):
        if self.tree_ is None:
            raise RuntimeError(
                f"DecisionTreeClassifier has no trained tree yet ({self._buffer_count} of "
                f"{self.buffer_size} samples buffered); call fit, keep calling partial_fit, "
                "or call flush()"
            )
        return _check_X(X, self.n_features_in_)

    def apply(self, X):
        X = self._check_ready(X)
        t = self.tree_
        node = np.zeros(X.shape[0], dtype=np.int64)
        for _ in range(t.max_depth):
            f = t.feature[node]
            rows = np.flatnonzero(f >= 0)
            if rows.size == 0:
                break
            current = node[rows]
            go_left = X[rows, f[rows]] <= t.threshold[current]
            node[rows] = np.where(go_left, t.children_left[current], t.children_right[current])
        return node

    def predict_proba(self, X):
        leaves = self.apply(X)
        counts = self.tree_.value[leaves]
        proba = counts / counts.sum(axis=1, keepdims=True)
        if self._tree_classes.size == self.classes_.size:
            return proba
        out = np.zeros((proba.shape[0], self.classes_.size))
        out[:, np.searchsorted(self.classes_, self._tree_classes)] = proba
        return out

    def predict(self, X):
        leaves = self.apply(X)
        counts = self.tree_.value[leaves]
        return self._tree_classes[np.argmax(counts, axis=1)]

    def score(self, X, y):
        return accuracy(y, self.predict(X))

    @property
    def feature_importances_(self):
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier has no trained tree yet")
        total = self._feature_gain.sum()
        if total <= 0:
            return np.zeros_like(self._feature_gain)
        return self._feature_gain / total

    def get_depth(self):
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier has no trained tree yet")
        return self.tree_.max_depth

    def get_n_leaves(self):
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier has no trained tree yet")
        return self.tree_.n_leaves

    def export_text(self, feature_names=None, decimals=3):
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