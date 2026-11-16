"""
stream_baselines.py
Pure-Python (loop-based) reference implementations of the streaming
components, used only by bench_stream.py to measure the speed-up of the
vectorised versions. Each one returns exactly what its NumCompute-Stream
counterpart returns, so the benchmark can check that both agree.
"""

import bisect
import math


def _impurity(counts, total, criterion):
    """Gini or entropy of one list of class counts, with Python loops."""
    if total == 0:
        return 0.0
    if criterion == "gini":
        acc = 0.0
        for c in counts:
            p = c / total
            acc += p * p
        return 1.0 - acc
    acc = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            acc -= p * math.log2(p)
    return acc


def loop_best_split(X, y, n_classes, criterion="gini"):
    """
    Best split of one node by scanning every feature and every cut in Python.

    Parameters
    ----------
    X : list of list of float, shape (n, d)
        Feature rows without missing values.
    y : list of int, shape (n,)
        Class codes in [0, n_classes).
    n_classes : int
    criterion : {"gini", "entropy"}

    Returns
    -------
    (int, float, float)
        Feature, threshold and impurity decrease, with the same tie-breaking
        as `tree.best_split` (first feature, then lowest threshold); (-1,
        nan, 0.0) if no split is possible.
    """
    n = len(y)
    d = len(X[0]) if n else 0
    total = [0] * n_classes
    for label in y:
        total[label] += 1
    parent = _impurity(total, n, criterion)
    best_score, best = math.inf, (-1, math.nan, 0.0)
    for j in range(d):
        order = sorted(range(n), key=lambda i: X[i][j])
        left = [0] * n_classes
        for pos in range(n - 1):
            left[y[order[pos]]] += 1
            a, b = X[order[pos]][j], X[order[pos + 1]][j]
            if not a < b:
                continue
            n_left = pos + 1
            right = [t - l for t, l in zip(total, left)]
            score = (n_left * _impurity(left, n_left, criterion)
                     + (n - n_left) * _impurity(right, n - n_left, criterion)) / n
            if score < best_score:
                thr = a / 2.0 + b / 2.0
                if not a <= thr < b:
                    thr = a
                best_score, best = score, (j, thr, max(parent - score, 0.0))
    return best


def loop_predict(tree, rows):
    """
    Predict by walking every row down a fitted tree, one row at a time.

    Parameters
    ----------
    tree : DecisionTreeClassifier
        A fitted tree.
    rows : list of list of float

    Returns
    -------
    list
        Predicted labels.
    """
    t = tree.tree_
    feature, threshold = t.feature.tolist(), t.threshold.tolist()
    left, right = t.children_left.tolist(), t.children_right.tolist()
    winners = [tree._tree_classes[int(v.argmax())] for v in t.value]
    out = []
    for row in rows:
        node = 0
        while feature[node] >= 0:
            node = left[node] if row[feature[node]] <= threshold[node] else right[node]
        out.append(winners[node])
    return out


def loop_confusion_stream(chunks):
    """
    Accumulate a confusion matrix over chunks with a dict of counters.

    Parameters
    ----------
    chunks : list of (list, list)
        (y_true, y_pred) per chunk.

    Returns
    -------
    list of list of int
        Matrix with rows/columns in sorted label order.
    """
    counts, labels = {}, set()
    for y_true, y_pred in chunks:
        for t, p in zip(y_true, y_pred):
            counts[(t, p)] = counts.get((t, p), 0) + 1
            labels.add(t)
            labels.add(p)
    order = sorted(labels)
    return [[counts.get((t, p), 0) for p in order] for t in order]


def loop_histogram_stream(chunks, bins, lo, hi):
    """
    Fixed-range streaming histogram, one value at a time with bisect.

    Parameters
    ----------
    chunks : list of list of float
    bins : int
    lo, hi : float
        Range; values outside it are not counted.

    Returns
    -------
    list of int
        Count per bin (the last bin includes `hi`).
    """
    width = (hi - lo) / bins
    edges = [lo + width * i for i in range(bins + 1)]
    counts = [0] * bins
    for chunk in chunks:
        for v in chunk:
            if lo <= v <= hi:
                counts[min(bisect.bisect_right(edges, v) - 1, bins - 1)] += 1
    return counts
