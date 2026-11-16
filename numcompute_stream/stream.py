"""
stream.py
Streaming training loop: StreamTrainer manages a model (or a Pipeline),
feeds it chunk by chunk, and logs per-chunk metrics, timings, memory
footprint and cumulative accuracy. Helpers turn arrays or a CSV file into
a stream of (X_chunk, y_chunk) pairs.
"""

import csv
import time
from collections import deque

import numpy as np

from .io import iter_csv
from .metrics import StreamingAccuracy, StreamingConfusionMatrix
from .utils import iter_batches

__all__ = ["StreamTrainer", "iter_chunks", "stream_csv", "model_nbytes"]


def iter_chunks(X, y, chunk_size):
    """
    Split arrays into consecutive chunks to simulate a stream.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
    y : array_like, shape (n_samples,)
    chunk_size : int
        Rows per chunk (>= 1); the last chunk may be smaller.

    Yields
    ------
    (np.ndarray, np.ndarray)
        X_chunk of shape (<= chunk_size, n_features) and y_chunk.

    Raises
    ------
    ValueError, TypeError
        As for `utils.iter_batches` (length mismatch, bad chunk_size).
    """
    yield from iter_batches(X, y, batch_size=chunk_size)


def stream_csv(path, chunk_size=500, label_col=-1, header=True, delimiter=","):
    """
    Stream (X_chunk, y_chunk) pairs from a numeric CSV file with `io.iter_csv`,
    so the file is never fully loaded into memory.

    Parameters
    ----------
    path : str or path-like
        CSV file whose columns are all numeric (blank, NA, ? and similar
        markers become NaN).
    chunk_size : int, default 500
        Lines read per chunk.
    label_col : int, default -1
        Column holding the class label.
    header : bool, default True
        Whether the first line holds column names.
    delimiter : str, default ","

    Yields
    ------
    (np.ndarray, np.ndarray)
        Features of shape (n, n_cols - 1) and labels of shape (n,). Labels
        that are whole numbers are returned as int64. Rows with a missing
        label are dropped, because they cannot be used for training or
        scoring.

    Raises
    ------
    FileNotFoundError, ValueError, TypeError
        As for `io.iter_csv`, or if `label_col` is out of range.
    """
    for item in iter_csv(path, chunk_size=chunk_size, delimiter=delimiter, header=header):
        chunk = item[0] if header else item
        n_cols = chunk.shape[1]
        if not -n_cols <= label_col < n_cols:
            raise ValueError(f"label_col {label_col} is out of range for {n_cols} columns")
        y = chunk[:, label_col]
        X = np.delete(chunk, label_col % n_cols, axis=1)
        keep = ~np.isnan(y)
        X, y = X[keep], y[keep]
        if y.size and np.all(y == np.round(y)):
            y = y.astype(np.int64)
        yield X, y


def model_nbytes(obj, _seen=None):
    """
    Memory held in NumPy arrays by a model, a pipeline or any nested object.

    Parameters
    ----------
    obj : object
        Model, pipeline, transformer, list, dict, ...

    Returns
    -------
    int
        Total `nbytes` of every array reachable through attributes, lists,
        tuples, dicts and deques. Each array is counted once.

    Notes
    -----
    A deterministic footprint of the learned state (tree arrays, buffered
    chunks, running statistics) rather than the process size, so it is
    comparable between runs and machines.
    """
    seen = set() if _seen is None else _seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(model_nbytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, deque)):
        return sum(model_nbytes(v, seen) for v in obj)
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return sum(model_nbytes(v, seen) for v in vars(obj).values())
    return 0


class StreamTrainer:
    """
    Train and evaluate a streaming model chunk by chunk, and log every chunk.

    Parameters
    ----------
    model : object
        Anything with partial_fit(X, y) and predict(X), for example a
        `DecisionTreeClassifier` or a `Pipeline` ending in one.
    window : int, default 5
        Number of recent chunks used for the rolling accuracy.
    name : str, optional
        Label used in log lines and plots (default: the model class name).
    verbose : bool, default False
        Print one log line per chunk (every `log_every` chunks).
    log_every : int, default 1
        When verbose, print every n-th chunk (chunks n-1, 2n-1, ...).
    track_memory : bool, default True
        Record the model's memory footprint after every chunk (see
        `model_nbytes`).

    Attributes
    ----------
    history : list of dict
        One entry per chunk processed by `step`, with keys 'chunk',
        'n_samples', 'samples_seen', 'chunk_accuracy', 'chunk_error',
        'cumulative_accuracy', 'rolling_accuracy', 'retrained',
        'n_retrains', 'buffer_fill', 'fit_time_s', 'predict_time_s' and
        'memory_bytes'.
    confusion : StreamingConfusionMatrix
        Confusion matrix accumulated over every scored chunk.
    last_y_true_, last_y_pred_ : np.ndarray or None
        Labels and predictions of the most recently scored chunk.

    Notes
    -----
    `step` uses prequential (test-then-train) evaluation: each chunk is
    first predicted with the current model and only then used for
    training, so every accuracy is measured on data the model has not
    trained on. While a buffered tree has not been trained yet, the chunk
    accuracy is NaN and the chunk does not count towards the cumulative
    accuracy.
    """

    def __init__(self, model, window=5, name=None, verbose=False, log_every=1,
                 track_memory=True):
        """
        Wrap a model.

        Raises
        ------
        TypeError
            If `model` has no partial_fit or predict method, or `window` /
            `log_every` is not an integer.
        ValueError
            If `window` or `log_every` is < 1.
        """
        for method in ("partial_fit", "predict"):
            if not callable(getattr(model, method, None)):
                raise TypeError(f"model must have a {method} method, got {type(model).__name__}")
        for value, label in ((window, "window"), (log_every, "log_every")):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{label} must be an integer, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{label} must be >= 1, got {value}")
        self.model = model
        self.window = int(window)
        self.name = type(self._final_estimator()).__name__ if name is None else str(name)
        self.verbose = bool(verbose)
        self.log_every = int(log_every)
        self.track_memory = bool(track_memory)
        self.reset_log()

    def reset_log(self):
        """
        Clear the history and every running metric (the model is untouched).

        Returns
        -------
        StreamTrainer
            The same object (`self`).
        """
        self.history = []
        self._cumulative = StreamingAccuracy()
        self._rolling = StreamingAccuracy(window=self.window)
        self.confusion = StreamingConfusionMatrix()
        self.samples_seen_ = 0
        self.last_y_true_ = None
        self.last_y_pred_ = None
        return self

    def _final_estimator(self):
        """The model itself, or the last step of a Pipeline."""
        steps = getattr(self.model, "steps", None)
        return steps[-1][1] if steps else self.model

    def is_ready(self):
        """
        Whether the model can predict yet.

        Returns
        -------
        bool
            Uses the model's `is_ready` or `is_fitted_` flag when it has
            one; otherwise assumes it can.
        """
        flag = getattr(self.model, "is_ready", None)
        if flag is not None:
            return bool(flag)
        return bool(getattr(self._final_estimator(), "is_fitted_", True))

    def score_chunk(self, X, y):
        """
        Predict one chunk with the current model and update the metrics.

        Parameters
        ----------
        X : array_like, shape (n, n_features)
        y : array_like, shape (n,)

        Returns
        -------
        dict
            'chunk_accuracy' (NaN if the model cannot predict yet),
            'cumulative_accuracy', 'rolling_accuracy' and 'predict_time_s'.

        Raises
        ------
        ValueError
            If X and y do not match, or as raised by the model.
        """
        y = np.asarray(y)
        if np.shape(X)[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have the same number of samples, got {np.shape(X)[0]} and {y.shape[0]}"
            )
        chunk_acc, elapsed = float("nan"), 0.0
        if y.size and self.is_ready():
            start = time.perf_counter()
            y_pred = np.asarray(self.model.predict(X))
            elapsed = time.perf_counter() - start
            chunk_acc = float(np.mean(y_pred == y))
            self._cumulative.update(y, y_pred)
            self._rolling.update(y, y_pred)
            self.confusion.update(y, y_pred)
            self.last_y_true_, self.last_y_pred_ = y, y_pred
        return {
            "chunk_accuracy": chunk_acc,
            "cumulative_accuracy": self._cumulative.result(),
            "rolling_accuracy": self._rolling.result(),
            "predict_time_s": elapsed,
        }

    def fit_chunk(self, X, y):
        """
        Train the model on one chunk with partial_fit.

        Parameters
        ----------
        X : array_like, shape (n, n_features)
        y : array_like, shape (n,)

        Returns
        -------
        dict
            'fit_time_s', 'retrained' (whether a buffered tree retrained),
            'n_retrains' and 'buffer_fill' (buffered samples / buffer_size,
            NaN for models without a buffer).
        """
        est = self._final_estimator()
        before = getattr(est, "n_retrains_", None)
        start = time.perf_counter()
        self.model.partial_fit(X, y)
        elapsed = time.perf_counter() - start
        self.samples_seen_ += int(np.shape(X)[0])
        after = getattr(est, "n_retrains_", None)
        retrained = bool(getattr(est, "retrained_", before is not None and after != before))
        size = getattr(est, "buffer_size", None)
        fill = getattr(est, "buffer_count_", None)
        return {
            "fit_time_s": elapsed,
            "retrained": retrained,
            "n_retrains": after if after is not None else -1,
            "buffer_fill": fill / size if size and fill is not None else float("nan"),
        }

    def step(self, X, y):
        """
        Process one chunk prequentially: score it, then train on it, then log.

        Parameters
        ----------
        X : array_like, shape (n, n_features)
        y : array_like, shape (n,)

        Returns
        -------
        dict
            The log entry appended to `history`.
        """
        scored = self.score_chunk(X, y)
        fitted = self.fit_chunk(X, y)
        entry = {
            "chunk": len(self.history),
            "n_samples": int(np.shape(X)[0]),
            "samples_seen": self.samples_seen_,
            **scored,
            "chunk_error": 1.0 - scored["chunk_accuracy"],
            **fitted,
            "memory_bytes": model_nbytes(self.model) if self.track_memory else -1,
        }
        self.history.append(entry)
        if self.verbose and (entry["chunk"] + 1) % self.log_every == 0:
            print(self.format_entry(entry))
        return entry

    def run(self, stream, max_chunks=None):
        """
        Process a whole stream with `step`.

        Parameters
        ----------
        stream : iterable of (X_chunk, y_chunk)
            For example `iter_chunks(X, y, 500)` or `stream_csv(path)`.
        max_chunks : int, optional
            Stop after this many chunks.

        Returns
        -------
        StreamTrainer
            The same object (`self`), so `run(...).summary()` works.
        """
        for i, (X, y) in enumerate(stream):
            if max_chunks is not None and i >= max_chunks:
                break
            self.step(X, y)
        return self

    def format_entry(self, entry):
        """
        One human-readable log line for a history entry.

        Returns
        -------
        str
        """
        def pct(v):
            return "   -  " if np.isnan(v) else f"{100 * v:5.1f}%"

        flag = "RETRAIN" if entry["retrained"] else "       "
        return (f"[{self.name}] chunk {entry['chunk']:4d} | n={entry['n_samples']:5d} "
                f"| acc {pct(entry['chunk_accuracy'])} | cum {pct(entry['cumulative_accuracy'])} "
                f"| roll {pct(entry['rolling_accuracy'])} | {flag} | fit {1e3 * entry['fit_time_s']:7.2f} ms "
                f"| mem {entry['memory_bytes'] / 1024:8.1f} KiB")

    def get(self, key):
        """
        One logged quantity for every chunk.

        Parameters
        ----------
        key : str
            A history key such as 'cumulative_accuracy'.

        Returns
        -------
        np.ndarray, shape (n_chunks,)

        Raises
        ------
        KeyError
            If `key` is not a logged quantity.
        """
        if self.history and key not in self.history[0]:
            raise KeyError(f"unknown key {key!r}; available: {list(self.history[0])}")
        return np.array([entry[key] for entry in self.history])

    def retrain_chunks(self):
        """Indices of the chunks after which the model retrained."""
        return np.flatnonzero(self.get("retrained")) if self.history else np.array([], int)

    def summary(self):
        """
        Overall results of the stream so far.

        Returns
        -------
        dict
            Chunks, samples, final cumulative accuracy, mean chunk accuracy,
            retrains, total fit and predict time, and peak memory.
        """
        if not self.history:
            return {"chunks": 0, "samples": 0}
        acc = self.get("chunk_accuracy")
        return {
            "model": self.name,
            "chunks": len(self.history),
            "samples": self.samples_seen_,
            "cumulative_accuracy": self._cumulative.result(),
            "mean_chunk_accuracy": float(np.nanmean(acc)) if np.isfinite(acc).any() else float("nan"),
            "n_retrains": int(self.history[-1]["n_retrains"]),
            "total_fit_time_s": float(self.get("fit_time_s").sum()),
            "total_predict_time_s": float(self.get("predict_time_s").sum()),
            "peak_memory_bytes": int(self.get("memory_bytes").max()),
        }

    def to_csv(self, path):
        """
        Write the history to a CSV file (one row per chunk).

        Parameters
        ----------
        path : str or path-like

        Raises
        ------
        ValueError
            If nothing has been logged yet.
        """
        if not self.history:
            raise ValueError("nothing to write: the history is empty")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)