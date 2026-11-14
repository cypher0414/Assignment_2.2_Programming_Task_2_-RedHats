import csv
import time
from collections import deque

import numpy as np

from .io import iter_csv
from .metrics import StreamingAccuracy, StreamingConfusionMatrix
from .utils import iter_batches

__all__ = ["StreamTrainer", "iter_chunks", "stream_csv", "model_nbytes"]


def iter_chunks(X, y, chunk_size):
    yield from iter_batches(X, y, batch_size=chunk_size)


def stream_csv(path, chunk_size=500, label_col=-1, header=True, delimiter=","):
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
    def __init__(self, model, window=5, name=None, verbose=False, log_every=1,
                 track_memory=True):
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
        self.history = []
        self._cumulative = StreamingAccuracy()
        self._rolling = StreamingAccuracy(window=self.window)
        self.confusion = StreamingConfusionMatrix()
        self.samples_seen_ = 0
        self.last_y_true_ = None
        self.last_y_pred_ = None
        return self

    def _final_estimator(self):
        steps = getattr(self.model, "steps", None)
        return steps[-1][1] if steps else self.model

    def is_ready(self):
        flag = getattr(self.model, "is_ready", None)
        if flag is not None:
            return bool(flag)
        return bool(getattr(self._final_estimator(), "is_fitted_", True))

    def score_chunk(self, X, y):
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
        for i, (X, y) in enumerate(stream):
            if max_chunks is not None and i >= max_chunks:
                break
            self.step(X, y)
        return self

    def format_entry(self, entry):
        def pct(v):
            return "   -  " if np.isnan(v) else f"{100 * v:5.1f}%"

        flag = "RETRAIN" if entry["retrained"] else "       "
        return (f"[{self.name}] chunk {entry['chunk']:4d} | n={entry['n_samples']:5d} "
                f"| acc {pct(entry['chunk_accuracy'])} | cum {pct(entry['cumulative_accuracy'])} "
                f"| roll {pct(entry['rolling_accuracy'])} | {flag} | fit {1e3 * entry['fit_time_s']:7.2f} ms "
                f"| mem {entry['memory_bytes'] / 1024:8.1f} KiB")

    def get(self, key):
        if self.history and key not in self.history[0]:
            raise KeyError(f"unknown key {key!r}; available: {list(self.history[0])}")
        return np.array([entry[key] for entry in self.history])

    def retrain_chunks(self):
        return np.flatnonzero(self.get("retrained")) if self.history else np.array([], int)

    def summary(self):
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
        if not self.history:
            raise ValueError("nothing to write: the history is empty")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)