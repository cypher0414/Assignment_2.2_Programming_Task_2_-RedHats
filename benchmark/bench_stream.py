"""
bench_stream.py
Benchmarks for NumCompute-Stream, run from the repository root:

    python benchmark/bench_stream.py            # full run (about a minute)
    python benchmark/bench_stream.py --quick    # small sizes, a few seconds

Part A, loop vs vectorised: every vectorised component is timed against a
pure-Python loop version (stream_baselines.py) on identical seeded data,
after checking that both give the same answer: best-split search, a whole
tree fit, tree prediction, a streaming confusion matrix and a streaming
histogram.

Part B, buffer_size: the demo stream (demo/data/stream_data.csv, 12 000
rows with concept drift) is replayed in chunks of 100 rows through
Imputer -> StandardScaler -> DecisionTreeClassifier for several buffer_size
values, measuring prequential accuracy, number of retrains, retraining time
and memory.

Results go to benchmark/results/stream_benchmark_*.csv / .md and two PNG
charts. Exit status is 0 only if every loop/vectorised pair agreed.
"""

import argparse
import csv
import os
import sys
from contextlib import contextmanager

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE, os.path.join(_ROOT, "demo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib

matplotlib.use("Agg")

import harness
import make_stream_data
import stream_baselines as bl
from numcompute_stream import tree as tree_module
from numcompute_stream import visualise
from numcompute_stream.metrics import StreamingConfusionMatrix
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import Imputer, StandardScaler
from numcompute_stream.stats import StreamingHistogram
from numcompute_stream.stream import StreamTrainer, stream_csv
from numcompute_stream.tree import DecisionTreeClassifier, best_split

DATA = os.path.join(_ROOT, "demo", "data", "stream_data.csv")


@contextmanager
def loop_split_search():
    """
    Temporarily make the tree use the pure-Python split search, so a whole
    fit can be timed with loops versus with vectorised NumPy.
    """
    original = tree_module.best_split

    def loop_version(X, y, n_classes, criterion="gini", features=None, min_samples_leaf=1):
        return bl.loop_best_split(X.tolist(), y.tolist(), n_classes, criterion)

    tree_module.best_split = loop_version
    try:
        yield
    finally:
        tree_module.best_split = original


def part_a(sizes, repeat, seed):
    """
    Loop vs vectorised comparisons.

    Returns
    -------
    list of dict
        Rows in the format of `harness.compare`.
    """
    rows = []
    rng = np.random.default_rng(seed)
    for n in sizes["split"]:
        X = rng.normal(size=(n, 6))
        y = rng.integers(0, 3, size=n)
        Xl, yl = X.tolist(), y.tolist()
        rows.append(harness.compare(
            "best split (6 features, 3 classes)", n,
            lambda: bl.loop_best_split(Xl, yl, 3), lambda: best_split(X, y, 3), (),
            lambda a, b: a[0] == b[0] and np.isclose(a[1], b[1]) and np.isclose(a[2], b[2]),
            repeat=repeat, baseline="python loops"))

    for n in sizes["fit"]:
        X = rng.normal(size=(n, 6))
        y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1)

        def fit_loop(X=X, y=y):
            with loop_split_search():
                return DecisionTreeClassifier(max_depth=6).fit(X, y).predict(X)

        def fit_vec(X=X, y=y):
            return DecisionTreeClassifier(max_depth=6).fit(X, y).predict(X)

        rows.append(harness.compare("tree fit (max_depth=6)", n, fit_loop, fit_vec, (),
                                    np.array_equal, repeat=repeat,
                                    baseline="loop split search"))

    for n in sizes["predict"]:
        X = rng.normal(size=(n, 6))
        y = rng.integers(0, 3, size=n)
        fitted = DecisionTreeClassifier(max_depth=8).fit(X[:5000], y[:5000])
        rows_list = X.tolist()
        rows.append(harness.compare(
            "tree predict (depth 8)", n,
            lambda: bl.loop_predict(fitted, rows_list), lambda: fitted.predict(X), (),
            lambda a, b: np.array_equal(np.asarray(a), b),
            repeat=repeat, baseline="row-by-row traversal"))

    for n in sizes["stream"]:
        y_true = rng.integers(0, 5, size=n)
        y_pred = np.where(rng.random(n) < 0.8, y_true, rng.integers(0, 5, size=n))
        idx = range(0, n, 500)
        chunk_arrays = [(y_true[i:i + 500], y_pred[i:i + 500]) for i in idx]
        chunk_lists = [(a.tolist(), b.tolist()) for a, b in chunk_arrays]

        def cm_vec(chunks=chunk_arrays):
            metric = StreamingConfusionMatrix()
            for a, b in chunks:
                metric.update(a, b)
            return metric.result()

        rows.append(harness.compare(
            "streaming confusion matrix (k=5, chunks of 500)", n,
            lambda c=chunk_lists: bl.loop_confusion_stream(c), cm_vec, (),
            lambda a, b: np.array_equal(np.asarray(a), b),
            repeat=repeat, baseline="dict counting"))

        values = rng.uniform(0.0, 10.0, size=n)
        v_chunks = [values[i:i + 500] for i in idx]
        v_lists = [c.tolist() for c in v_chunks]

        def hist_vec(chunks=v_chunks):
            h = StreamingHistogram(bins=32, range=(0.0, 10.0))
            for c in chunks:
                h.update(c)
            return h.counts_

        rows.append(harness.compare(
            "streaming histogram (32 bins, chunks of 500)", n,
            lambda c=v_lists: bl.loop_histogram_stream(c, 32, 0.0, 10.0), hist_vec, (),
            lambda a, b: np.array_equal(np.asarray(a), b),
            repeat=repeat, baseline="bisect per value"))
    return rows


def make_pipeline(buffer_size, max_depth=6):
    """Imputer -> StandardScaler -> buffered tree."""
    return Pipeline([
        ("impute", Imputer(strategy="mean")),
        ("scale", StandardScaler()),
        ("tree", DecisionTreeClassifier(max_depth=max_depth, buffer_size=buffer_size)),
    ])


def part_b(buffer_sizes, chunk_size=100):
    """
    Replay the demo stream for every buffer_size.

    Returns
    -------
    (list of dict, dict)
        One summary row per buffer_size, and the StreamTrainer of each.
    """
    if not os.path.exists(DATA):
        X, y, _ = make_stream_data.generate()
        make_stream_data.write_csv(DATA, X, y)
    rows, trainers = [], {}
    for size in buffer_sizes:
        trainer = StreamTrainer(make_pipeline(size), window=10, name=f"buffer={size}")
        trainer.run(stream_csv(DATA, chunk_size=chunk_size))
        tree = trainer.model["tree"]
        acc = trainer.get("chunk_accuracy")
        first = int(np.flatnonzero(np.isfinite(acc))[0]) if np.isfinite(acc).any() else -1
        rows.append({
            "buffer_size": size,
            "chunks": len(trainer.history),
            "first_scored_chunk": first,
            "prequential_accuracy": round(trainer.summary()["cumulative_accuracy"], 4),
            "mean_chunk_accuracy": round(float(np.nanmean(acc)), 4),
            "worst_rolling_accuracy": round(float(np.nanmin(trainer.get("rolling_accuracy"))), 4),
            "n_retrains": tree.n_retrains_,
            "total_retrain_s": round(float(np.sum(tree.retrain_times_)), 4),
            "mean_retrain_ms": round(1e3 * float(np.mean(tree.retrain_times_)), 3),
            "peak_memory_kib": round(trainer.summary()["peak_memory_bytes"] / 1024, 1),
        })
        trainers[size] = trainer
    return rows, trainers


def write_rows_csv(rows, path):
    """Write a list of dicts (header and every row) to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows):
    """Render a list of dicts as a Markdown table."""
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


def main(argv=None):
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description="NumCompute-Stream benchmarks")
    parser.add_argument("--quick", action="store_true", help="small sizes")
    parser.add_argument("--repeat", type=int, default=5, help="timed repeats per case")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(_HERE, "results"))
    args = parser.parse_args(argv)

    if args.quick:
        sizes = {"split": [200, 1000], "fit": [500], "predict": [10_000], "stream": [10_000]}
        buffer_sizes = [100, 500, 2000]
    else:
        sizes = {"split": [200, 1000, 5000], "fit": [500, 2000], "predict": [10_000, 100_000],
                 "stream": [10_000, 100_000]}
        buffer_sizes = [100, 250, 500, 1000, 2000, 4000]
    os.makedirs(args.out, exist_ok=True)

    env = harness.environment_info(args.seed)
    rows_a = part_a(sizes, args.repeat, args.seed)
    table_a = harness.format_table(rows_a, env)
    print(table_a)
    write_rows_csv(rows_a, os.path.join(args.out, "stream_benchmark_vectorisation.csv"))

    rows_b, trainers = part_b(buffer_sizes)
    table_b = markdown_table(rows_b)
    print("\n**buffer_size sweep** (chunks of 100 rows, max_depth=6)\n")
    print(table_b)
    write_rows_csv(rows_b, os.path.join(args.out, "stream_benchmark_buffer_size.csv"))
    with open(os.path.join(args.out, "stream_benchmark.md"), "w", encoding="utf-8") as f:
        f.write("## Loop vs vectorised\n\n" + table_a + "\n\n## buffer_size sweep\n\n"
                + table_b + "\n")

    visualise.plot_buffer_size_tradeoff(
        [r["buffer_size"] for r in rows_b], [r["prequential_accuracy"] for r in rows_b],
        [r["total_retrain_s"] for r in rows_b], title="Effect of buffer_size",
        save_path=os.path.join(args.out, "buffer_size_tradeoff.png"))
    small, large = buffer_sizes[1] if len(buffer_sizes) > 3 else buffer_sizes[0], buffer_sizes[-1]
    visualise.compare_models(
        trainers[small].get("rolling_accuracy"), trainers[large].get("rolling_accuracy"),
        labels=(f"buffer_size={small}", f"buffer_size={large}"),
        title="Rolling accuracy (10 chunks) under concept drift", ylabel="Rolling accuracy",
        save_path=os.path.join(args.out, "buffer_size_compare.png"))
    print(f"\nsaved results to {args.out}")
    ok = all(r["ok"] for r in rows_a)
    if not ok:
        print("WARNING: some loop and vectorised results did not match")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
