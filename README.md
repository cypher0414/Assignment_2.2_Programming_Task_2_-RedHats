# NumCompute-Stream

**NumCompute-Stream** is a decision tree-based **streaming machine learning framework** built from scratch with **plain Python, NumPy and matplotlib only** (no scikit-learn, pandas, SciPy or PyTorch). It extends the group package *NumCompute* (Assignment 2.1, team RedHats) so that every component learns incrementally from data that arrives in chunks:

- a **decision tree classifier** (Gini or entropy, depth-limited) that handles a stream through **buffered retraining**: chunks are appended to a buffer, and once the buffer holds `buffer_size` samples the tree is retrained on it and the buffer is cleared;
- **streaming** preprocessing, statistics and metrics (`partial_fit`, `update`, `update_stats`, `result`, `reset`, rolling windows);
- a `Pipeline` that trains transformers and the tree together with `partial_fit`;
- a `StreamTrainer` that runs prequential (test-then-train) evaluation and logs per-chunk metrics, retrains, timings and memory;
- a `visualise` module of reusable matplotlib plots.

The emphasis is on vectorised NumPy code, numerical stability (NaN, ties, zero-variance chunks, overflow-free thresholds, Welford/Chan moments), consistent shapes and error messages, and tests that cover streaming edge cases.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [How buffered retraining works](#how-buffered-retraining-works)
- [API overview](#api-overview)
- [Design notes](#design-notes)
- [Running the demo](#running-the-demo)
- [Running the tests](#running-the-tests)
- [Running the benchmarks](#running-the-benchmarks)
- [Benchmark results](#benchmark-results)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)

## Requirements

| Requirement | Version | Needed for |
|---|---|---|
| Python | 3.9 or newer | everything |
| NumPy | 1.22 or newer (tested with 2.x) | everything |
| matplotlib | 3.5 or newer | `visualise`, the demo and the benchmark charts |
| pytest | 7 or newer | running the tests (optional) |
| Jupyter | any recent version | the demo notebook (optional) |

Besides these, only the Python standard library is used.

## Installation

```bash
git clone https://github.com/cypher0414/Assignment_2.2_Programming_Task_2_-RedHats.git
cd Assignment_2.2_Programming_Task_2_-RedHats
git checkout individual
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"              # numpy + matplotlib (+ pytest and jupyter with [dev])
python -c "import numcompute_stream as ncs; print(ncs.__version__)"
```

Without installing, you can also run everything from the repository root; the tests, the benchmark script and the notebook all put the root on the import path themselves.

## Quick start

```python
import numpy as np
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import Imputer, StandardScaler
from numcompute_stream.tree import DecisionTreeClassifier
from numcompute_stream.stream import StreamTrainer, stream_csv
from numcompute_stream import visualise

# 1. A streaming pipeline: every step learns with partial_fit
pipe = Pipeline([
    ("impute", Imputer(strategy="mean")),
    ("scale", StandardScaler()),
    ("tree", DecisionTreeClassifier(max_depth=6, buffer_size=500)),
])

# 2. Feed it a CSV in chunks of 100 rows (read with io.iter_csv, never loaded whole)
trainer = StreamTrainer(pipe, window=10, verbose=True, log_every=5)
trainer.run(stream_csv("demo/data/stream_data.csv", chunk_size=100))
print(trainer.summary())        # cumulative accuracy, retrains, timings, peak memory

# 3. Plot what happened
visualise.plot_metric_over_time(trainer.get("rolling_accuracy"),
                                title="Rolling accuracy", ylabel="Accuracy",
                                retrain_points=trainer.retrain_chunks(),
                                save_path="accuracy.png")
visualise.plot_predictions_vs_ground_truth(trainer.last_y_true_, trainer.last_y_pred_)
```

The tree on its own, exactly as in the specification:

```python
tree = DecisionTreeClassifier(max_depth=5, buffer_size=500)
for X_chunk, y_chunk in stream:
    tree.partial_fit(X_chunk, y_chunk)   # retrains whenever 500 samples are buffered
    if tree.retrained_:
        print("retrained on", tree.last_train_size_, "samples")
y_hat = tree.predict(X_new)              # uses the most recent tree
```

## Project structure

```text
<repository root>/
├── numcompute_stream/
│   ├── tree.py            NEW  DecisionTreeClassifier: vectorised split search, buffered partial_fit
│   ├── stream.py          NEW  StreamTrainer, iter_chunks, stream_csv, model_nbytes
│   ├── visualise.py       NEW  matplotlib plots for streaming metrics and predictions
│   ├── metrics.py         + StreamingAccuracy/Precision/Recall/F1, StreamingConfusionMatrix, StreamingAUC
│   ├── stats.py           + StreamingHistogram, StreamStats.update_stats (quantiles, sliding window)
│   ├── pipeline.py        + Pipeline.predict_proba, score, is_ready
│   ├── preprocessing.py   StandardScaler, MinMaxScaler, Imputer, OneHotEncoder, ColumnTransformer (partial_fit)
│   ├── io.py              load_csv, iter_csv (chunked), load_mixed_csv
│   ├── rank.py, sort_search.py, optim.py, utils.py   group modules, unchanged
│   └── __init__.py
├── tests/                 435 unit tests (136 new for this assignment)
├── demo/
│   ├── stream_demo.ipynb  streaming demo (executed, with outputs)
│   ├── make_stream_data.py  seeded generator of the drifting stream
│   ├── data/stream_data.csv  12 000 rows, 6 features, 3 classes
│   ├── results/           log CSV and figures written by the notebook
│   └── quickstart.ipynb   group demo from Assignment 2.1
├── benchmark/
│   ├── bench_stream.py    NEW  loop vs vectorised + buffer_size sweep
│   ├── stream_baselines.py  NEW  pure-Python reference implementations
│   ├── run_benchmarks.py, baselines.py, harness.py   group benchmarks (Assignment 2.1)
│   └── results/
├── pyproject.toml
└── README.md
```

## How buffered retraining works

```text
partial_fit(chunk) ──► append chunk to buffer ──► buffer >= buffer_size ? ──no──► keep predicting with the current tree
                                                         │
                                                        yes
                                                         ▼
                                     train a new tree on the buffered samples, clear the buffer
```

- Before the first retrain there is no tree, so `predict` raises a `RuntimeError` that says how many samples are buffered. `StreamTrainer` records those chunks as "not scored" (NaN) instead of failing.
- A chunk bigger than `buffer_size` triggers one retrain on the whole buffer.
- Because the buffer is cleared, each tree learns only from the latest `buffer_size` samples. That makes the model adapt to concept drift; the cost is forgetting older data. The `buffer_size` sweep below quantifies this trade-off.
- `flush()` retrains on whatever is left in the buffer, for example at the end of a stream.
- `retrained_`, `n_retrains_`, `retrain_times_`, `last_train_size_` and `buffer_count_` expose what happened.

## API overview

### New modules

| Module | Public API |
|---|---|
| `tree` | `DecisionTreeClassifier(max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, criterion="gini", buffer_size=500, classes=None, min_impurity_decrease=0.0, random_state=None)` with `fit(X, y)`, `partial_fit(X, y, classes=None)` (alias `update`), `flush()`, `predict`, `predict_proba`, `apply`, `score`, `reset`, `get_depth`, `get_n_leaves`, `export_text(feature_names)`, `feature_importances_`. Helpers `impurity(counts, criterion)` and `best_split(X, y, n_classes, ...)`. |
| `stream` | `StreamTrainer(model, window=5, name=None, verbose=False, log_every=1, track_memory=True)` with `fit_chunk(X, y)`, `score_chunk(X, y)`, `step(X, y)` (score, then train, then log), `run(stream)`, `get(key)`, `retrain_chunks()`, `summary()`, `to_csv(path)`, `history`, `confusion`. Helpers `iter_chunks(X, y, chunk_size)`, `stream_csv(path, chunk_size, label_col=-1)`, `model_nbytes(obj)`. |
| `visualise` | `plot_metric_over_time(metric_values, title, ylabel, ...)`, `compare_models(metric1, metric2, labels, ...)`, `plot_predictions_vs_ground_truth(y_true, y_pred, ...)`, `plot_confusion_matrix(cm, labels, normalize=False)`, `plot_buffer_size_tradeoff(buffer_sizes, accuracy, retrain_time)`. Every function takes `save_path=` (any matplotlib format) and `show=`, accepts an existing `ax=` where it makes sense, and returns the `Figure`. |

### Streaming additions to group modules

| Module | Added |
|---|---|
| `metrics` | `StreamingAccuracy(window=None)`, `StreamingPrecision / StreamingRecall / StreamingF1(average="macro", pos_label=1, labels=None, zero_division=0.0, window=None)`, `StreamingConfusionMatrix(labels=None, window=None)`, `StreamingAUC(pos_label=1, n_bins=1000, score_range=(0, 1), window=None)`. All have `update(y_true_chunk, y_pred_chunk)`, `result()` and `reset()`; `window=k` turns any of them into a rolling metric over the last k chunks. |
| `stats` | `StreamingHistogram(bins=20, range=None, window=None)` with `update`, `counts_`, `edges_`, `histogram(density)`, `quantile(q)`; `StreamStats(bins=64, range=None, quantiles=(0.25, 0.5, 0.75), window=None)` with `update_stats(X_chunk)`, `count`, `mean`, `var`, `std`, `min`, `max`, `quantile`, `median`, `histogram`, `summary`. |
| `pipeline` | `Pipeline.predict_proba(X)`, `Pipeline.score(X, y)`, `Pipeline.is_ready` (False until a buffered tree has trained). `Pipeline.partial_fit(X, y)` already chained `partial_fit` through every step. |
| `preprocessing` | Unchanged: `StandardScaler` (running mean and variance with the Chan/Welford merge), `Imputer` (running mean or mode), `OneHotEncoder` (categories grow chunk by chunk) already supported `partial_fit`; new tests cover them under streaming. |

## Design notes

- **Vectorised split search.** For each node, every candidate feature is sorted once, the class counts left of every cut are a `cumsum` of one-hot labels, and the impurity of all `n - 1` cuts of all features is computed in one array expression. There is no Python loop over samples or thresholds.
- **Vectorised prediction.** The tree is stored as flat arrays (`feature`, `threshold`, `children_left`, `children_right`, `value`). All samples descend together one level at a time, so the loop runs at most `max_depth` times.
- **Ties.** A cut is only placed between two *different* values, so tied values are never separated. Equally good splits go to the first feature, then the lowest threshold, so training is deterministic. Majority-vote ties go to the smallest class label.
- **Thresholds.** Thresholds are midpoints computed as `a/2 + b/2`, which cannot overflow even for values near ±1e308. If the midpoint rounds onto the larger value (adjacent floats), the smaller value is used, so the split always separates exactly the intended samples.
- **Missing values.** `NaN` is allowed in `X`: it sorts last during split search and always goes to the right child, both in training and in prediction. Infinity is rejected with a clear `ValueError`. In a pipeline, an `Imputer` usually fills gaps first.
- **Zero variance and pure nodes.** A constant feature can never be split on, and a node with a single class becomes a leaf. `StandardScaler` maps zero-variance features to 0 rather than dividing by zero.
- **Classes over time.** Labels can appear for the first time mid-stream; `predict_proba` then grows a zero column until the next retrain. `classes=[...]` fixes the label set (and the probability width) up front and rejects unknown labels.
- **Streaming statistics.** Means and variances merge chunks with Chan et al.'s parallel form of Welford's update, so streaming equals batch to rounding error. Quantiles come from a fixed-memory histogram whose range doubles (merging bins in pairs, so counts stay exact) when new values fall outside it. Their error is at most one bin width.
- **Streaming metrics.** Precision, recall and F1 are all derived from a confusion matrix that grows with new labels, so the cumulative result equals the batch function on all the data. AUC uses positive and negative score histograms (Mann-Whitney on bins) in fixed memory.
- **Errors.** Wrong types raise `TypeError`, wrong shapes or values raise `ValueError`, and predicting before a tree exists raises `RuntimeError`. Messages state what was expected and what was received.

## Running the demo

```bash
pip install jupyter
jupyter notebook demo/stream_demo.ipynb      # then Kernel > Restart & Run All
```

The notebook:
1. loads `demo/data/stream_data.csv` with `io.load_csv`, regenerating it with `demo/make_stream_data.py` if it is missing;
2. summarises it with `StreamStats.update_stats`;
3. trains `Imputer -> StandardScaler -> DecisionTreeClassifier(buffer_size=500)` with `partial_fit` on chunks of 100 rows read by `io.iter_csv`, logging each chunk;
4. plots accuracy over time with retrain markers, compares `buffer_size=250` against `2000`, and shows predictions against ground truth on the latest chunk;
5. demonstrates the streaming metrics (they equal the batch metrics), the trained tree, and the memory footprint.

To regenerate the data with another size or seed: `python demo/make_stream_data.py --rows 20000 --seed 1`.

## Running the tests

```bash
python -m pytest tests -q
```

435 tests: 299 from the group package (still passing after the rename) and 136 new ones.

| New test file | Covers | Tests |
|---|---|---:|
| `tests/tree_tests.py` | impurity, split search against a brute-force reference, ties, adjacent floats, overflow, NaN routing, depth and leaf limits, XOR, buffered retraining, drift, flush, empty chunks, unseen classes, invalid input and hyperparameters | 55 |
| `tests/streaming_metrics_tests.py` | streaming = batch for every averaging mode, rolling windows, growing label sets, streaming AUC, empty chunks, validation | 32 |
| `tests/streaming_stats_tests.py` | streaming moments = batch, quantile error bound, sliding windows, zero-variance and all-NaN chunks, adaptive histogram ranges | 20 |
| `tests/stream_tests.py` | pipeline `partial_fit` with a buffered tree, `StreamTrainer` logging and drift recovery, CSV streaming, memory accounting, preprocessing under streaming | 16 |
| `tests/visualise_tests.py` | every plot function, saving to file, NaN gaps, validation | 13 |

## Running the benchmarks

```bash
python benchmark/bench_stream.py            # under a minute
python benchmark/bench_stream.py --quick    # a few seconds
python benchmark/run_benchmarks.py          # the group benchmarks from Assignment 2.1
```

Results are written to `benchmark/results/` (`stream_benchmark.md`, two CSV files, `buffer_size_tradeoff.png`, `buffer_size_compare.png`). The script exits with status 0 only if every loop/vectorised pair agreed.

## Benchmark results

Python 3.12.8, NumPy 2.0.2, Windows 11, Intel 64-bit CPU (32 logical cores), seed 0, median of 5 timed runs. Timings depend on the machine; the data and accuracies do not. Full output: `benchmark/results/stream_benchmark.md`.

**Loop vs vectorised** (each pair is checked for identical results first; all 11 agreed):

| Case | Loop baseline | n | Loop (ms) | Vectorised (ms) | Speed-up |
|---|---|---:|---:|---:|---:|
| best split (6 features, 3 classes) | Python loops | 200 | 2.42 | 0.68 | 3.6x |
| best split (6 features, 3 classes) | Python loops | 1,000 | 12.48 | 1.89 | 6.6x |
| best split (6 features, 3 classes) | Python loops | 5,000 | 62.97 | 11.41 | 5.5x |
| tree fit (max_depth=6) | loop split search | 500 | 27.79 | 9.47 | 2.9x |
| tree fit (max_depth=6) | loop split search | 2,000 | 138.74 | 28.17 | 4.9x |
| tree predict (depth 8) | row-by-row traversal | 10,000 | 7.65 | 2.00 | 3.8x |
| tree predict (depth 8) | row-by-row traversal | 100,000 | 71.92 | 25.92 | 2.8x |
| streaming confusion matrix (k=5, chunks of 500) | dict counting | 10,000 | 3.13 | 1.30 | 2.4x |
| streaming histogram (32 bins, chunks of 500) | bisect per value | 10,000 | 4.40 | 1.48 | 3.0x |
| streaming confusion matrix (k=5, chunks of 500) | dict counting | 100,000 | 30.67 | 11.37 | 2.7x |
| streaming histogram (32 bins, chunks of 500) | bisect per value | 100,000 | 42.49 | 12.10 | 3.5x |

**buffer_size sweep** (the 12 000-row drifting stream in chunks of 100, `Imputer -> StandardScaler -> tree`, `max_depth=6`):

| buffer_size | prequential accuracy | worst rolling accuracy | retrains | total retrain time (s) | mean retrain (ms) | first scored chunk | peak memory (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.762 | 0.652 | 120 | 0.417 | 3.5 | 1 | 3.7 |
| 250 | **0.810** | 0.651 | 40 | 0.286 | 7.1 | 3 | 17.3 |
| 500 | 0.801 | 0.580 | 24 | 0.239 | 9.9 | 5 | 28.8 |
| 1000 | 0.748 | 0.333 | 12 | 0.209 | 17.4 | 10 | 58.1 |
| 2000 | 0.620 | 0.307 | 6 | 0.188 | 31.3 | 20 | 112.9 |
| 4000 | 0.405 | 0.306 | 3 | 0.145 | 48.3 | 40 | 222.9 |

Small buffers retrain often on recent data, so they recover quickly from concept drift, but each tree sees less data and total retraining time is highest. Large buffers train fewer, better-informed trees in less total time, but they react to drift late and cannot predict at all until the buffer first fills. On this stream the best balance is 250-500. Each retrain costs more as the buffer grows, and memory grows linearly with it.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: numcompute_stream` | Run from the repository root, or `pip install -e .`. Make sure you are on the `individual` branch. |
| `RuntimeError: ... has no trained tree yet` | The buffer has not reached `buffer_size` yet. Keep calling `partial_fit`, call `flush()`, or check `pipe.is_ready` before predicting. `StreamTrainer` handles this for you. |
| `ValueError: ... contains infinity` | Replace infinities first; NaN is allowed and treated as missing. |
| Plots do not appear in a script | Pass `show=True` or use `save_path=...`. In Jupyter, figures display automatically. |
| Benchmark speed-up below 1x | Expected for very small inputs because of NumPy's fixed per-call cost; compare the larger sizes. |
| `ImportError` from matplotlib mentioning "compiled using NumPy 1.x" | An older matplotlib build does not work with NumPy 2. Upgrade it: `python -m pip install --upgrade matplotlib`. |
| The notebook runs but no plots are saved inside it | An outdated `matplotlib-inline` (common in older Anaconda installs). Run `python -m pip install --upgrade matplotlib-inline ipykernel ipython`, restart the kernel and run all cells again. |
| Long cell output is cut off in VS Code | VS Code shows 30 output lines by default. Raise *Notebook > Output: Text Line Limit* in Settings, or click "View as a scrollable element". |

## Credits

Built on **NumCompute** (Assignment 2.1, team RedHats: Daksh Shah, Shailesh Arunkumar and Bandana Ghimire); the group code is on the `main` branch. The streaming framework on the `individual` branch is Shailesh Arunkumar's (a3204043) individual work for Assignment 2.2.