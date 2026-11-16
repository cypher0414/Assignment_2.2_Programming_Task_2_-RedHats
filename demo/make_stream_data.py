"""
make_stream_data.py
Generate the seeded, drifting classification stream used by the demo and
the benchmarks, and write it to a CSV file.

Columns: f0..f4 are numeric features, f5 is a constant (zero-variance)
feature, label is the class (0, 1 or 2). About 2 % of the feature values
are blank (missing) and about 3 % of the labels are flipped (noise).

The concept changes over time, which is what a buffered tree must adapt to:
    rows 0 .. n/3        concept A: class from f0 + 0.5 * f1
    rows n/3 .. 2n/3     concept B (abrupt drift): class from f2 - f3
    rows 2n/3 .. n       concept C (gradual drift): the deciding direction
                         rotates from f0 to f2, while the irrelevant f4
                         slowly shifts its mean (covariate drift)

Usage
-----
python demo/make_stream_data.py                      # 12000 rows, seed 42
python demo/make_stream_data.py --rows 3000 --seed 7 --out my.csv
"""

import argparse
import csv
import os

import numpy as np

HEADER = ["f0", "f1", "f2", "f3", "f4", "f5", "label"]


def _classes(score, cut=0.6):
    """Map a score to class 0 (< -cut), 2 (> cut) or 1 (in between)."""
    return np.where(score < -cut, 0, np.where(score > cut, 2, 1))


def generate(n_rows=12000, seed=42, missing_rate=0.02, label_noise=0.03):
    """
    Build the drifting stream in memory.

    Parameters
    ----------
    n_rows : int, default 12000
        Number of rows (>= 30).
    seed : int, default 42
        Seed of the random generator; the same seed gives the same data.
    missing_rate : float, default 0.02
        Fraction of feature values f0..f4 set to NaN.
    label_noise : float, default 0.03
        Fraction of labels replaced by a random class.

    Returns
    -------
    X : np.ndarray of float, shape (n_rows, 6)
    y : np.ndarray of int64, shape (n_rows,)
    phase : np.ndarray of int64, shape (n_rows,)
        Concept of every row (0 = A, 1 = B, 2 = C).

    Raises
    ------
    ValueError
        If `n_rows` < 30 or a rate is outside [0, 1).
    """
    if n_rows < 30:
        raise ValueError(f"n_rows must be >= 30, got {n_rows}")
    for rate, name in ((missing_rate, "missing_rate"), (label_noise, "label_noise")):
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"{name} must be in [0, 1), got {rate}")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 6))
    X[:, 5] = 1.0
    third = n_rows // 3
    phase = np.repeat([0, 1, 2], [third, third, n_rows - 2 * third])

    y = np.empty(n_rows, dtype=np.int64)
    a, b, c = phase == 0, phase == 1, phase == 2
    y[a] = _classes(X[a, 0] + 0.5 * X[a, 1])
    y[b] = _classes(X[b, 2] - X[b, 3])
    progress = np.linspace(0.0, 1.0, c.sum())
    angle = progress * np.pi / 2
    y[c] = _classes(np.cos(angle) * X[c, 0] + np.sin(angle) * X[c, 2])
    X[c, 4] += 3.0 * progress

    flip = rng.random(n_rows) < label_noise
    y[flip] = rng.integers(0, 3, size=flip.sum())
    gaps = rng.random((n_rows, 5)) < missing_rate
    X[:, :5][gaps] = np.nan
    return X, y, phase


def write_csv(path, X, y):
    """
    Write features and labels to CSV; NaN becomes an empty field.

    Parameters
    ----------
    path : str or path-like
    X : np.ndarray, shape (n, 6)
    y : np.ndarray, shape (n,)
    """
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for row, label in zip(X, y):
            writer.writerow(["" if np.isnan(v) else f"{v:.6f}" for v in row] + [int(label)])


def main(argv=None):
    """Command-line entry point; see the module docstring."""
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Generate the drifting stream CSV.")
    parser.add_argument("--rows", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=os.path.join(here, "data", "stream_data.csv"))
    args = parser.parse_args(argv)
    X, y, _ = generate(args.rows, args.seed)
    write_csv(args.out, X, y)
    print(f"wrote {args.rows} rows to {args.out}")


if __name__ == "__main__":
    main()
