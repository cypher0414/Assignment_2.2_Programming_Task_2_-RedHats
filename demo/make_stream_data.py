import argparse
import csv
import os

import numpy as np

HEADER = ["f0", "f1", "f2", "f3", "f4", "f5", "label"]


def _classes(score, cut=0.6):
    return np.where(score < -cut, 0, np.where(score > cut, 2, 1))


def generate(n_rows=12000, seed=42, missing_rate=0.02, label_noise=0.03):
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
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for row, label in zip(X, y):
            writer.writerow(["" if np.isnan(v) else f"{v:.6f}" for v in row] + [int(label)])


def main(argv=None):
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
