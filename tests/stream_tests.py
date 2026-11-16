"""Tests for numcompute_stream.stream and the streaming pipeline: Pipeline.partial_fit
with a buffered tree, StreamTrainer logging and drift recovery, CSV streaming,
memory accounting and streaming preprocessing."""
import os

import numpy as np
import pytest

from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import Imputer, MinMaxScaler, OneHotEncoder, StandardScaler
from numcompute_stream.stream import StreamTrainer, iter_chunks, model_nbytes, stream_csv
from numcompute_stream.tree import DecisionTreeClassifier


def drifting_data(n=2000, seed=0):
    """Seeded data whose labelling rule changes halfway through."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] > 0).astype(int)
    y[n // 2:] = (X[n // 2:, 1] > 0).astype(int)
    return X, y


def tree_pipeline(buffer_size=400):
    """Imputer -> StandardScaler -> buffered DecisionTreeClassifier."""
    return Pipeline([
        ("impute", Imputer()),
        ("scale", StandardScaler()),
        ("tree", DecisionTreeClassifier(max_depth=4, buffer_size=buffer_size)),
    ])


def test_pipeline_partial_fit_trains_tree_after_buffer_fills():
    X, y = drifting_data()
    pipe = tree_pipeline()
    pipe.partial_fit(X[:200], y[:200])
    assert not pipe.is_ready
    with pytest.raises(RuntimeError, match="no trained tree"):
        pipe.predict(X)
    pipe.partial_fit(X[200:400], y[200:400])
    assert pipe.is_ready and pipe["tree"].n_retrains_ == 1
    assert pipe.score(X[:400], y[:400]) > 0.95


def test_pipeline_predict_proba_and_score():
    X, y = drifting_data()
    pipe = tree_pipeline().fit(X[:1000], y[:1000])
    proba = pipe.predict_proba(X[:50])
    assert proba.shape == (50, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert pipe.score(X[:1000], y[:1000]) == pytest.approx(np.mean(pipe.predict(X[:1000]) == y[:1000]))


def test_pipeline_predict_proba_needs_capable_last_step():
    pipe = Pipeline([("scale", StandardScaler()), ("minmax", MinMaxScaler())]).fit(np.ones((3, 2)))
    with pytest.raises(TypeError, match="predict_proba"):
        pipe.predict_proba(np.ones((3, 2)))


def test_pipeline_handles_nan_chunks_through_imputer():
    X, y = drifting_data()
    X = X.copy()
    X[::5, 1] = np.nan
    pipe = tree_pipeline(buffer_size=300)
    for Xc, yc in iter_chunks(X, y, 100):
        pipe.partial_fit(Xc, yc)
    assert not np.isnan(pipe.predict_proba(X)).any()


def test_trainer_prequential_log_and_drift_recovery():
    X, y = drifting_data()
    trainer = StreamTrainer(tree_pipeline(), window=3).run(iter_chunks(X, y, 100))
    acc = trainer.get("chunk_accuracy")
    assert len(trainer.history) == 20
    assert np.isnan(acc[:4]).all() and np.isfinite(acc[4:]).all()
    assert acc[10] < acc[9]
    assert acc[-1] > 0.9
    assert trainer.retrain_chunks().tolist() == [3, 7, 11, 15, 19]
    assert trainer.summary()["n_retrains"] == 5


def test_trainer_cumulative_accuracy_matches_confusion_matrix():
    X, y = drifting_data()
    trainer = StreamTrainer(tree_pipeline()).run(iter_chunks(X, y, 100))
    cm = trainer.confusion.result()
    assert trainer.history[-1]["cumulative_accuracy"] == pytest.approx(np.trace(cm) / cm.sum())
    assert cm.sum() == 1600


def test_trainer_logs_memory_and_buffer_fill():
    X, y = drifting_data()
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=300)).run(iter_chunks(X, y, 100),
                                                                         max_chunks=4)
    np.testing.assert_allclose(trainer.get("buffer_fill"), [1 / 3, 2 / 3, 0.0, 1 / 3])
    mem = trainer.get("memory_bytes")
    assert mem[1] > mem[0] > 0


def test_fit_chunk_and_score_chunk_can_be_used_directly():
    X, y = drifting_data()
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=100))
    assert np.isnan(trainer.score_chunk(X[:100], y[:100])["chunk_accuracy"])
    info = trainer.fit_chunk(X[:100], y[:100])
    assert info["retrained"] and info["n_retrains"] == 1
    assert trainer.score_chunk(X[:100], y[:100])["chunk_accuracy"] > 0.95
    np.testing.assert_array_equal(trainer.last_y_true_, y[:100])


def test_trainer_verbose_output_and_csv(tmp_path, capsys):
    X, y = drifting_data(n=400)
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=100), verbose=True, log_every=2,
                            name="tree").run(iter_chunks(X, y, 100))
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and out[0].startswith("[tree] chunk    1")
    path = tmp_path / "log.csv"
    trainer.to_csv(path)
    lines = path.read_text().splitlines()
    assert len(lines) == 5 and lines[0].startswith("chunk,n_samples")


def test_trainer_validation():
    with pytest.raises(TypeError, match="partial_fit"):
        StreamTrainer(object())
    with pytest.raises(ValueError):
        StreamTrainer(DecisionTreeClassifier(), window=0)
    trainer = StreamTrainer(DecisionTreeClassifier())
    with pytest.raises(ValueError, match="same number"):
        trainer.score_chunk(np.ones((3, 2)), [1, 2])
    with pytest.raises(ValueError, match="empty"):
        trainer.to_csv("never.csv")
    with pytest.raises(KeyError):
        trainer.run(iter_chunks(*drifting_data(n=200), 100)).get("nope")


def test_stream_csv_yields_feature_and_int_label_chunks(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b,label\n1,2,0\n3,NA,1\n5,6,\n7,8,1\n9,10,0\n")
    chunks = list(stream_csv(path, chunk_size=2))
    assert [c[0].shape for c in chunks] == [(2, 2), (1, 2), (1, 2)]
    assert chunks[0][1].dtype == np.int64
    assert np.isnan(chunks[0][0][1, 1])
    with pytest.raises(ValueError, match="label_col"):
        list(stream_csv(path, label_col=5))


def test_model_nbytes_counts_each_array_once():
    a = np.zeros(100)

    class Holder:
        pass

    h = Holder()
    h.x, h.y, h.items = a, a, [a, {"k": np.zeros(10)}]
    assert model_nbytes(h) == a.nbytes + 80


def test_preprocessing_streaming_equals_batch_on_drifting_chunks():
    rng = np.random.default_rng(4)
    X = np.vstack([rng.normal(0, 1, (300, 2)), rng.normal(50, 20, (300, 2))])
    X[rng.random(X.shape) < 0.05] = np.nan
    stream_scaler, stream_imputer = StandardScaler(), Imputer()
    for c in np.array_split(X, 7):
        stream_scaler.partial_fit(c)
        stream_imputer.partial_fit(c)
    np.testing.assert_allclose(stream_scaler.transform(X), StandardScaler().fit(X).transform(X))
    np.testing.assert_allclose(stream_imputer.transform(X), Imputer().fit(X).transform(X))


def test_preprocessing_zero_variance_chunk_maps_to_zero():
    scaler = StandardScaler().partial_fit(np.full((10, 2), 4.0))
    np.testing.assert_allclose(scaler.transform(np.full((3, 2), 4.0)), 0.0)


def test_one_hot_encoder_grows_categories_across_chunks():
    enc = OneHotEncoder()
    enc.partial_fit(np.array([["red"], ["blue"]]))
    width = enc.n_output_features_
    enc.partial_fit(np.array([["green"], ["red"]]))
    assert width == 2 and enc.n_output_features_ == 3
    np.testing.assert_array_equal(enc.transform(np.array([["blue"]])), [[1.0, 0.0, 0.0]])


def test_end_to_end_csv_stream_through_pipeline(tmp_path):
    X, y = drifting_data(n=1200)
    path = os.path.join(tmp_path, "stream.csv")
    np.savetxt(path, np.column_stack([X, y]), delimiter=",", header="a,b,c,label", comments="")
    trainer = StreamTrainer(tree_pipeline(buffer_size=300)).run(stream_csv(path, chunk_size=150))
    assert trainer.samples_seen_ == 1200
    assert trainer.summary()["cumulative_accuracy"] > 0.8