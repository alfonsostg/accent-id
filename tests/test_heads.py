import numpy as np

from accent_id.heads import KNNHead, aggregate_windows
from accent_id.reduce import Reducer, l2_normalize


def test_knn_probabilities():
    rng = np.random.default_rng(0)
    a = l2_normalize(rng.normal(size=(20, 8)) + np.array([5, 0, 0, 0, 0, 0, 0, 0]))
    b = l2_normalize(rng.normal(size=(20, 8)) + np.array([0, 5, 0, 0, 0, 0, 0, 0]))
    head = KNNHead(k=5, temperature=0.1, smoothing=0.01).fit(np.vstack([a, b]), np.array(["a"] * 20 + ["b"] * 20))
    q = l2_normalize(np.array([[5.0, 0, 0, 0, 0, 0, 0, 0], [0, 5.0, 0, 0, 0, 0, 0, 0]]))
    P = head.predict_proba(q)
    assert np.allclose(P.sum(axis=1), 1)
    assert (P > 0).all()
    assert P[0, 0] > 0.9 and P[1, 1] > 0.9


def test_knn_k_larger_than_database():
    head = KNNHead(k=10).fit(l2_normalize(np.eye(3)), np.array(["x", "y", "y"]))
    assert head.predict_proba(l2_normalize(np.eye(3)[:1])).shape == (1, 2)


def test_aggregate_windows_mean_log_prob():
    logp = np.log(np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]]))
    P = aggregate_windows(logp, np.array([0, 0, 1]), 2)
    expected0 = np.exp(logp[:2].mean(axis=0))
    assert np.allclose(P[0], expected0 / expected0.sum())
    assert np.allclose(P[1], [0.2, 0.8])


def test_reducer_outputs_unit_vectors():
    X = np.random.default_rng(1).normal(size=(50, 6)) * 10 + 3
    Z = Reducer(["zscore"]).fit(X).transform(X)
    assert np.allclose(np.linalg.norm(Z, axis=1), 1, atol=1e-5)
