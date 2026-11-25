"""No-leakage tests for cross-validation.

If any scaler, head or threshold saw a test speaker, every reported number would be
optimistic. These tests fail if that happens.
"""

import numpy as np
import pandas as pd
import pytest

from accent_id.evaluate import cross_validate, make_folds
from accent_id.heads import AccentModel, eligible_classes, variety_class_sets


def synthetic(n_speakers=90, seed=0):
    """Three L1s, two zones each; every third speaker has two recordings; 3-5 windows each."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_speakers):
        l1 = ["aa", "bb", "cc"][s % 3]
        for r in range(2 if s % 3 == 0 else 1):
            rows.append({"rec_id": f"s{s}_r{r}", "speaker_id": f"spk{s}", "source": "syn", "l1": l1,
                         "variety_zone": f"{l1}-{s % 2}", "variety_country": f"{l1}-{s % 2}",
                         "birthplace_raw": "x", "country": "x", "sex": "female", "age": 30.0, "age_onset": 10.0})
    meta = pd.DataFrame(rows)
    d = 16
    centers = {"aa": rng.normal(size=d), "bb": rng.normal(size=d), "cc": rng.normal(size=d)}
    rec_X = np.stack([centers[l] + 0.5 * rng.normal(size=d) for l in meta["l1"]]).astype(np.float32)
    win_rec = np.concatenate([[i] * int(rng.integers(3, 6)) for i in range(len(meta))])
    win_X = (rec_X[win_rec] + 0.3 * rng.normal(size=(len(win_rec), d))).astype(np.float32)
    return meta, rec_X, win_X, win_rec


@pytest.fixture
def small_cfg(cfg):
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    c["labels"] = dict(cfg["labels"], min_speakers_l1=5, min_speakers_variety=3)
    c["knn"] = dict(cfg["knn"], k=5)
    return c


def test_folds_are_speaker_disjoint_and_complete():
    meta, *_ = synthetic()
    folds = make_folds(meta, 5, seed=1, l1_classes=["aa", "bb", "cc"])
    assert (folds >= 0).all() and set(folds) == set(range(5))
    per_speaker = meta.assign(fold=folds).groupby("speaker_id")["fold"].nunique()
    assert (per_speaker == 1).all(), "a speaker appears in more than one fold"


def test_folds_are_stratified():
    meta, *_ = synthetic()
    folds = make_folds(meta, 5, seed=1, l1_classes=["aa", "bb", "cc"])
    tab = pd.crosstab(folds, meta["l1"])
    assert (tab > 0).all().all()


class SpyModel(AccentModel):
    """Records what each fold's model was fit on and what it was asked to predict."""

    calls: list = []

    def fit(self, X, meta, l1_classes=None, variety_classes=None):
        super().fit(X, meta, l1_classes, variety_classes)
        SpyModel.calls.append({"fit_rec": set(meta["rec_id"]), "fit_spk": set(meta["speaker_id"]),
                               "fit_X0_mean": float(X[:, 0].mean()), "model": self})
        return self

    def predict_recordings(self, win_X, win_group, n_groups):
        SpyModel.calls[-1]["pred_rec_rows"] = set(np.round(win_X[:, 1]).astype(int))
        return super().predict_recordings(win_X, win_group, n_groups)


def test_cross_validation_never_fits_on_test_rows(small_cfg):
    meta, rec_X, win_X, win_rec = synthetic()
    folds = make_folds(meta, 5, seed=1, l1_classes=["aa", "bb", "cc"])
    # Mark the data: column 0 depends on the fold, so a scaler fit on all rows has a different mean.
    rec_X[:, 0] = 1000.0 * folds
    win_X[:, 0] = 1000.0 * folds[win_rec]
    # Column 1 of every window carries its recording row, to see which windows reach predict.
    win_X[:, 1] = win_rec
    l1c = eligible_classes(meta["l1"], 5, meta["speaker_id"])
    vc = variety_class_sets(meta, l1c, "variety_zone", 3)

    SpyModel.calls = []
    P, classes = cross_validate(rec_X, win_X, win_rec, meta, small_cfg, folds, l1c, vc, model_cls=SpyModel)
    assert len(SpyModel.calls) == 5
    for f, call in enumerate(SpyModel.calls):
        test = meta[folds == f]
        assert not (call["fit_rec"] & set(test["rec_id"])), "test recordings were in the training set"
        assert not (call["fit_spk"] & set(test["speaker_id"])), "test speakers were in the training set"
        # the scaler mean equals the training mean, not the all-data mean
        scaler = call["model"].reducer.fitted[0]
        assert scaler.mean_[0] == pytest.approx(rec_X[folds != f, 0].mean())
        assert call["model"].reducer.n_fit_rows == int((folds != f).sum())
        # the retrieval database and OOD threshold contain only training recordings
        assert set(call["model"].db_meta["rec_id"]) == call["fit_rec"]
        # predict received exactly the windows of the test recordings
        assert call["pred_rec_rows"] == set(np.flatnonzero(folds == f))
    assert np.allclose(P.sum(axis=1), 1.0)
    assert list(classes) == ["aa", "bb", "cc"]
