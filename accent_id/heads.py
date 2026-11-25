"""Prediction heads and the composite model used by `evaluate`, `fit` and `predict`."""

from __future__ import annotations

import numpy as np
import pandas as pd

from accent_id.reduce import Reducer, l2_normalize


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def aggregate_windows(log_p: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    """Average per-window log-probabilities within each group, then renormalise."""
    sums = np.zeros((n_groups, log_p.shape[1]))
    np.add.at(sums, groups, log_p)
    counts = np.bincount(groups, minlength=n_groups)[:, None]
    return softmax_rows(sums / np.maximum(counts, 1))


class KNNHead:
    """Cosine kNN with softmax-weighted votes: weight = exp(cos / temperature).

    P(c) = (sum of the weights of the k neighbours in class c + smoothing) / normaliser.
    Inputs must already be L2-normalised.
    """

    def __init__(self, k: int = 10, temperature: float = 0.1, smoothing: float = 0.01):
        self.k, self.temperature, self.smoothing = k, temperature, smoothing

    def fit(self, Z: np.ndarray, labels: np.ndarray) -> "KNNHead":
        self.Z = np.asarray(Z, dtype=np.float32)
        self.classes_ = np.array(sorted(set(labels)))
        self.y = np.searchsorted(self.classes_, labels)
        return self

    def predict_proba(self, Q: np.ndarray) -> np.ndarray:
        S = Q @ self.Z.T
        k = min(self.k, S.shape[1])
        nn = np.argpartition(-S, k - 1, axis=1)[:, :k]
        sims = np.take_along_axis(S, nn, axis=1)
        w = np.exp((sims - sims.max(axis=1, keepdims=True)) / self.temperature)
        w = w / w.sum(axis=1, keepdims=True)
        votes = np.zeros((len(Q), len(self.classes_)))
        np.add.at(votes, (np.repeat(np.arange(len(Q)), k), self.y[nn].ravel()), w.ravel())
        votes += self.smoothing
        return votes / votes.sum(axis=1, keepdims=True)


def eligible_classes(labels: pd.Series, min_speakers: int, speakers: pd.Series) -> list[str]:
    counts = speakers.groupby(labels).nunique()
    return sorted(counts[counts >= min_speakers].index)


class AccentModel:
    """Reduction + L1 head + one variety head per L1 + retrieval database + OOD threshold.

    `fit` receives recording vectors and the matching manifest rows. Class sets can be
    passed in (cross-validation uses the full-data class sets so that every fold
    predicts the same classes); otherwise they come from the rows given.
    """

    DISPLAY_COLUMNS = ["rec_id", "source", "l1", "birthplace_raw", "country", "sex", "age", "age_onset",
                       "variety_country", "variety_zone"]

    def __init__(self, cfg: dict, encoder: str = "", layer: int = -1):
        self.cfg = cfg
        self.encoder, self.layer = encoder, layer
        kc = cfg["knn"]
        self.knn_args = dict(k=kc["k"], temperature=kc["temperature"], smoothing=kc["smoothing"])
        self.variety_col = "variety_zone" if cfg["variety"]["level"] == "zone" else "variety_country"

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, meta: pd.DataFrame, l1_classes: list[str] | None = None,
            variety_classes: dict[str, list[str]] | None = None) -> "AccentModel":
        meta = meta.reset_index(drop=True)
        lab = self.cfg["labels"]
        if l1_classes is None:
            l1_classes = eligible_classes(meta["l1"], lab["min_speakers_l1"], meta["speaker_id"])
        if variety_classes is None:
            variety_classes = variety_class_sets(meta, l1_classes, self.variety_col, lab["min_speakers_variety"])
        self.l1_classes = list(l1_classes)

        self.reducer = Reducer(self.cfg["reduce"]["steps"]).fit(X, meta["l1"].to_numpy())
        Z = self.reducer.transform(X)

        vote = meta["l1"].isin(self.l1_classes).to_numpy() if self.cfg["knn"]["vote_min_speakers"] else np.ones(len(meta), bool)
        self.l1_head = KNNHead(**self.knn_args).fit(Z[vote], meta.loc[vote, "l1"].to_numpy())

        self.variety_heads: dict[str, KNNHead] = {}
        self.variety_counts: dict[str, dict[str, int]] = {}
        for l1 in self.l1_classes:
            rows = meta[meta["l1"] == l1]
            self.variety_counts[l1] = rows.groupby(self.variety_col)["speaker_id"].nunique().sort_values(ascending=False).to_dict()
            vset = variety_classes.get(l1, [])
            if len(vset) >= 2:
                m = (meta["l1"] == l1) & meta[self.variety_col].isin(vset)
                self.variety_heads[l1] = KNNHead(**self.knn_args).fit(Z[m.to_numpy()], meta.loc[m, self.variety_col].to_numpy())

        self.db_Z = Z
        self.db_meta = meta[[c for c in self.DISPLAY_COLUMNS if c in meta.columns]].copy()
        # nearest-neighbour cosine distance of every reference recording to the others
        S = Z @ Z.T
        np.fill_diagonal(S, -np.inf)
        self.db_nn_dist = 1.0 - S.max(axis=1)
        self.ood_threshold = float(np.percentile(self.db_nn_dist, self.cfg["predict"]["ood_percentile"]))
        return self

    # ------------------------------------------------------------------ predict
    def l1_proba_windows(self, win_X: np.ndarray) -> np.ndarray:
        return self.l1_head.predict_proba(self.reducer.transform(win_X))

    def predict_recordings(self, win_X: np.ndarray, win_group: np.ndarray, n_groups: int) -> np.ndarray:
        """P(L1) per recording from its windows (mean of window log-probabilities)."""
        return aggregate_windows(np.log(self.l1_proba_windows(win_X)), win_group, n_groups)

    def predict(self, win_X: np.ndarray, top: int = 5, n_nearest: int = 5) -> dict:
        """Full result for one query recording given its window vectors (n_windows, dim)."""
        Zw = self.reducer.transform(win_X)
        Pw = self.l1_head.predict_proba(Zw)
        p = aggregate_windows(np.log(Pw), np.zeros(len(Zw), int), 1)[0]
        classes = self.l1_head.classes_
        order = np.argsort(-p)
        top1 = classes[order[0]]
        agree = int((Pw.argmax(axis=1) == order[0]).sum())

        q = self.reducer.transform(win_X.mean(axis=0, keepdims=True))[0]
        sims = self.db_Z @ q
        nn = np.argsort(-sims)[:n_nearest]
        nn_dist = float(1.0 - sims[nn[0]])
        nearest = []
        for i in nn:
            row = self.db_meta.iloc[i].to_dict()
            row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
            row["cos"] = float(sims[i])
            nearest.append(row)

        variety = self._variety(top1, Zw, float(p[order[0]]), top)

        reasons = []
        min_p = self.cfg["predict"]["min_top1_prob"]
        if p[order[0]] < min_p:
            reasons.append(f"top-1 probability {p[order[0]]:.2f} < {min_p}")
        if nn_dist > self.ood_threshold:
            reasons.append(f"nearest reference speaker at cosine distance {nn_dist:.3f}, beyond the "
                           f"{self.cfg['predict']['ood_percentile']}th percentile of the reference set ({self.ood_threshold:.3f})")
        return {
            "l1": [{"label": classes[i], "p": float(p[i])} for i in order[:top]],
            "variety": variety,
            "nearest": nearest,
            "windows": {"n": int(len(Zw)), "agree": agree, "label": top1},
            "confidence": {"status": "uncertain" if reasons else "ok", "reasons": reasons,
                           "top1_p": float(p[order[0]]), "nn_distance": nn_dist, "ood_threshold": self.ood_threshold},
        }

    def _variety(self, l1: str, Zw: np.ndarray, p_l1: float, top: int) -> dict:
        counts = self.variety_counts.get(l1, {})
        head = self.variety_heads.get(l1)
        out = {"given_l1": l1, "level": self.cfg["variety"]["level"], "counts": counts}
        if head is None:
            out["status"] = "insufficient"
            out["n_speakers"] = int(sum(counts.values()))
            return out
        pv = aggregate_windows(np.log(head.predict_proba(Zw)), np.zeros(len(Zw), int), 1)[0]
        order = np.argsort(-pv)[:top]
        out["status"] = "ok"
        out["items"] = [{"label": head.classes_[i], "p": float(pv[i]), "p_joint": float(pv[i] * p_l1),
                         "n": int(counts.get(head.classes_[i], 0))} for i in order]
        return out


def variety_class_sets(meta: pd.DataFrame, l1_classes: list[str], col: str, min_speakers: int) -> dict[str, list[str]]:
    out = {}
    for l1 in l1_classes:
        rows = meta[(meta["l1"] == l1) & meta[col].notna()]
        out[l1] = eligible_classes(rows[col], min_speakers, rows["speaker_id"])
    return out
