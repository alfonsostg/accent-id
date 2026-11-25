"""Speaker-disjoint cross-validation.

Rules that keep the numbers honest:
* folds are built on speakers (StratifiedGroupKFold, groups = speaker_id), so all
  recordings and all windows of a speaker are in one fold;
* every reducer, head and threshold is fit inside `cross_validate` on the training rows of
  the fold only (tests/test_folds.py checks this);
* the class sets (L1s with >= min_speakers_l1, varieties with >= min_speakers_variety) come
  from the full data, so that every fold predicts the same classes. They depend on label
  counts only, never on features.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from accent_id.config import resolve
from accent_id.heads import AccentModel, eligible_classes, variety_class_sets


def make_folds(meta: pd.DataFrame, n_folds: int, seed: int, l1_classes: list[str]) -> np.ndarray:
    strat = meta["l1"].where(meta["l1"].isin(l1_classes), "_other").to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.full(len(meta), -1, dtype=int)
    for f, (_, test) in enumerate(sgkf.split(np.zeros(len(meta)), strat, groups=meta["speaker_id"].to_numpy())):
        folds[test] = f
    assert (folds >= 0).all()
    return folds


def align_cache(cache, manifest: pd.DataFrame, layer: int):
    """Recording vectors, window vectors and manifest rows in the same order.

    Returns rec_X (n_rec, d), win_X (n_win, d), win_rec (n_win,) row index into rec_X, meta.
    """
    idx = cache.rec_index
    meta = idx[["rec_id"]].merge(manifest, on="rec_id", how="left", validate="one_to_one")
    if meta["l1"].isna().any():
        missing = meta.loc[meta["l1"].isna(), "rec_id"].tolist()[:5]
        raise ValueError(f"Cached recordings missing from the manifest: {missing}. Re-run `embed --force`.")
    pos = pd.Series(np.arange(len(idx)), index=idx["rec_id"])
    win_rec = pos.loc[cache.win_index["rec_id"]].to_numpy()
    return cache.recordings(layer), cache.windows(layer), win_rec, meta


def cross_validate(rec_X, win_X, win_rec, meta, cfg, folds, l1_classes, variety_classes,
                   model_cls=AccentModel) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold P(L1) for every recording. Returns (P, classes)."""
    n_folds = int(folds.max()) + 1
    P, classes = None, None
    for f in range(n_folds):
        train = np.flatnonzero(folds != f)
        test = np.flatnonzero(folds == f)
        model = model_cls(cfg).fit(rec_X[train], meta.iloc[train], l1_classes, variety_classes)
        wmask = np.isin(win_rec, test)
        remap = np.full(len(rec_X), -1)
        remap[test] = np.arange(len(test))
        P_test = model.predict_recordings(win_X[wmask], remap[win_rec[wmask]], len(test))
        if P is None:
            classes = model.l1_head.classes_
            P = np.zeros((len(rec_X), len(classes)))
        assert np.array_equal(classes, model.l1_head.classes_)
        P[test] = P_test
    return P, classes


def l1_metrics(P: np.ndarray, classes: np.ndarray, y: np.ndarray, folds: np.ndarray, evaluate_mask: np.ndarray) -> dict:
    Pm, ym, fm = P[evaluate_mask], y[evaluate_mask], folds[evaluate_mask]
    yi = np.searchsorted(classes, ym)
    assert (classes[yi] == ym).all()
    rank = (Pm > Pm[np.arange(len(yi)), yi][:, None]).sum(axis=1)  # 0 = top-1
    pred = classes[Pm.argmax(axis=1)]
    per_fold = [float((rank[fm == f] == 0).mean()) for f in np.unique(fm)]
    counts = pd.Series(ym).value_counts()
    recall = {c: float((pred[ym == c] == c).mean()) for c in counts.index}
    return {
        "n_recordings": int(len(ym)),
        "n_classes": int(len(classes)),
        "top1": float((rank == 0).mean()),
        "top3": float((rank < 3).mean()),
        "macro_f1": float(f1_score(ym, pred, labels=classes, average="macro", zero_division=0)),
        "top1_per_fold": per_fold,
        "majority_baseline_top1": float(counts.iloc[0] / len(ym)),
        "majority_class": str(counts.index[0]),
        "chance_uniform": 1.0 / len(classes),
        "recall_per_class": recall,
        "n_per_class": counts.to_dict(),
    }


def run_l1_cv(cfg: dict, encoder: str, layer: int, console: Console | None = None, save: bool = True) -> dict:
    from accent_id.embed import EmbeddingCache
    from accent_id.manifest import load_manifest

    console = console or Console()
    cache = EmbeddingCache(cfg, encoder)
    rec_X, win_X, win_rec, meta = align_cache(cache, load_manifest(cfg), layer)
    lab = cfg["labels"]
    l1_classes = eligible_classes(meta["l1"], lab["min_speakers_l1"], meta["speaker_id"])
    vcol = "variety_zone" if cfg["variety"]["level"] == "zone" else "variety_country"
    variety_classes = variety_class_sets(meta, l1_classes, vcol, lab["min_speakers_variety"])
    folds = make_folds(meta, cfg["evaluate"]["n_folds"], cfg["seed"], l1_classes)
    P, classes = cross_validate(rec_X, win_X, win_rec, meta, cfg, folds, l1_classes, variety_classes)
    mask = meta["l1"].isin(l1_classes).to_numpy()
    m = l1_metrics(P, classes, meta["l1"].to_numpy(), folds, mask)
    m.update({"encoder": encoder, "layer": layer, "reduce": cfg["reduce"]["steps"], "knn": cfg["knn"],
              "n_folds": cfg["evaluate"]["n_folds"], "date": date.today().isoformat()})
    print_l1_metrics(m, console)
    if save:
        out = resolve(cfg["paths"]["reports"]) / f"cv_l1_{encoder}_L{layer}.json"
        out.write_text(json.dumps(m, indent=2))
        console.print(f"Saved {out.relative_to(resolve('.'))}")
    return m


def print_l1_metrics(m: dict, console: Console) -> None:
    sd = np.std(m["top1_per_fold"])
    console.print(
        f"\n[bold]{m['encoder']} L{m['layer']}, kNN (k={m['knn']['k']}), reduction {'+'.join(m['reduce'])}, "
        f"{m['n_folds']}-fold speaker-disjoint CV[/bold]\n"
        f"{m['n_recordings']} test speakers in {m['n_classes']} L1 classes (≥ min_speakers_l1)\n"
        f"  top-1 accuracy  {m['top1']:.3f}  (per fold {', '.join(f'{x:.3f}' for x in m['top1_per_fold'])}; sd {sd:.3f})\n"
        f"  top-3 accuracy  {m['top3']:.3f}\n"
        f"  macro-F1        {m['macro_f1']:.3f}\n"
        f"  baselines       majority class ({m['majority_class']}) {m['majority_baseline_top1']:.3f}, "
        f"uniform chance {m['chance_uniform']:.3f}"
    )
    t = Table(title="Recall per L1", title_justify="left", show_edge=False, pad_edge=False)
    for col in ("L1", "n", "recall", "L1 ", "n ", "recall "):
        t.add_column(col, justify="right" if col.strip() != "L1" else "left")
    items = sorted(m["recall_per_class"].items(), key=lambda kv: -m["n_per_class"][kv[0]])
    half = (len(items) + 1) // 2
    for i in range(half):
        a = items[i]
        row = [a[0], str(m["n_per_class"][a[0]]), f"{a[1]:.2f}"]
        if i + half < len(items):
            b = items[i + half]
            row += [b[0], str(m["n_per_class"][b[0]]), f"{b[1]:.2f}"]
        else:
            row += ["", "", ""]
        t.add_row(*row)
    console.print(t)
