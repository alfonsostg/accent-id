"""Fitting the final model, saving and loading it, and predicting one file."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np

from accent_id.config import resolve
from accent_id.heads import AccentModel
from accent_id.labels import Geography, pretty_words, pretty_zone


def model_dir(cfg: dict, encoder: str, layer: int) -> Path:
    return resolve(cfg["paths"]["models"]) / f"{encoder}-L{layer}"


def fit_model(cfg: dict, encoder: str, layer: int, exclude: list[str] | None = None, out: Path | None = None) -> Path:
    from accent_id.embed import EmbeddingCache
    from accent_id.evaluate import align_cache
    from accent_id.manifest import load_manifest

    cache = EmbeddingCache(cfg, encoder)
    rec_X, _, _, meta = align_cache(cache, load_manifest(cfg), layer)
    exclude = exclude or []
    unknown = sorted(set(exclude) - set(meta["rec_id"]))
    if unknown:
        raise ValueError(f"--exclude names unknown recordings: {unknown}")
    keep = ~meta["rec_id"].isin(exclude).to_numpy()
    model = AccentModel(cfg, encoder, layer).fit(rec_X[keep], meta[keep])
    out = Path(out) if out else model_dir(cfg, encoder, layer)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    info = {
        "encoder": encoder, "layer": layer, "hf_id": cfg["encoders"][encoder].get("hf_id"),
        "fingerprint": cache.log["fingerprint"], "date": date.today().isoformat(),
        "n_reference": int(keep.sum()), "excluded": exclude, "l1_classes": model.l1_classes,
        "variety_heads": {k: list(v.classes_) for k, v in model.variety_heads.items()},
        "reduce": cfg["reduce"]["steps"], "knn": cfg["knn"], "ood_threshold": model.ood_threshold,
    }
    (out / "info.json").write_text(json.dumps(info, indent=2))
    return out


def load_model(path: Path) -> AccentModel:
    path = Path(path)
    if not (path / "model.joblib").exists():
        raise FileNotFoundError(f"No fitted model in {path}. Run `accent-id fit` first.")
    return joblib.load(path / "model.joblib")


def predict_file(path: str | Path, model: AccentModel, encoder, cfg: dict, max_seconds: float | None = None,
                 top: int = 5, n_nearest: int | None = None) -> dict:
    from accent_id.audio import prepare_speech, window_audio

    path = Path(path)
    max_seconds = max_seconds if max_seconds is not None else cfg["audio"]["max_seconds"]
    speech, duration, vad = prepare_speech(path, cfg)
    sr = cfg["audio"]["sample_rate"]
    total_speech = len(speech) / sr
    if total_speech == 0:
        raise ValueError(f"No speech detected in {path} (duration {duration:.1f} s).")
    truncated = total_speech > max_seconds
    speech = speech[: int(max_seconds * sr)]
    wavs, _ = window_audio(speech, cfg)
    V = encoder.embed_windows(wavs, [model.layer])[0]
    res = model.predict(V, top=top, n_nearest=n_nearest or cfg["predict"]["nearest"])
    for nb in res["nearest"]:
        nb["url"] = reference_url(nb, cfg)

    warnings = []
    if total_speech < cfg["audio"]["min_speech_warn_s"]:
        warnings.append(f"Only {total_speech:.1f} s of speech after VAD. Results are unreliable below "
                        f"{cfg['audio']['min_speech_warn_s']} s; about {cfg['audio']['recommended_speech_s']} s is recommended.")
    if truncated:
        warnings.append(f"Speech truncated to the first {max_seconds:.0f} s of {total_speech:.1f} s (--max-seconds).")
    res.update({
        "file": str(path), "duration_s": duration, "speech_s": len(speech) / sr, "speech_total_s": total_speech,
        "encoder": model.encoder, "layer": model.layer, "warnings": warnings,
    })
    return res


def reference_url(row: dict, cfg: dict) -> str | None:
    """Link to the reference recording on its source's website, where one exists."""
    links = cfg.get("links") or {}
    if row.get("source") == "saa" and row["rec_id"] not in set(links.get("saa_no_page") or []):
        return links["saa_sample_url"].format(rec_id=row["rec_id"])
    return None


def format_text(res: dict, cfg: dict) -> str:
    geo = Geography.from_yaml(cfg["labels"]["zones_file"])
    L = []
    for w in res["warnings"]:
        L.append(f"WARNING: {w}")
    if res["warnings"]:
        L.append("")
    L.append(f"Speech analysed: {res['speech_s']:.1f} s ({res['windows']['n']} windows), "
             f"encoder {res['encoder']} L{res['layer']}")
    L.append("")
    L.append("Native language (L1)")
    for i, item in enumerate(res["l1"], 1):
        L.append(f"  {i}. {pretty_words(item['label']):<14}{item['p']:.2f}")
    L.append("")

    v = res["variety"]
    l1_name = pretty_words(v["given_l1"])
    if v["status"] == "ok":
        names = [pretty_zone(it["label"], geo, v["given_l1"]) for it in v["items"]]
        width = max(24, max(len(n) for n in names) + 2)
        L.append(f"{'Variety (given ' + l1_name + ')':<{width + 8}}reference speakers")
        for i, (it, name) in enumerate(zip(v["items"], names), 1):
            L.append(f"  {i}. {name:<{width}}{it['p']:.2f}    n={it['n']}")
    else:
        counts = ", ".join(f"{pretty_zone(k, geo, v['given_l1'])} {n}" for k, n in list(v["counts"].items())[:6])
        L.append(f"Variety: insufficient reference data for {l1_name} (n={v['n_speakers']}: {counts}; "
                 f"needs at least two varieties with ≥ {cfg['labels']['min_speakers_variety']} speakers)")
    L.append("")

    L.append("Nearest reference speakers")
    rows = []
    for nb in res["nearest"]:
        sex = {"male": "M", "female": "F"}.get(nb.get("sex"), "?")
        onset = nb.get("age_onset")
        onset_s = f"onset {onset:g}" if onset is not None else "onset ?"
        rows.append((nb["rec_id"], pretty_words(nb.get("l1")), pretty_words(nb.get("birthplace_raw") or nb.get("country") or "?"),
                     sex, onset_s, f"cos {nb['cos']:.2f}"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        L.append("  " + "   ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    L.append("")
    w = res["windows"]
    L.append(f"Window agreement: {w['agree']}/{w['n']} windows → {pretty_words(w['label'])}")
    c = res["confidence"]
    if c["status"] == "ok":
        L.append("Confidence: OK")
    else:
        L.append("Confidence: UNCERTAIN")
        for r in c["reasons"]:
            L.append(f"  - {r}")
    return "\n".join(L)


def to_json(res: dict) -> str:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, float) and np.isnan(o):
            return None
        return str(o)

    return json.dumps(res, indent=2, default=default, ensure_ascii=False)
