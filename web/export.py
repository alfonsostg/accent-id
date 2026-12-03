"""Export the browser version of accent-id.

    uv run --extra web python web/export.py [--model models/wavlm-base-plus-L6] [--extra-test-file my.m4a ...]

Writes
  web/dist/    the files the web page loads (published):
                 wavlm_l6_pooled.onnx  WavLM-base-plus cut after layer 6, with mean+std pooling, fp32
                 silero_vad.onnx       Silero VAD (MIT), the ONNX build shipped with silero-vad
                 refdb.bin             reference vectors after z-score and L2 normalisation (float32)
                 refdb.json            everything else the page needs (scaler, heads, labels, settings)
  web/parity/  reference outputs of the Python pipeline for the browser check (never published;
               it holds decoded audio of the test files)

Every exported piece is checked against the Python pipeline before it is written.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from accent_id.audio import load_audio, window_audio
from accent_id.config import ROOT, load_config, resolve
from accent_id.encoders import load_encoder
from accent_id.labels import Geography, pretty_words, pretty_zone
from accent_id.predict import load_model, predict_file, reference_url
from accent_id.vad import speech_segments

DIST = ROOT / "web" / "dist"
PARITY = ROOT / "web" / "parity"
SAA = ROOT / "data" / "raw" / "saa" / "recordings" / "recordings"
TEST_FILES = [SAA / f"{n}.mp3" for n in ("spanish30", "english1", "arabic50", "mandarin10", "spanish96", "vietnamese17")]


class PooledEncoder(torch.nn.Module):
    """Raw 16 kHz waveform (1, n) -> mean and std over frames of the last kept layer (2 * hidden)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, wav):
        h = self.model(wav).last_hidden_state[0]
        return torch.cat([h.mean(0), h.std(0, unbiased=False)])


def export_encoder(enc, layer: int, path: Path) -> None:
    cut = copy.deepcopy(enc.model).cpu().eval()
    # hidden_states[layer] of the full model is the output of its first `layer` transformer layers
    cut.encoder.layers = cut.encoder.layers[:layer]
    dummy = torch.zeros(1, 96000)
    torch.onnx.export(PooledEncoder(cut).eval(), (dummy,), str(path), input_names=["wav"], output_names=["vec"],
                      dynamic_axes={"wav": {1: "n"}}, opset_version=17, dynamo=False)


def check_encoder(enc, layer: int, path: Path, cfg: dict) -> dict:
    import onnxruntime as ort

    from accent_id.audio import prepare_speech

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst_abs, worst_cos = 0.0, 1.0
    for f in TEST_FILES[:3]:
        speech, _, _ = prepare_speech(f, cfg)
        wavs, _ = window_audio(speech, cfg)
        ref = enc.embed_windows(wavs, [layer])[0]
        for w, r in zip(wavs, ref):
            o = sess.run(None, {"wav": w[None, :].astype(np.float32)})[0]
            worst_abs = max(worst_abs, float(np.abs(o - r).max()))
            worst_cos = min(worst_cos, float(o @ r / np.linalg.norm(o) / np.linalg.norm(r)))
    return {"max_abs_diff": worst_abs, "min_cosine": worst_cos}


def check_vad(cfg: dict) -> list[dict]:
    """Silero ONNX (used in the browser) against the JIT model (used in Python)."""
    import silero_vad

    onnx_model = silero_vad.load_silero_vad(onnx=True)
    v = cfg["vad"]
    out = []
    for f in TEST_FILES:
        if not f.exists():
            continue
        from accent_id.audio import loudness_normalize

        x = loudness_normalize(load_audio(f), 16000, cfg["audio"]["target_lufs"], cfg["audio"]["peak_limit"])
        jit = speech_segments(x, 16000, v["threshold"], v["min_speech_ms"], v["min_silence_ms"], v["speech_pad_ms"])
        onx = silero_vad.get_speech_timestamps(torch.from_numpy(x), onnx_model, threshold=v["threshold"], sampling_rate=16000,
                                               min_speech_duration_ms=v["min_speech_ms"],
                                               min_silence_duration_ms=v["min_silence_ms"], speech_pad_ms=v["speech_pad_ms"])
        onx = [(s["start"], s["end"]) for s in onx]
        out.append({"file": f.name, "segments_equal": jit == onx, "n_jit": len(jit), "n_onnx": len(onx),
                    "speech_jit_s": sum(e - s for s, e in jit) / 16000, "speech_onnx_s": sum(e - s for s, e in onx) / 16000})
    return out


def export_refdb(model, cfg: dict, geo: Geography) -> dict:
    meta = model.db_meta.reset_index(drop=True)
    Z = np.ascontiguousarray(model.db_Z, dtype=np.float32)
    scaler = model.reducer.fitted[0]
    assert model.reducer.steps == ["zscore"], "the browser port implements z-score only"

    vote = meta["l1"].isin(model.l1_classes).to_numpy() if cfg["knn"]["vote_min_speakers"] else np.ones(len(meta), bool)
    assert np.array_equal(model.l1_head.Z, Z[vote])
    l1_rows = np.flatnonzero(vote)

    variety = {}
    for l1, head in model.variety_heads.items():
        m = ((meta["l1"] == l1) & meta[model.variety_col].isin(head.classes_)).to_numpy()
        assert np.array_equal(head.Z, Z[m])
        variety[l1] = {"rows": np.flatnonzero(m).tolist(), "y": head.y.tolist(), "classes": head.classes_.tolist(),
                       "display": [pretty_zone(c, geo, l1) for c in head.classes_]}

    def opt(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v

    rows = []
    for r in meta.itertuples(index=False):
        d = r._asdict()
        rows.append({"rec_id": d["rec_id"], "l1": d["l1"],
                     "born": pretty_words(d.get("birthplace_raw") or d.get("country") or ""),
                     "sex": {"male": "M", "female": "F"}.get(d.get("sex"), "?"),
                     "onset": opt(d.get("age_onset")), "url": reference_url(d, cfg)})

    from pyloudnorm import Meter

    meter = Meter(cfg["audio"]["sample_rate"])
    filters = [{"name": name, "b": f.b.tolist(), "a": f.a.tolist(), "gain": float(f.passband_gain)}
               for name, f in meter._filters.items()]

    all_l1 = sorted(set(meta["l1"]) | set(model.l1_head.classes_))
    passage = ROOT / "data" / "raw" / "saa" / "reading-passage.txt"   # Speech Accent Archive, CC BY-NC-SA 4.0
    return {
        "Z": Z,
        "json": {
            "version": 1,
            "encoder": model.encoder, "layer": model.layer,
            "reading_passage": " ".join(passage.read_text(encoding="utf-8").split()) if passage.exists() else None,
            "n": int(Z.shape[0]), "d": int(Z.shape[1]),
            "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
            "l1": {"rows": l1_rows.tolist(), "y": model.l1_head.y.tolist(), "classes": model.l1_head.classes_.tolist()},
            "variety": variety,
            "variety_counts": {k: {z: int(n) for z, n in v.items()} for k, v in model.variety_counts.items()},
            "variety_display": {l1: {z: pretty_zone(z, geo, l1) for z in model.variety_counts.get(l1, {})}
                                for l1 in model.variety_counts},
            "l1_display": {l1: pretty_words(l1) for l1 in all_l1},
            "meta": rows,
            "ood_threshold": model.ood_threshold,
            "knn": {k: cfg["knn"][k] for k in ("k", "temperature", "smoothing")},
            "predict": cfg["predict"],
            "min_speakers_variety": cfg["labels"]["min_speakers_variety"],
            "front_end": {
                "sample_rate": cfg["audio"]["sample_rate"], "target_lufs": cfg["audio"]["target_lufs"],
                "peak_limit": cfg["audio"]["peak_limit"], "loudness_block_s": meter.block_size,
                "loudness_overlap": meter.overlap, "loudness_filters": filters,
                "vad": cfg["vad"], "windows": cfg["windows"],
                "max_seconds": cfg["audio"]["max_seconds"], "min_speech_warn_s": cfg["audio"]["min_speech_warn_s"],
                "recommended_speech_s": cfg["audio"]["recommended_speech_s"],
            },
        },
    }


def parity_reference(model, enc, cfg: dict) -> list[dict]:
    """Python outputs for the test files, with intermediate values, for the browser check."""
    import pyloudnorm

    from accent_id.vad import apply_vad

    PARITY.mkdir(parents=True, exist_ok=True)
    out = []
    for f in TEST_FILES:
        if not f.exists():
            print(f"  (skip {f.name}: not found)")
            continue
        x = load_audio(f)
        wav16 = PARITY / (f.stem + ".16k.wav")
        sf.write(wav16, x, 16000, subtype="FLOAT")
        lufs = pyloudnorm.Meter(16000).integrated_loudness(x.astype(np.float64))
        from accent_id.audio import loudness_normalize

        xn = loudness_normalize(x, 16000, cfg["audio"]["target_lufs"], cfg["audio"]["peak_limit"])
        res_vad = apply_vad(xn, 16000, cfg["vad"])
        speech = res_vad.speech[: int(cfg["audio"]["max_seconds"] * 16000)]
        wavs, bounds = window_audio(speech, cfg)
        V = enc.embed_windows(wavs, [model.layer])[0]
        res = predict_file(f, model, enc, cfg, top=10)
        out.append({
            "file": f.name, "wav16": wav16.name, "n_samples": int(len(x)), "lufs": float(lufs),
            "gain": float(np.max(np.abs(xn)) / max(np.max(np.abs(x)), 1e-12)),
            "segments": [list(s) for s in res_vad.segments], "speech_samples": int(len(speech)),
            "windows": [list(b) for b in bounds], "window_vectors": V.round(6).tolist(),
            "result": {"l1": res["l1"], "variety": {k: res["variety"].get(k) for k in ("given_l1", "status", "items")},
                       "nearest": [{"rec_id": n["rec_id"], "cos": n["cos"]} for n in res["nearest"]],
                       "windows": res["windows"], "confidence": res["confidence"]},
        })
        print(f"  {f.name}: {len(x) / 16000:.1f} s, LUFS {lufs:.2f}, {len(res_vad.segments)} segments, "
              f"{len(bounds)} windows, top-1 {res['l1'][0]['label']} {res['l1'][0]['p']:.3f}")
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/wavlm-base-plus-L6")
    ap.add_argument("--extra-test-file", action="append", default=[], metavar="AUDIO",
                    help="also include this recording in the parity reference (repeatable)")
    args = ap.parse_args()
    TEST_FILES.extend(Path(f).resolve() for f in args.extra_test_file)
    cfg = load_config()
    model = load_model(resolve(args.model))
    enc = load_encoder(model.encoder, cfg, device="cpu")
    geo = Geography.from_yaml(cfg["labels"]["zones_file"])
    DIST.mkdir(parents=True, exist_ok=True)

    print("1. encoder -> ONNX (fp32)")
    onnx_path = DIST / f"wavlm_l{model.layer}_pooled.onnx"
    export_encoder(enc, model.layer, onnx_path)
    chk = check_encoder(enc, model.layer, onnx_path, cfg)
    print(f"   ONNX vs PyTorch on real speech windows: max |diff| {chk['max_abs_diff']:.2e}, min cosine {chk['min_cosine']:.8f}")
    assert chk["min_cosine"] > 0.99999, "ONNX encoder does not match the PyTorch encoder"

    print("2. Silero VAD (ONNX) vs the JIT model the Python pipeline uses")
    import silero_vad

    shutil.copy2(Path(silero_vad.__file__).parent / "data" / "silero_vad.onnx", DIST / "silero_vad.onnx")
    for r in check_vad(cfg):
        print(f"   {r['file']:22s} segments equal: {r['segments_equal']}  "
              f"({r['n_jit']} vs {r['n_onnx']}; speech {r['speech_jit_s']:.2f} vs {r['speech_onnx_s']:.2f} s)")

    print("3. reference database")
    db = export_refdb(model, cfg, geo)
    db["Z"].astype("<f4").tofile(DIST / "refdb.bin")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in (onnx_path, DIST / "silero_vad.onnx", DIST / "refdb.bin")}
    db["json"]["files"] = files
    (DIST / "refdb.json").write_text(json.dumps(db["json"], separators=(",", ":")))
    for name, f in {**files, "refdb.json": {"bytes": (DIST / "refdb.json").stat().st_size}}.items():
        print(f"   {name:24s} {f['bytes'] / 1e6:8.1f} MB")

    print("4. parity reference (Python pipeline outputs)")
    ref = parity_reference(model, enc, cfg)
    (PARITY / "reference.json").write_text(json.dumps(ref))
    print(f"   wrote {PARITY.relative_to(ROOT)}/reference.json ({len(ref)} files)")


if __name__ == "__main__":
    main()
