"""Embedding of the reference recordings, cached per encoder and layer.

Layout of cache/{encoder}/:
    index.parquet            one row per recording: rec_id, row, n_windows, speech_s
    {layer}.npy              (n_recordings, dim) float32, mean of the window vectors
    windows/index.parquet    one row per window: rec_id, row, win, start_s, end_s (in speech time)
    windows/{layer}.npy      (n_windows, dim) float16
    embed_log.json           timings, device and a fingerprint of the front-end settings

Work is checkpointed in shards, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console

from accent_id.config import resolve


def cache_dir(cfg: dict, encoder: str) -> Path:
    return resolve(cfg["paths"]["cache"]) / encoder


def fingerprint(cfg: dict, encoder: str) -> str:
    """Hash of every setting that changes the cached vectors."""
    relevant = {k: cfg[k] for k in ("audio", "vad", "windows")}
    relevant["audio"] = {k: v for k, v in relevant["audio"].items() if k in ("sample_rate", "target_lufs", "peak_limit")}
    relevant["encoder"] = cfg["encoders"][encoder]
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:16]


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _prepare(job: tuple):
    from accent_id.audio import prepare_speech

    rec_id, path, start_s, end_s, cfg = job
    t0 = time.perf_counter()
    try:
        speech, dur, _ = prepare_speech(resolve(path), cfg, start_s, end_s)
        return rec_id, speech, dur, time.perf_counter() - t0, None
    except Exception as err:
        return rec_id, None, 0.0, time.perf_counter() - t0, repr(err)


def _opt(v):
    return None if v is None or pd.isna(v) else float(v)


def run_embed(cfg: dict, encoder_name: str, layers="all", force: bool = False, console: Console | None = None,
              manifest: pd.DataFrame | None = None) -> Path:
    from accent_id.audio import window_audio
    from accent_id.encoders import load_encoder
    from accent_id.manifest import load_manifest

    console = console or Console()
    out = cache_dir(cfg, encoder_name)
    fp = fingerprint(cfg, encoder_name)
    if (out / "index.parquet").exists() and not force:
        log = json.loads((out / "embed_log.json").read_text())
        if log.get("fingerprint") != fp:
            console.print(f"[yellow]{out} was built with different front-end settings. Use --force to rebuild.[/yellow]")
        else:
            console.print(f"{out} exists (layers {log['layers'][0]}..{log['layers'][-1]}); nothing to do. Use --force to rebuild.")
        return out
    if force and out.exists():
        shutil.rmtree(out)

    mf = manifest if manifest is not None else load_manifest(cfg)
    t_load = time.perf_counter()
    enc = load_encoder(encoder_name, cfg)
    layer_ids = enc.layer_ids(layers)
    t_load = time.perf_counter() - t_load
    console.print(f"{encoder_name}: {len(layer_ids)} layers, {enc.dim} dims per layer, device {enc.device} "
                  f"(model load {t_load:.1f} s)")

    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    meta_path = shard_dir / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != {"fingerprint": fp, "layers": layer_ids, "n": len(mf)}:
        raise RuntimeError(f"{shard_dir} holds shards from another configuration. Delete it or use --force.")
    meta_path.write_text(json.dumps({"fingerprint": fp, "layers": layer_ids, "n": len(mf)}))

    size = cfg["embed"]["shard_size"]
    wdtype = np.dtype(cfg["embed"]["window_dtype"])
    timing = {"prepare_cpu_s": 0.0, "encoder_s": 0.0, "audio_s": 0.0, "speech_s": 0.0, "windowed_s": 0.0}
    errors = []
    t_wall = time.perf_counter()
    rows = list(mf.itertuples(index=False))
    with ProcessPoolExecutor(max_workers=cfg["embed"]["workers"], initializer=_init_worker) as pool:
        for s_idx, start in enumerate(range(0, len(rows), size)):
            shard_path = shard_dir / f"{s_idx:04d}.npz"
            if shard_path.exists():
                continue
            chunk = rows[start:start + size]
            jobs = [(r.rec_id, r.path, _opt(r.start_s), _opt(r.end_s), cfg) for r in chunk]
            win_vecs, rec_vecs, win_rows, rec_rows = [], [], [], []
            t_shard = time.perf_counter()
            for rec_id, speech, dur, t_prep, err in pool.map(_prepare, jobs, chunksize=2):
                timing["prepare_cpu_s"] += t_prep
                if err is not None or speech is None or speech.size == 0:
                    errors.append({"rec_id": rec_id, "error": err or "no speech after VAD"})
                    continue
                wavs, bounds = window_audio(speech, cfg)
                t0 = time.perf_counter()
                v = enc.embed_windows(wavs, layer_ids)  # (L, n_w, D)
                timing["encoder_s"] += time.perf_counter() - t0
                timing["audio_s"] += dur
                timing["speech_s"] += len(speech) / enc.sample_rate
                timing["windowed_s"] += sum(e - s for s, e in bounds) / enc.sample_rate
                win_vecs.append(v.astype(wdtype))
                rec_vecs.append(v.mean(axis=1))
                sr = enc.sample_rate
                win_rows += [{"rec_id": rec_id, "win": i, "start_s": s / sr, "end_s": e / sr} for i, (s, e) in enumerate(bounds)]
                rec_rows.append({"rec_id": rec_id, "n_windows": len(bounds), "speech_s": len(speech) / sr})
            np.savez(shard_path, win=np.concatenate(win_vecs, axis=1), rec=np.stack(rec_vecs, axis=1),
                     win_rows=json.dumps(win_rows), rec_rows=json.dumps(rec_rows))
            done = min(start + size, len(rows))
            console.print(f"  shard {s_idx}: {len(rec_rows)} recordings in {time.perf_counter() - t_shard:.1f} s "
                          f"({done}/{len(rows)})")

    _merge_shards(out, shard_dir, layer_ids)
    wall = time.perf_counter() - t_wall
    log = {
        "encoder": encoder_name, "hf_id": cfg["encoders"][encoder_name].get("hf_id"), "device": enc.device,
        "layers": layer_ids, "dim": enc.dim, "fingerprint": fp, "n_recordings": len(rows) - len(errors),
        "errors": errors, "model_load_s": round(t_load, 1), "wall_s": round(wall, 1),
        **{k: round(v, 1) for k, v in timing.items()},
        "encoder_realtime_factor": round(timing["windowed_s"] / max(timing["encoder_s"], 1e-9), 1),
    }
    (out / "embed_log.json").write_text(json.dumps(log, indent=2))
    shutil.rmtree(shard_dir)
    console.print(f"Done in {wall / 60:.1f} min. Encoder time {timing['encoder_s'] / 60:.1f} min for "
                  f"{timing['windowed_s'] / 3600:.1f} h of windowed audio ({log['encoder_realtime_factor']}x real time). "
                  f"Decode + VAD {timing['prepare_cpu_s'] / 60:.1f} CPU-min in {cfg['embed']['workers']} workers.")
    if errors:
        console.print(f"[red]{len(errors)} recordings failed:[/red] {errors[:5]}")
    return out


def _merge_shards(out: Path, shard_dir: Path, layer_ids: list[int]) -> None:
    shards = sorted(shard_dir.glob("*.npz"))
    win_rows, rec_rows, wins, recs = [], [], [], []
    for p in shards:
        z = np.load(p)
        wins.append(z["win"])
        recs.append(z["rec"])
        win_rows += json.loads(str(z["win_rows"]))
        rec_rows += json.loads(str(z["rec_rows"]))
    win = np.concatenate(wins, axis=1)
    rec = np.concatenate(recs, axis=1)
    (out / "windows").mkdir(parents=True, exist_ok=True)
    for i, layer in enumerate(layer_ids):
        np.save(out / f"{layer}.npy", rec[i].astype(np.float32))
        np.save(out / "windows" / f"{layer}.npy", win[i])
    rec_df = pd.DataFrame(rec_rows)
    rec_df.insert(1, "row", np.arange(len(rec_df)))
    rec_df.to_parquet(out / "index.parquet", index=False)
    win_df = pd.DataFrame(win_rows)
    win_df.insert(1, "row", np.arange(len(win_df)))
    win_df.to_parquet(out / "windows" / "index.parquet", index=False)


class EmbeddingCache:
    """Read access to cache/{encoder}: recording and window vectors for one layer."""

    def __init__(self, cfg: dict, encoder: str):
        self.dir = cache_dir(cfg, encoder)
        if not (self.dir / "index.parquet").exists():
            raise FileNotFoundError(f"No cache at {self.dir}. Run `accent-id embed --encoder {encoder}` first.")
        self.log = json.loads((self.dir / "embed_log.json").read_text())
        if self.log["fingerprint"] != fingerprint(cfg, encoder):
            raise RuntimeError(f"{self.dir} was built with different audio/VAD/window/encoder settings. "
                               f"Rebuild with `accent-id embed --encoder {encoder} --force`.")
        self.rec_index = pd.read_parquet(self.dir / "index.parquet")
        self.win_index = pd.read_parquet(self.dir / "windows" / "index.parquet")
        self.layers = self.log["layers"]

    def recordings(self, layer: int) -> np.ndarray:
        return np.load(self.dir / f"{self._check(layer)}.npy")

    def windows(self, layer: int) -> np.ndarray:
        return np.load(self.dir / "windows" / f"{self._check(layer)}.npy").astype(np.float32)

    def _check(self, layer: int) -> int:
        if layer not in self.layers:
            raise ValueError(f"Layer {layer} is not cached; cached layers: {self.layers}")
        return layer
