"""Audio decoding (ffmpeg), loudness normalisation and windowing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".aac", ".opus", ".mp4"}


class AudioError(RuntimeError):
    pass


def check_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise AudioError("ffmpeg was not found on PATH. Install it (macOS: `brew install ffmpeg`).")
    return exe


def load_audio(
    path: str | Path,
    sr: int = 16000,
    start_s: float | None = None,
    duration_s: float | None = None,
) -> np.ndarray:
    """Decode any ffmpeg-readable file to mono float32 at ``sr`` Hz.

    Multichannel input goes through ffmpeg's default downmix (each channel at -3 dB).
    The absolute level does not matter, because loudness normalisation follows.
    """
    path = Path(path)
    if not path.exists():
        raise AudioError(f"File not found: {path}")
    cmd = [check_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error"]
    if start_s is not None:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", str(path)]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg could not decode {path}:\n{proc.stderr.decode(errors='replace').strip()}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise AudioError(f"No audio stream decoded from {path}")
    return audio


def loudness_normalize(x: np.ndarray, sr: int, target_lufs: float = -23.0, peak_limit: float = 0.99) -> np.ndarray:
    """Scale to ``target_lufs`` integrated loudness (ITU-R BS.1770).

    Input that is too short to measure (< 0.4 s) or silent is returned unchanged.
    If the gain would push the peak above ``peak_limit`` the gain is reduced, so the
    output never clips.
    """
    import pyloudnorm

    if x.size < int(0.4 * sr) or not np.any(x):
        return x
    meter = pyloudnorm.Meter(sr)
    loudness = meter.integrated_loudness(x.astype(np.float64))
    if not np.isfinite(loudness):
        return x
    gain = 10.0 ** ((target_lufs - loudness) / 20.0)
    peak = float(np.max(np.abs(x))) * gain
    if peak > peak_limit:
        gain *= peak_limit / peak
    return (x * gain).astype(np.float32)


def make_windows(n_samples: int, sr: int, length_s: float, hop_s: float, min_last_s: float) -> list[tuple[int, int]]:
    """Window boundaries (start, end) in samples.

    * Empty input gives no windows.
    * Input no longer than one window gives a single window over the whole input.
    * Otherwise all windows have full length. If the full windows leave at least
      ``min_last_s`` uncovered at the end, one more window aligned to the end of the
      input covers it. A shorter remainder is dropped.
    """
    win = int(round(length_s * sr))
    hop = int(round(hop_s * sr))
    min_last = int(round(min_last_s * sr))
    if win <= 0 or hop <= 0:
        raise ValueError("window length and hop must be positive")
    if n_samples <= 0:
        return []
    if n_samples <= win:
        return [(0, n_samples)]
    windows = [(s, s + win) for s in range(0, n_samples - win + 1, hop)]
    if n_samples - windows[-1][1] >= min_last:
        windows.append((n_samples - win, n_samples))
    return windows


def prepare_speech(
    path: str | Path,
    cfg: dict,
    start_s: float | None = None,
    end_s: float | None = None,
    max_speech_s: float | None = None,
):
    """The shared front end: decode -> 16 kHz mono -> loudness -> VAD -> speech only.

    Used by the manifest, by `embed` and by `predict`, so that reference and query
    audio go through the same steps. Returns (speech, duration_s, vad_result).
    """
    from accent_id.vad import apply_vad

    sr = cfg["audio"]["sample_rate"]
    dur = None if start_s is None or end_s is None else end_s - start_s
    x = load_audio(path, sr=sr, start_s=start_s, duration_s=dur)
    x = loudness_normalize(x, sr, cfg["audio"]["target_lufs"], cfg["audio"]["peak_limit"])
    res = apply_vad(x, sr, cfg["vad"])
    speech = res.speech
    if max_speech_s is not None:
        speech = speech[: int(max_speech_s * sr)]
    return speech, len(x) / sr, res


def window_audio(speech: np.ndarray, cfg: dict) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    sr = cfg["audio"]["sample_rate"]
    w = cfg["windows"]
    bounds = make_windows(len(speech), sr, w["length_s"], w["hop_s"], w["min_last_s"])
    return [speech[s:e] for s, e in bounds], bounds
