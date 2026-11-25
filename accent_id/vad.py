"""Voice activity detection with Silero VAD (runs locally, weights ship with the pip package)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        import silero_vad

        _MODEL = silero_vad.load_silero_vad()
    return _MODEL


@dataclass
class VadResult:
    speech: np.ndarray                 # concatenated speech samples
    segments: list[tuple[int, int]]    # (start, end) in samples of the input

    @property
    def n_segments(self) -> int:
        return len(self.segments)


def speech_segments(
    x: np.ndarray,
    sr: int = 16000,
    threshold: float = 0.5,
    min_speech_ms: int = 250,
    min_silence_ms: int = 100,
    speech_pad_ms: int = 30,
) -> list[tuple[int, int]]:
    import torch
    from silero_vad import get_speech_timestamps

    if sr not in (8000, 16000):
        raise ValueError("Silero VAD needs 8 or 16 kHz input")
    if x.size == 0:
        return []
    stamps = get_speech_timestamps(
        torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
        _model(),
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=False,
    )
    return [(int(s["start"]), int(s["end"])) for s in stamps]


def apply_vad(x: np.ndarray, sr: int, vad_cfg: dict) -> VadResult:
    segs = speech_segments(
        x,
        sr,
        threshold=vad_cfg["threshold"],
        min_speech_ms=vad_cfg["min_speech_ms"],
        min_silence_ms=vad_cfg["min_silence_ms"],
        speech_pad_ms=vad_cfg["speech_pad_ms"],
    )
    if not segs:
        return VadResult(np.zeros(0, dtype=np.float32), [])
    speech = np.concatenate([x[s:e] for s, e in segs]).astype(np.float32)
    return VadResult(speech, segs)
