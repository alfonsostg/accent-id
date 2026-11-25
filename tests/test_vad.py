import numpy as np
import pytest

from accent_id.vad import apply_vad, speech_segments

from .conftest import SR, voiced_tone


def test_vad_keeps_tone_and_drops_silence(cfg):
    sil = np.zeros(int(1.5 * SR), dtype=np.float32)
    tone = voiced_tone(2.0)
    x = np.concatenate([sil, tone, sil])
    res = apply_vad(x, SR, cfg["vad"])
    assert res.n_segments >= 1
    pad = int(0.2 * SR)
    tone_start, tone_end = len(sil), len(sil) + len(tone)
    for s, e in res.segments:  # nothing detected in the silent parts
        assert s >= tone_start - pad and e <= tone_end + pad
    assert len(res.speech) / SR > 1.5  # most of the 2 s tone is kept


def test_vad_silence_only():
    assert speech_segments(np.zeros(3 * SR, dtype=np.float32), SR) == []


def test_vad_empty_input(cfg):
    res = apply_vad(np.zeros(0, dtype=np.float32), SR, cfg["vad"])
    assert res.n_segments == 0 and res.speech.size == 0


def test_vad_rejects_unsupported_rate():
    with pytest.raises(ValueError):
        speech_segments(np.zeros(44100, dtype=np.float32), 44100)
