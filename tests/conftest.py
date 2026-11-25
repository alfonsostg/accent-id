import numpy as np
import pytest

from accent_id.config import ROOT, load_config

SR = 16000
SAA_AUDIO = ROOT / "data" / "raw" / "saa" / "recordings" / "recordings"


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def voiced_tone(seconds: float, sr: int = SR, f0: float = 120.0) -> np.ndarray:
    """Vowel-like harmonic complex with formant weighting and 4 Hz syllable modulation.

    Silero VAD correctly rejects a pure sine as non-speech, so the VAD test uses this
    signal as its "tone".
    """
    t = np.arange(int(seconds * sr)) / sr
    f = f0 + 15 * np.sin(2 * np.pi * 3 * t)
    phase = 2 * np.pi * np.cumsum(f) / sr
    sig = np.zeros_like(t)
    for h in range(1, 30):
        weight = sum(np.exp(-(((h * f0) - F) / B) ** 2) for F, B in [(700, 130), (1200, 150), (2600, 200)])
        sig += weight * np.sin(h * phase) / np.sqrt(h)
    sig = 0.3 * sig / np.abs(sig).max() * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t))
    return sig.astype(np.float32)


def have_saa(*names: str) -> bool:
    return all((SAA_AUDIO / f"{n}.mp3").exists() for n in names)
