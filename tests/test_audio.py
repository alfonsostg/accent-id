import subprocess

import numpy as np
import pytest
import soundfile as sf

from accent_id.audio import AudioError, load_audio, loudness_normalize

from .conftest import SR


def _dominant_freq(x: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / sr)[np.argmax(spec)]


@pytest.fixture
def stereo_wav(tmp_path):
    sr_in, dur = 44100, 2.0
    t = np.arange(int(sr_in * dur)) / sr_in
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.5 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "tone.wav"
    sf.write(path, np.stack([left, right], axis=1), sr_in, subtype="PCM_16")
    return path, dur


def test_decode_resamples_and_downmixes(stereo_wav):
    path, dur = stereo_wav
    x = load_audio(path, sr=SR)
    assert x.dtype == np.float32 and x.ndim == 1
    assert abs(len(x) - dur * SR) <= 2
    assert abs(_dominant_freq(x, SR) - 440) < 2
    assert 0.4 < np.max(np.abs(x)) < 0.75  # ffmpeg downmix: 2 x 0.5 at -3 dB = 0.707


def test_decode_segment(stereo_wav):
    path, _ = stereo_wav
    x = load_audio(path, sr=SR, start_s=0.5, duration_s=1.0)
    assert abs(len(x) - SR) <= 2


@pytest.mark.parametrize(
    "ext,codec",
    [("mp3", "libmp3lame"), ("m4a", "aac"), ("ogg", "libvorbis"), ("flac", "flac"), ("webm", "libopus")],
)
def test_decode_formats(stereo_wav, tmp_path, ext, codec):
    src, dur = stereo_wav
    dst = tmp_path / f"tone.{ext}"
    proc = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:a", codec, str(dst)], capture_output=True)
    if proc.returncode != 0:
        pytest.skip(f"this ffmpeg build cannot encode {codec}")
    x = load_audio(dst, sr=SR)
    assert abs(len(x) / SR - dur) < 0.1  # lossy codecs add padding
    assert abs(_dominant_freq(x, SR) - 440) < 5


def test_decode_missing_file(tmp_path):
    with pytest.raises(AudioError):
        load_audio(tmp_path / "nope.wav")


def test_loudness_normalize_reaches_target():
    import pyloudnorm

    rng = np.random.default_rng(0)
    x = (0.02 * rng.standard_normal(3 * SR)).astype(np.float32)
    y = loudness_normalize(x, SR, target_lufs=-23.0, peak_limit=0.99)
    assert abs(pyloudnorm.Meter(SR).integrated_loudness(y.astype(np.float64)) + 23.0) < 0.5


def test_loudness_normalize_never_clips():
    x = np.zeros(2 * SR, dtype=np.float32)
    x[SR] = 0.5  # one spike in near-silence would need a huge gain
    x[: SR // 2] = 1e-4
    y = loudness_normalize(x, SR, target_lufs=-10.0, peak_limit=0.99)
    assert np.max(np.abs(y)) <= 0.99 + 1e-6


def test_loudness_normalize_passes_silence_and_short_input():
    silent = np.zeros(SR, dtype=np.float32)
    assert np.array_equal(loudness_normalize(silent, SR), silent)
    short = np.full(SR // 10, 0.1, dtype=np.float32)
    assert np.array_equal(loudness_normalize(short, SR), short)
