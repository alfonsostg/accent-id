"""End-to-end smoke test on three archive files with the real encoder.

Builds a three-speaker reference set from the files, then runs `predict` through the
library and through the CLI. Skipped when the archive or the model weights are missing.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from accent_id.audio import prepare_speech, window_audio
from accent_id.cli import app
from accent_id.heads import AccentModel
from accent_id.predict import format_text, predict_file, to_json

from .conftest import SAA_AUDIO, have_saa

FILES = {"spanish30": "spanish", "english1": "english", "arabic50": "arabic"}
ENCODER, LAYER = "wavlm-base-plus", 6


def _weights_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return try_to_load_from_cache("microsoft/wavlm-base-plus", "config.json") is not None
    except Exception:
        return False


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not have_saa(*FILES), reason="Speech Accent Archive not downloaded"),
    pytest.mark.skipif(not _weights_cached(), reason="wavlm-base-plus weights not in the local HF cache"),
]


@pytest.fixture(scope="module")
def setup(cfg):
    from accent_id.encoders import load_encoder

    tcfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    tcfg["labels"] = dict(cfg["labels"], min_speakers_l1=1, min_speakers_variety=1)
    tcfg["knn"] = dict(cfg["knn"], k=2)
    enc = load_encoder(ENCODER, tcfg)
    vecs, rows = [], []
    for rec_id, l1 in FILES.items():
        speech, _, _ = prepare_speech(SAA_AUDIO / f"{rec_id}.mp3", tcfg)
        wavs, _ = window_audio(speech, tcfg)
        vecs.append(enc.embed_windows(wavs, [LAYER])[0].mean(axis=0))
        rows.append({"rec_id": rec_id, "speaker_id": rec_id, "source": "saa", "l1": l1, "birthplace_raw": "x, y",
                     "country": "y", "sex": "male", "age": 30.0, "age_onset": 10.0,
                     "variety_zone": "y", "variety_country": "y"})
    model = AccentModel(tcfg, ENCODER, LAYER).fit(np.stack(vecs), pd.DataFrame(rows))
    return tcfg, enc, model


def test_predict_library(setup):
    tcfg, enc, model = setup
    for rec_id, l1 in FILES.items():
        res = predict_file(SAA_AUDIO / f"{rec_id}.mp3", model, enc, tcfg, top=3)
        assert 0.99 < sum(x["p"] for x in res["l1"]) <= 1.0 + 1e-6
        assert res["nearest"][0]["rec_id"] == rec_id  # the file itself is in the reference set
        assert res["nearest"][0]["cos"] > 0.95
        assert res["l1"][0]["label"] == l1
        assert res["windows"]["n"] >= 3
        assert res["variety"]["status"] == "insufficient"  # one variety per L1
        text = format_text(res, tcfg)
        assert "Native language (L1)" in text and "Window agreement" in text
        json.loads(to_json(res))


def test_predict_cli_json(setup, tmp_path):
    _, _, model = setup
    joblib.dump(model, tmp_path / "model.joblib")
    result = CliRunner().invoke(app, ["predict", str(SAA_AUDIO / "spanish30.mp3"), "--model", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)  # warnings and progress bars go to stderr
    assert payload["l1"][0]["label"] == "spanish"
    assert payload["encoder"] == ENCODER and payload["layer"] == LAYER


def test_short_input_warns(setup, tmp_path):
    import soundfile as sf

    from accent_id.audio import load_audio

    tcfg, enc, model = setup
    x = load_audio(SAA_AUDIO / "english1.mp3")[: 8 * 16000]
    path = tmp_path / "short.wav"
    sf.write(path, x, 16000)
    res = predict_file(path, model, enc, tcfg)
    assert any("Only" in w for w in res["warnings"])
