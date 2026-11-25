"""Manifest pieces on three real archive files (skipped when the archive is not downloaded)."""

import pandas as pd
import pytest

from accent_id.labels import Geography, L1Aliases
from accent_id.manifest import _measure, apply_labels

from .conftest import have_saa

FILES = ["spanish30", "english1", "arabic50"]
pytestmark = pytest.mark.skipif(not have_saa(*FILES), reason="Speech Accent Archive not downloaded")


def test_measure_real_files(cfg):
    for name in FILES:
        res = _measure((name, f"data/raw/saa/recordings/recordings/{name}.mp3", None, None, cfg["audio"], cfg["vad"]))
        assert res["error"] is None
        assert 10 < res["duration_s"] < 120
        assert 5 < res["speech_s"] <= res["duration_s"]
        assert res["n_vad_segments"] >= 1


def test_apply_labels_logs_changes(cfg):
    raw = pd.DataFrame(
        {
            "rec_id": ["a", "b", "c", "d"],
            "l1_raw": ["Spanish", "filipino", "synthesized", "english"],
            "country_raw": ["argentina", "philippines", "", "virginia"],
            "birthplace_raw": ["tandil, argentina", "manila, philippines", "", "arlington, virginia"],
            "sex_raw": ["male", "famale", "female", "female"],
        }
    )
    df, log = apply_labels(raw, L1Aliases.from_yaml(cfg["labels"]["aliases_file"]), Geography.from_yaml(cfg["labels"]["zones_file"]))
    assert list(df["rec_id"]) == ["a", "b", "d"]
    assert list(df["l1"]) == ["spanish", "tagalog", "english"]
    assert list(df["variety_zone"]) == ["Rioplatense", "philippines", "usa/south"]
    assert list(df["sex"]) == ["male", "female", "female"]
    kinds = set(log["kind"])
    assert {"l1_merge", "excluded_l1", "country_alias", "sex_fix"} <= kinds
