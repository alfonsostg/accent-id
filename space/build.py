"""Assemble the Hugging Face Space folder in space/dist/.

    uv run python space/build.py [--model models/wavlm-base-plus-L6]

The folder holds the app, the accent_id package, the configs and the fitted model.
It does not hold any audio. Push it with `space/push.py` (or the `hf upload` command).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
DIST = SPACE / "dist"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/wavlm-base-plus-L6")
    args = ap.parse_args()
    model = ROOT / args.model
    if not (model / "model.joblib").exists():
        raise SystemExit(f"{model}/model.joblib not found. Run `accent-id fit` first.")

    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True)
    for name in ("app.py", "requirements.txt", "packages.txt", "README.md"):
        shutil.copy2(SPACE / name, DIST / name)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "accent_id", DIST / "accent_id", ignore=ignore)
    shutil.copytree(ROOT / "config", DIST / "config", ignore=ignore)
    # The paragraph the reference speakers read (Speech Accent Archive, CC BY-NC-SA 4.0).
    passage = ROOT / "data" / "raw" / "saa" / "reading-passage.txt"
    if passage.exists():
        (DIST / "assets").mkdir()
        shutil.copy2(passage, DIST / "assets" / "reading-passage.txt")
    else:
        print(f"note: {passage.relative_to(ROOT)} not found; the app will not show the Stella paragraph")
    dest = DIST / "models" / "wavlm-base-plus-L6"
    dest.mkdir(parents=True)
    for name in ("model.joblib", "info.json"):
        shutil.copy2(model / name, dest / name)

    audio = [p for p in DIST.rglob("*") if p.suffix.lower() in {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm"}]
    assert not audio, f"audio files must not ship: {audio}"
    size = sum(p.stat().st_size for p in DIST.rglob("*") if p.is_file()) / 1e6
    print(f"Built {DIST.relative_to(ROOT)} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
