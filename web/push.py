"""Upload web/dist/ to the Hugging Face model repository that the demo page loads from.

    uv run --extra web --with huggingface_hub python web/push.py [--repo alfstg/accent-id-web]

Prints the commit to pin in the page (data-assets="https://huggingface.co/<repo>/resolve/<commit>/").
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

WEB = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="alfstg/accent-id-web")
    ap.add_argument("--message", default="Update accent-id browser files")
    args = ap.parse_args()
    dist = WEB / "dist"
    names = ["wavlm_l6_pooled.onnx", "silero_vad.onnx", "refdb.bin", "refdb.json"]
    missing = [n for n in names if not (dist / n).exists()]
    if missing:
        raise SystemExit(f"missing in web/dist: {missing}. Run web/export.py first.")
    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            shutil.copy2(dist / n, Path(tmp) / n)
        shutil.copy2(WEB / "MODEL_CARD.md", Path(tmp) / "README.md")
        info = api.upload_folder(folder_path=tmp, repo_id=args.repo, repo_type="model", commit_message=args.message)
    sha = info.oid
    print(f"commit {sha}")
    print(f'data-assets="https://huggingface.co/{args.repo}/resolve/{sha}/"')


if __name__ == "__main__":
    main()
