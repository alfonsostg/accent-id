"""Create (if needed) and update the Hugging Face Space from space/dist/.

    uv run --with huggingface_hub python space/push.py [--repo alfstg/accent-id]

Uses the token stored by `hf auth login`. Run space/build.py first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

DIST = Path(__file__).resolve().parent / "dist"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="alfstg/accent-id")
    ap.add_argument("--message", default="Update accent-id Space")
    args = ap.parse_args()
    if not (DIST / "app.py").exists():
        raise SystemExit("space/dist is empty. Run `uv run python space/build.py` first.")
    api = HfApi()
    api.create_repo(args.repo, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)
    info = api.upload_folder(folder_path=DIST, repo_id=args.repo, repo_type="space",
                             commit_message=args.message, delete_patterns=["*"])
    print("pushed:", info.commit_url if hasattr(info, "commit_url") else info)
    host = args.repo.replace("/", "-").replace("_", "-").replace(".", "-").lower()
    print(f"Space page: https://huggingface.co/spaces/{args.repo}")
    print(f"App URL:    https://{host}.hf.space")


if __name__ == "__main__":
    main()
