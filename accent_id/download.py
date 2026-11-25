"""Download of the Speech Accent Archive through the Kaggle CLI.

Credentials are configured by the user (``~/.kaggle``, or the KAGGLE_* environment
variables). This module only checks that they exist. It never reads or prints them.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
from pathlib import Path


class DownloadError(RuntimeError):
    pass


def kaggle_executable() -> str:
    exe = shutil.which("kaggle")
    if exe is None:
        raise DownloadError(
            "The `kaggle` command was not found on PATH. Install it (pip install kaggle) "
            "and configure your credentials, then run the command again."
        )
    return exe


def credentials_present() -> bool:
    """True if any of the credential locations the Kaggle CLI uses exists."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    cfg_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return (cfg_dir / "kaggle.json").exists() or (cfg_dir / "access_token").exists()


def _run(args: list[str]) -> str:
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise DownloadError(f"`{' '.join(args)}` failed:\n{proc.stderr.strip()}")
    return proc.stdout


def dataset_size_bytes(slug: str) -> int | None:
    """Size of the dataset archive as reported by `kaggle datasets list`."""
    owner, name = slug.split("/", 1)
    out = _run([kaggle_executable(), "datasets", "list", "--user", owner, "-s", name, "--csv"])
    lines = [ln for ln in out.splitlines() if not ln.startswith("Warning")]
    for row in csv.DictReader(io.StringIO("\n".join(lines))):
        if row.get("ref") == slug:
            return int(row["size"])
    return None


def download_dataset(slug: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [kaggle_executable(), "datasets", "download", slug, "-p", str(dest), "--unzip"],
        text=True,
    )
    if proc.returncode != 0:
        raise DownloadError(f"kaggle download of {slug} failed with exit code {proc.returncode}")
