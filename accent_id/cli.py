"""Command-line interface: ``accent-id``."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from accent_id import config as cfgmod

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Predict L1 and regional variety from English speech.")
data_app = typer.Typer(no_args_is_help=True, help="Download the reference data and build the manifest.")
app.add_typer(data_app, name="data")

console = Console()

ConfigOpt = typer.Option(None, "--config", "-c", help="YAML file that overrides config/default.yaml")


@data_app.command("download")
def data_download(config: Optional[Path] = ConfigOpt, yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask before large downloads")):
    """Download the Speech Accent Archive from Kaggle into data/raw/saa."""
    from accent_id import download as dl

    cfg = cfgmod.load_config(config)
    slug = cfg["download"]["kaggle_slug"]
    dest = cfgmod.resolve(cfg["paths"]["raw"]) / cfg["download"]["saa_subdir"]

    try:
        dl.kaggle_executable()
    except dl.DownloadError as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(1)
    if not dl.credentials_present():
        console.print(
            "[red]No Kaggle credentials found.[/red] Set them up yourself, as one of: "
            "~/.kaggle/kaggle.json, ~/.kaggle/access_token, KAGGLE_API_TOKEN, or "
            "KAGGLE_USERNAME + KAGGLE_KEY. Then run this command again."
        )
        raise typer.Exit(1)

    size = dl.dataset_size_bytes(slug)
    if size is None:
        console.print(f"[red]Dataset {slug} not found on Kaggle.[/red] Check the slug in the config.")
        raise typer.Exit(1)
    gb = size / 1e9
    console.print(f"{slug}: {gb:.2f} GB → {dest}")
    if gb > cfg["download"]["ask_above_gb"] and not yes:
        if not typer.confirm(f"The download is {gb:.2f} GB. Continue?"):
            raise typer.Exit(0)
    dl.download_dataset(slug, dest)
    console.print("[green]Done.[/green]")


@data_app.command("build-manifest")
def data_build_manifest(config: Optional[Path] = ConfigOpt):
    """Build data/manifest.parquet and print speakers per L1 and per variety."""
    from accent_id import manifest

    cfg = cfgmod.load_config(config)
    cfgmod.set_seeds(cfg["seed"])
    df = manifest.build_manifest(cfg, console=console)
    manifest.print_summary(df, cfg, console=console)


if __name__ == "__main__":
    app()
