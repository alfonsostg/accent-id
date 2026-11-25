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


@app.command("embed")
def embed(
    encoder: str = typer.Option("wavlm-base-plus", "--encoder", "-e"),
    layers: str = typer.Option("all", "--layers", help='"all" or a comma-separated list, e.g. 4,6,8'),
    force: bool = typer.Option(False, "--force", help="Rebuild the cache even if it exists"),
    config: Optional[Path] = ConfigOpt,
):
    """Embed every manifest recording with ENCODER and cache all requested layers."""
    from accent_id.embed import run_embed

    cfg = cfgmod.load_config(config)
    cfgmod.set_seeds(cfg["seed"])
    layer_arg = "all" if layers == "all" else [int(x) for x in layers.split(",")]
    run_embed(cfg, encoder, layer_arg, force=force, console=console)


def _layer(cfg: dict, encoder: str, layer: Optional[int]) -> int:
    if encoder not in cfg["encoders"]:
        console.print(f"[red]Unknown encoder {encoder!r}.[/red] Known: {', '.join(cfg['encoders'])}")
        raise typer.Exit(1)
    return cfg["encoders"][encoder]["default_layer"] if layer is None else layer


@app.command("evaluate")
def evaluate(
    encoder: str = typer.Option("wavlm-base-plus", "--encoder", "-e"),
    layer: Optional[int] = typer.Option(None, "--layer", "-l", help="Hidden-state index; default from the encoder registry"),
    config: Optional[Path] = ConfigOpt,
):
    """Speaker-disjoint k-fold cross-validation of the L1 prediction on the cached embeddings."""
    from accent_id.evaluate import run_l1_cv

    cfg = cfgmod.load_config(config)
    cfgmod.set_seeds(cfg["seed"])
    run_l1_cv(cfg, encoder, _layer(cfg, encoder, layer), console=console)


@app.command("fit")
def fit(
    encoder: str = typer.Option("wavlm-base-plus", "--encoder", "-e"),
    layer: Optional[int] = typer.Option(None, "--layer", "-l"),
    exclude: str = typer.Option("", "--exclude", help="Comma-separated rec_ids to hold out of the reference set"),
    out: Optional[Path] = typer.Option(None, "--out", help="Output folder (default models/{encoder}-L{layer})"),
    config: Optional[Path] = ConfigOpt,
):
    """Fit the final model on all cached reference recordings and save it."""
    from accent_id.predict import fit_model

    cfg = cfgmod.load_config(config)
    cfgmod.set_seeds(cfg["seed"])
    ex = [x.strip() for x in exclude.split(",") if x.strip()]
    path = fit_model(cfg, encoder, _layer(cfg, encoder, layer), exclude=ex, out=out)
    info = (path / "info.json").read_text()
    import json as _json

    i = _json.loads(info)
    console.print(f"Saved {path}: {i['n_reference']} reference recordings, {len(i['l1_classes'])} L1 classes, "
                  f"variety heads for {', '.join(i['variety_heads']) or 'none'}"
                  + (f"; held out {', '.join(ex)}" if ex else ""))


@app.command("predict")
def predict(
    file: Path = typer.Argument(..., exists=True, dir_okay=False, help="wav, mp3, m4a, ogg, flac, webm, ..."),
    top: int = typer.Option(None, "--top", help="How many L1s and varieties to list"),
    as_json: bool = typer.Option(False, "--json", help="Print structured JSON"),
    encoder: str = typer.Option("wavlm-base-plus", "--encoder", "-e"),
    layer: Optional[int] = typer.Option(None, "--layer", "-l"),
    model: Optional[Path] = typer.Option(None, "--model", help="Model folder (default models/{encoder}-L{layer})"),
    max_seconds: Optional[float] = typer.Option(None, "--max-seconds", help="Analyse at most this much speech (default 60)"),
    config: Optional[Path] = ConfigOpt,
):
    """Predict L1, variety and the nearest reference speakers for one recording."""
    from accent_id.audio import SUPPORTED_EXTENSIONS
    from accent_id.encoders import load_encoder
    from accent_id.predict import format_text, load_model, model_dir, predict_file, to_json

    cfg = cfgmod.load_config(config)
    cfgmod.set_seeds(cfg["seed"])
    if file.suffix.lower() not in SUPPORTED_EXTENSIONS:
        console.print(f"[yellow]Unusual extension {file.suffix}; trying ffmpeg anyway.[/yellow]")
    mdir = model or model_dir(cfg, encoder, _layer(cfg, encoder, layer))
    try:
        m = load_model(mdir)
    except FileNotFoundError as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(1)
    enc = load_encoder(m.encoder, cfg)
    res = predict_file(file, m, enc, cfg, max_seconds=max_seconds, top=top or cfg["predict"]["top"])
    if as_json:
        print(to_json(res))
    else:
        print(format_text(res, cfg))


if __name__ == "__main__":
    app()
