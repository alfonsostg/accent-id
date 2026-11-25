"""Manifest: one row per recording, with normalised labels and audio statistics."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from accent_id.config import resolve
from accent_id.labels import Geography, L1Aliases, normalize_sex, normalize_text
from accent_id.sources import SOURCES

MANIFEST_COLUMNS = [
    "rec_id", "source", "speaker_id", "path", "start_s", "end_s",
    "duration_s", "speech_s", "n_vad_segments",
    "l1", "l1_raw", "country", "birthplace_raw", "city", "region",
    "sex", "age", "age_onset", "variety_country", "variety_zone",
]


# --------------------------------------------------------------------------- audio statistics

def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _measure(job: tuple) -> dict:
    """Decode, normalise and run VAD on one recording. Runs in a worker process."""
    from accent_id.audio import load_audio, loudness_normalize
    from accent_id.vad import apply_vad

    rec_id, path, start_s, end_s, audio_cfg, vad_cfg = job
    sr = audio_cfg["sample_rate"]
    try:
        dur = None if start_s is None or end_s is None else end_s - start_s
        x = load_audio(resolve(path), sr=sr, start_s=start_s, duration_s=dur)
        x = loudness_normalize(x, sr, audio_cfg["target_lufs"], audio_cfg["peak_limit"])
        res = apply_vad(x, sr, vad_cfg)
        return {"rec_id": rec_id, "duration_s": len(x) / sr, "speech_s": len(res.speech) / sr,
                "n_vad_segments": res.n_segments, "error": None}
    except Exception as err:  # reported, never silently dropped
        return {"rec_id": rec_id, "duration_s": np.nan, "speech_s": np.nan, "n_vad_segments": 0, "error": repr(err)}


def measure_audio(raw: pd.DataFrame, cfg: dict, console: Console) -> pd.DataFrame:
    def _opt(v):
        return None if v is None or pd.isna(v) else float(v)

    jobs = [
        (r.rec_id, r.path, _opt(r.start_s), _opt(r.end_s), cfg["audio"], cfg["vad"])
        for r in raw.itertuples(index=False)
    ]
    workers = max(1, min(cfg["manifest"]["workers"], os.cpu_count() or 1))
    t0 = time.perf_counter()
    results = []
    with Progress(console=console, transient=True) as progress:
        task = progress.add_task("decode + VAD", total=len(jobs))
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            for res in pool.map(_measure, jobs, chunksize=8):
                results.append(res)
                progress.advance(task)
    console.print(f"Audio statistics for {len(jobs)} recordings in {time.perf_counter() - t0:.1f} s ({workers} workers)")
    return pd.DataFrame(results)


# --------------------------------------------------------------------------- labels

def apply_labels(raw: pd.DataFrame, aliases: L1Aliases, geo: Geography) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalise labels. Returns the labelled rows and a log of every change."""
    log: list[dict] = []
    df = raw.copy()

    l1_clean = df["l1_raw"].map(normalize_text)
    df["l1"] = df["l1_raw"].map(aliases.normalize)
    for rec, before, after in zip(df["rec_id"], l1_clean, df["l1"]):
        if before != after:
            log.append({"rec_id": rec, "kind": "l1_merge", "before": before, "after": after})

    excluded = df["l1"].isin(aliases.exclude)
    for rec, l1 in zip(df.loc[excluded, "rec_id"], df.loc[excluded, "l1"]):
        log.append({"rec_id": rec, "kind": "excluded_l1", "before": l1, "after": ""})
    df = df[~excluded].copy()

    cities, regions, countries = [], [], []
    for rec, bp, c in zip(df["rec_id"], df["birthplace_raw"], df["country_raw"]):
        parsed = geo.parse_birthplace(bp, c)
        c_clean = normalize_text(c)
        if not c_clean and parsed.country:
            log.append({"rec_id": rec, "kind": "country_from_birthplace", "before": "", "after": parsed.country})
        elif c_clean and parsed.country != c_clean:
            log.append({"rec_id": rec, "kind": "country_alias", "before": c_clean, "after": parsed.country})
        cities.append(parsed.city)
        regions.append(parsed.region)
        countries.append(parsed.country)
    df["city"], df["region"], df["country"] = cities, regions, countries

    df["sex"] = df["sex_raw"].map(normalize_sex)
    for rec, before, after in zip(df["rec_id"], df["sex_raw"].map(normalize_text), df["sex"]):
        if before != (after or ""):
            log.append({"rec_id": rec, "kind": "sex_fix", "before": before, "after": after or ""})

    df["variety_country"] = df["country"]
    df["variety_zone"] = [geo.zone(l1, c, r) for l1, c, r in zip(df["l1"], df["country"], df["region"])]
    for rec, l1, c, r, z in zip(df["rec_id"], df["l1"], df["country"], df["region"], df["variety_zone"]):
        if pd.isna(z):
            log.append({"rec_id": rec, "kind": "zone_unplaced", "before": f"{l1} | {c} | {r}", "after": ""})
    return df, pd.DataFrame(log, columns=["rec_id", "kind", "before", "after"])


# --------------------------------------------------------------------------- build

def build_manifest(cfg: dict, console: Console | None = None) -> pd.DataFrame:
    console = console or Console()
    aliases = L1Aliases.from_yaml(cfg["labels"]["aliases_file"])
    geo = Geography.from_yaml(cfg["labels"]["zones_file"])

    frames = []
    for name in cfg["manifest"]["sources"]:
        src = SOURCES[name](cfg)
        frames.append(src.load_raw())
        for note in src.report():
            console.print(f"[dim]{name}:[/dim] {note}")
    raw = pd.concat(frames, ignore_index=True)
    if raw["rec_id"].duplicated().any():
        dups = raw.loc[raw["rec_id"].duplicated(), "rec_id"].tolist()[:10]
        raise ValueError(f"rec_id must be unique across sources; duplicates: {dups}")

    df, log = apply_labels(raw, aliases, geo)
    _print_log(log, console)

    stats = measure_audio(df, cfg, console)
    failed = stats[stats["error"].notna()]
    if len(failed):
        console.print(f"[red]{len(failed)} recordings could not be decoded; they are dropped:[/red]")
        for r in failed.itertuples():
            console.print(f"  {r.rec_id}: {r.error}")
            log.loc[len(log)] = {"rec_id": r.rec_id, "kind": "decode_error", "before": r.error, "after": ""}
    df = df.merge(stats.drop(columns="error"), on="rec_id", how="left")
    df = df[df["rec_id"].isin(stats.loc[stats["error"].isna(), "rec_id"])]

    df = df[MANIFEST_COLUMNS].sort_values(["source", "l1", "rec_id"]).reset_index(drop=True)
    for col in ["start_s", "end_s", "age", "age_onset", "duration_s", "speech_s"]:
        df[col] = df[col].astype("float64")

    out = resolve(cfg["paths"]["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log_path = resolve(cfg["manifest"]["label_log"])
    log.to_csv(log_path, index=False)
    console.print(f"Wrote {out.relative_to(resolve('.'))} ({len(df)} rows) and {log_path.relative_to(resolve('.'))} ({len(log)} entries)")
    return df


def load_manifest(cfg: dict) -> pd.DataFrame:
    path = resolve(cfg["paths"]["manifest"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `accent-id data build-manifest` first.")
    return pd.read_parquet(path)


def _print_log(log: pd.DataFrame, console: Console) -> None:
    if log.empty:
        return
    for kind, grp in log.groupby("kind", sort=False):
        if kind == "zone_unplaced":
            continue  # shown in the summary
        counts = grp.groupby(["before", "after"]).size().reset_index(name="n")
        items = ", ".join(f"{b or '∅'} → {a or '∅'} ({n})" for b, a, n in counts.itertuples(index=False))
        console.print(f"[yellow]{kind}[/yellow]: {items}")


# --------------------------------------------------------------------------- summary

def _count_table(title: str, counts: pd.Series, threshold: int, extra: dict | None = None) -> Table:
    t = Table(title=title, title_justify="left", show_edge=False, pad_edge=False)
    t.add_column("label")
    t.add_column("n", justify="right")
    t.add_column(f"≥{threshold}", justify="center")
    if extra:
        t.add_column("countries")
    for label, n in counts.items():
        row = [str(label), str(n), "✓" if n >= threshold else ""]
        if extra:
            row.append(extra.get(label, ""))
        t.add_row(*row)
    return t


def summary_tables(df: pd.DataFrame, cfg: dict) -> dict:
    """Counts used by the console summary and by reports/data_summary.md."""
    min_l1 = cfg["labels"]["min_speakers_l1"]
    l1_counts = df.groupby("l1")["speaker_id"].nunique().sort_values(ascending=False)
    sp = df[df["l1"] == "spanish"]
    zone_counts = sp.groupby("variety_zone", dropna=False)["speaker_id"].nunique().sort_values(ascending=False)
    zone_counts.index = zone_counts.index.fillna("(unplaced)")
    zone_members = (
        sp.assign(variety_zone=sp["variety_zone"].fillna("(unplaced)"))
        .groupby("variety_zone")["variety_country"]
        .apply(lambda s: ", ".join(f"{c} {n}" for c, n in s.value_counts().items()))
        .to_dict()
    )
    sp_country = sp.groupby("variety_country")["speaker_id"].nunique().sort_values(ascending=False)
    en = df[df["l1"] == "english"]
    en_zone = en.groupby("variety_zone", dropna=False)["speaker_id"].nunique().sort_values(ascending=False)
    en_zone.index = en_zone.index.fillna("(unplaced)")

    # L1s that would get a variety head: at least two zones with >= min_speakers_variety
    min_var = cfg["labels"]["min_speakers_variety"]
    heads = {}
    for l1, grp in df[df["l1"].isin(l1_counts[l1_counts >= min_l1].index)].groupby("l1"):
        z = grp.groupby("variety_zone")["speaker_id"].nunique()
        ok = z[z >= min_var].sort_values(ascending=False)
        if len(ok) >= 2:
            heads[l1] = ok
    return dict(l1=l1_counts, sp_zone=zone_counts, sp_zone_members=zone_members, sp_country=sp_country,
                en_zone=en_zone, variety_heads=heads)


def print_summary(df: pd.DataFrame, cfg: dict, console: Console | None = None) -> None:
    console = console or Console()
    min_l1 = cfg["labels"]["min_speakers_l1"]
    min_var = cfg["labels"]["min_speakers_variety"]
    s = summary_tables(df, cfg)

    console.print(
        f"\n[bold]{len(df)} recordings, {df['speaker_id'].nunique()} speakers, {df['l1'].nunique()} L1s.[/bold] "
        f"Audio {df['duration_s'].sum() / 3600:.1f} h, speech after VAD {df['speech_s'].sum() / 3600:.1f} h. "
        f"Speech per recording: median {df['speech_s'].median():.1f} s "
        f"(5th–95th percentile {df['speech_s'].quantile(0.05):.1f}–{df['speech_s'].quantile(0.95):.1f} s)."
    )

    l1 = s["l1"]
    big = l1[l1 >= 5]
    console.print(f"\n[bold]Speakers per L1[/bold] (n ≥ 5 shown; {int((l1 >= min_l1).sum())} L1s reach min_speakers_l1 = {min_l1}, "
                  f"covering {int(l1[l1 >= min_l1].sum())} speakers)")
    cols = 3
    per = int(np.ceil(len(big) / cols))
    grid = Table(show_header=False, show_edge=False, box=None, padding=(0, 3))
    chunks = [big.iloc[i * per:(i + 1) * per] for i in range(cols)]
    for _ in range(cols):
        grid.add_column()
    for i in range(per):
        cells = []
        for ch in chunks:
            if i < len(ch):
                name, n = ch.index[i], ch.iloc[i]
                mark = "✓" if n >= min_l1 else " "
                cells.append(f"{mark} {name:<14}{n:>4}")
            else:
                cells.append("")
        grid.add_row(*cells)
    console.print(grid)
    small = l1[l1 < 5]
    console.print(f"  + {len(small)} L1s with fewer than 5 speakers ({int(small.sum())} speakers in total)")

    console.print()
    console.print(_count_table(f"Spanish: speakers per zone (min_speakers_variety = {min_var})", s["sp_zone"], min_var, s["sp_zone_members"]))
    console.print()
    console.print(_count_table("Spanish: speakers per country", s["sp_country"], min_var))
    console.print()
    console.print(_count_table("English: speakers per zone (USA split by state of birth)", s["en_zone"].head(20), min_var))
    if len(s["en_zone"]) > 20:
        console.print(f"  + {len(s['en_zone']) - 20} more English zones with fewer speakers")
    console.print("\n[bold]L1s with at least two zones of ≥ min_speakers_variety (candidates for a variety head)[/bold]")
    for name, ok in s["variety_heads"].items():
        console.print(f"  {name}: " + ", ".join(f"{z} {n}" for z, n in ok.items()))

    _write_summary_md(df, cfg, s)


def _md_table(series: pd.Series, header: tuple[str, str], threshold: int, extra: dict | None = None) -> str:
    cols = list(header) + [f"≥ {threshold}"] + (["countries"] if extra else [])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for label, n in series.items():
        row = [str(label), str(n), "yes" if n >= threshold else ""]
        if extra:
            row.append(extra.get(label, ""))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _write_summary_md(df: pd.DataFrame, cfg: dict, s: dict) -> None:
    min_l1 = cfg["labels"]["min_speakers_l1"]
    min_var = cfg["labels"]["min_speakers_variety"]
    path = resolve(cfg["manifest"]["summary_report"])
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        f"# Reference data summary ({date.today().isoformat()})",
        "",
        f"Generated by `accent-id data build-manifest`. {len(df)} recordings, {df['speaker_id'].nunique()} speakers, "
        f"{df['l1'].nunique()} L1s, {df['speech_s'].sum() / 3600:.1f} h of speech after VAD.",
        "",
        f"## Speakers per L1 (all {len(s['l1'])})",
        "",
        _md_table(s["l1"], ("L1", "speakers"), min_l1),
        "",
        "## Spanish: speakers per zone",
        "",
        _md_table(s["sp_zone"], ("zone", "speakers"), min_var, s["sp_zone_members"]),
        "",
        "## Spanish: speakers per country",
        "",
        _md_table(s["sp_country"], ("country", "speakers"), min_var),
        "",
        "## English: speakers per zone",
        "",
        _md_table(s["en_zone"], ("zone", "speakers"), min_var),
        "",
    ]
    path.write_text("\n".join(parts), encoding="utf-8")
