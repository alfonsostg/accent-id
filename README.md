# accent-id

`accent-id` is a local prototype that predicts a speaker's native language (L1) and regional variety from a
recording of English speech. It uses utterance-level embeddings from frozen self-supervised speech models, then
nearest-neighbour retrieval and light classifiers. No deep model is trained. All processing runs on your machine.
User audio is never sent to an external service.

**Status.** Milestone 1 (data) is done. The prediction pipeline is Milestone 2.

## Setup

You need Python 3.11, [uv](https://docs.astral.sh/uv/), ffmpeg on `PATH`, and the Kaggle CLI with your own
credentials (`~/.kaggle/kaggle.json`, `~/.kaggle/access_token`, or the `KAGGLE_*` environment variables).

```bash
uv sync
```

```bash
uv run pytest -q
```

Versions are pinned in `pyproject.toml` and locked in `uv.lock`. On Apple silicon, torch uses the Metal (MPS)
backend when it is available.

## Commands

```bash
uv run accent-id data download
```

```bash
uv run accent-id data build-manifest
```

`data download` checks for credentials and asks before any download above 2 GB. The archive is 0.91 GB.
`data build-manifest` decodes every recording, runs voice activity detection, writes `data/manifest.parquet`
and `data/label_log.csv`, and prints the speaker counts. A copy of the counts goes to `reports/data_summary.md`.

Commands that come with later milestones are `embed`, `evaluate`, `fit` and `predict`.

## Reference data

**Speech Accent Archive** (Weinberger, S. 2013, George Mason University), from the Kaggle mirror
`rtatman/speech-accent-archive`. Every speaker reads the same paragraph ("Please call Stella..."). The mirror holds
2,138 MP3 files (44.1 kHz mono, 128 kb/s) and `speakers_all.csv` with 2,172 rows.

**Licence.** The archive is non-commercial Creative Commons. The Kaggle description states CC BY-NC-SA 2.0. The
licence field on the same Kaggle page says CC BY-NC-SA 4.0. Either way the data are non-commercial and share-alike,
with attribution. Cite: Weinberger, S. (2013). *Speech accent archive.* George Mason University.

The CSV columns are `age, age_onset, birthplace, filename, native_language, sex, speakerid, country,
file_missing?`, plus three unnamed columns that are empty except for one stray value. The loader checks for each
audio file on disk, because the `file_missing?` flag is wrong for two rows.

## Manifest and labels

`data/manifest.parquet` has one row per recording. Its columns are `rec_id, source, speaker_id, path, start_s,
end_s, duration_s, speech_s, n_vad_segments, l1, l1_raw, country, birthplace_raw, city, region, sex, age,
age_onset, variety_country, variety_zone`. Three columns go beyond the specification. `speaker_id` is the grouping
key for speaker-disjoint folds. Each archive recording is a different speaker, but Common Voice has several clips
per speaker. `start_s` and `end_s` allow segments of long files (EdAcc). `l1_raw` keeps the original label.

Design decisions:

- **L1 normalisation** (`config/l1_aliases.yaml`). Labels are lower-cased and stripped. The file merges only
  obvious duplicates, such as `filipino → tagalog`, `vlaams → dutch` and `mandingo → mandinka`. Three more entries
  fix spellings (`belarusan`, `kirghiz`, `kiswahili`). Closely related but distinct languages stay apart (Farsi/Dari/Tajiki,
  Serbian/Croatian/Bosnian, the Chinese languages). The file lists them under `related_not_merged`. The four
  `synthesized` recordings are TTS voices and are dropped.
- **Country.** We use the metadata country and normalise a few spellings (`config/variety_zones.yaml`,
  `country_aliases`). When it is empty, the last field of the birthplace is used. Every change goes to
  `data/label_log.csv`.
- **Variety zones** (`config/variety_zones.yaml`). Spanish uses the seven zones of the specification. English uses
  the country, and the USA is split by state of birth into six approximate dialect regions. The grouping follows
  the Atlas of North American English, coarsened to whole states because the archive gives only the city and
  the state. Arabic and Portuguese have suggested zone tables. Any other L1 uses the country as its zone.
  A speaker whose country is missing from its L1's table gets no zone (7 speakers, e.g. Spanish born in the USA).
- **Minimum class sizes** live in `config/default.yaml`: `min_speakers_l1 = 15` and `min_speakers_variety = 8`.
  Smaller classes stay in the retrieval database. They are left out of classifier training and of the headline
  metrics.

**What the data allow.** 2,134 recordings from 196 L1s, 13.5 h of speech after VAD, with a median of 21.7 s per
recording. 29 L1s reach 15 speakers. Spanish has 162 speakers. Its Rioplatense zone (Argentina and Uruguay) has
13 of them, and Argentina alone has 9. Chile (6) falls below the threshold. The tables are in
`reports/data_summary.md`.

## Planned sources

`accent_id/sources.py` defines the loader interface. Stubs exist for Common Voice English (free-text accent
field), EdAcc (conversational, segment-level) and L2-ARCTIC (read speech). None of them is downloaded yet.

## Known limitations so far

- All archive speakers read the same 69-word paragraph. Text independence has to be tested explicitly
  (Milestone 3).
- The Spanish zones have 6 to 46 speakers each. Variety results will have wide confidence intervals.
- US regions are assigned by state of birth. People move, and a state is a coarse proxy for a dialect region.
