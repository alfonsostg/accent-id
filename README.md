# accent-id

`accent-id` is a local prototype that predicts a speaker's native language (L1) and regional variety from a
recording of English speech. It uses utterance-level embeddings from frozen self-supervised speech models, then
nearest-neighbour retrieval and light classifiers. No deep model is trained. All processing runs on your machine.
User audio is never sent to an external service.

**Try it** in the browser at [alfonsosantiago.me/accentID](https://alfonsosantiago.me/accentID/). The page runs the
same model, and the audio stays on your device.

**Licence.** The code is MIT-licensed (`LICENSE`). The Speech Accent Archive data and everything derived from
it (reference vectors, fitted models) are CC BY-NC-SA 4.0, so they may be used only non-commercially.

**Status.** Milestones 1 (data) and 2 (prototype: WavLM-base-plus layer 6, kNN only) are done. Milestone 3 adds
the layer sweep, more encoders, nuisance reduction, the linear probe, calibration and the full evaluation report.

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

```bash
uv run accent-id embed --encoder wavlm-base-plus --layers all
```

```bash
uv run accent-id evaluate --encoder wavlm-base-plus --layer 6
```

```bash
uv run accent-id fit --encoder wavlm-base-plus --layer 6
```

```bash
uv run accent-id predict my_recording.m4a
```

`embed` caches mean+std pooled vectors for every window and every layer, so evaluation never recomputes them. It
checkpoints its work in shards and resumes after an interruption. `evaluate` runs the speaker-disjoint 5-fold
cross-validation and saves the metrics to `reports/cv_l1_{encoder}_L{layer}.json`. `fit` fits the final model on
all reference recordings and saves it to `models/{encoder}-L{layer}/`. `fit --exclude rec1,rec2 --out DIR` holds
speakers out for a demonstration. `predict` accepts wav, mp3, m4a, ogg, flac and webm, and anything else ffmpeg
reads. It takes `--top N`, `--json`, `--max-seconds 60` (speech analysed at most) and `--model DIR`.
For an HPC cluster, `slurm/embed.sbatch` is a one-GPU template with the partition and the account left as
placeholders.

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

## Pipeline

```
audio → ffmpeg (16 kHz mono) → loudness −23 LUFS → Silero VAD (speech only) → 6 s windows, 3 s hop
  → frozen encoder → hidden states of one layer → mean+std over frames per window
  → recording vector = mean of window vectors → z-score → cosine kNN (k = 10)
  → P(L1), P(variety | L1), nearest speakers, confidence flag
```

Design decisions in Milestone 2:

- **One front end for everything.** `audio.prepare_speech` serves the manifest, `embed` and `predict`, so reference
  and query audio go through identical steps. The cache stores a fingerprint of these settings and refuses to load
  when they change.
- **Windows.** All windows are 6 s long. If the full windows leave at least 2 s uncovered at the end, one more
  window aligned to the end covers it. Input shorter than 6 s becomes a single window.
- **No padding inside a batch.** WavLM-base normalises its first convolution over time (group norm), so zero
  padding changed a 4 s window's vector by up to 0.07 per value. The encoder therefore batches only windows of
  identical length.
- **Reference database and queries.** The kNN database holds one vector per reference recording. A query
  recording is classified window by window against this database, and the per-window log-probabilities are
  averaged. The window agreement reported by `predict` counts the windows whose own top-1 matches the final
  label. Retrieval of the nearest speakers and the out-of-distribution check use the mean of the query windows.
- **Votes.** A neighbour's vote weight is exp(cosine / 0.1). A small pseudo-vote per class (0.01) keeps the
  log-probabilities finite. Only classes that reach the minimum size vote. The nearest-speaker list searches the
  whole database, small classes included.
- **Variety.** The variety head of an L1 is a kNN restricted to that L1's speakers in varieties with at least
  8 speakers. It exists only where at least two varieties qualify (Arabic, Dutch, English, French, German, Mandarin
  and Spanish at zone level). Otherwise `predict` prints the counts and says the reference data are insufficient.
- **Confidence.** A result is flagged uncertain if the top-1 probability is below 0.35, or if the nearest reference
  recording is farther away (cosine distance) than the 95th percentile of nearest-neighbour distances within the
  reference set.
- **Cross-validation.** Folds are built on speakers with `StratifiedGroupKFold`. Every reducer, head and threshold
  is fit inside the fold. `tests/test_folds.py` fails if a test speaker reaches any fitted object. The class sets
  come from the full data so that every fold predicts the same 29 L1s. They depend on label counts only.
- **Local only.** Model weights load from the local Hugging Face cache without contacting the hub. The hub is
  contacted once, to download weights that are not cached yet. User audio never leaves the machine.

On an Apple M5 Pro (Metal), embedding the archive with WavLM-base-plus took 5.3 min. The encoder ran at 273×
real time, and decoding plus VAD needed 11 CPU-minutes across 6 worker processes. One `predict` call takes about
9 s, most of it for loading libraries and the model.

## Results so far (Milestone 2)

WavLM-base-plus, layer 6, z-score, kNN, speaker-disjoint 5-fold CV over the 1,628 speakers of the 29 L1s with at
least 15 speakers:

| Metric | Value |
|---|---|
| Top-1 accuracy | 0.606 (folds 0.56–0.63) |
| Top-3 accuracy | 0.751 |
| Macro-F1 | 0.361 |
| Balanced accuracy (mean recall) | 0.321 |
| Top-1 on the 1,049 non-English speakers | 0.399 |
| Majority class (English) | 0.356 |
| Uniform chance | 0.034 |

Most of the gain over the majority baseline comes from English (recall 0.98). The kNN votes favour the large
classes, and recall is below 0.3 for 15 of the 29 L1s. Macedonian has a recall of 0.85 with 26 speakers, higher
than every other non-English L1. We suspect a shared recording setup for those speakers. Milestone 3 tests this
with the MFCC baseline and the speaker and channel diagnostics.

## Web demo

[alfonsosantiago.me/accentID](https://alfonsosantiago.me/accentID/) runs the Milestone 2 model in the
visitor's browser, so no audio leaves the device. `web/export.py` writes what the page needs:
- WavLM-base-plus cut after layer 6 with the pooling, exported to ONNX in fp32 with the same weights;
- the Silero VAD ONNX build;
- the reference vectors and a JSON file with the scaler, heads, labels and thresholds.

The export checks each piece before writing it. On real speech, the ONNX encoder differs from PyTorch by
at most 1e-6, and the ONNX VAD finds the same segments as the JIT model on all test files.

`web/push.py` uploads the files to the Hugging Face model repository `alfstg/accent-id-web`. The page
pins one commit of it. A browser check on 8 files gave these results:
- With the same 16 kHz input, the browser reproduced the Python segments, window vectors (cosine 1.0) and
  scores (within 1e-6).
- With the browser decoding the original MP3/M4A itself, the top language and the confidence flag still
  matched on all 8 files, and scores moved by up to 0.05.

```bash
uv run --extra web python web/export.py
```

```bash
uv run --extra web --with huggingface_hub python web/push.py
```

`space/` holds a Gradio version of the demo. It runs locally with
`uv run python space/build.py`, then `python app.py` inside `space/dist`. Hosting it as a Hugging Face
Space now needs a paid PRO plan, which is why the published demo runs in the browser instead.

## Models and licences

| Component | Licence |
|---|---|
| This code | MIT (`LICENSE`) |
| Speech Accent Archive | CC BY-NC-SA (2.0 or 4.0, see above), non-commercial |
| `microsoft/wavlm-base-plus`, `microsoft/wavlm-large` | No licence on the model card. The `microsoft/unilm` repository that released WavLM is MIT. |
| `facebook/wav2vec2-xls-r-300m` | Apache-2.0 |
| `openai/whisper-small`, `openai/whisper-medium` | Apache-2.0 |
| `Jzuluaga/accent-id-commonaccent_ecapa` | MIT |
| Silero VAD | MIT |
| ONNX Runtime Web (browser demo) | MIT |
| Vox-Profile models (if added later) | Non-commercial |

## Planned sources

`accent_id/sources.py` defines the loader interface. Stubs exist for Common Voice English (free-text accent
field), EdAcc (conversational, segment-level) and L2-ARCTIC (read speech). None of them is downloaded yet.

## Known limitations so far

- All archive speakers read the same 69-word paragraph. Text independence has to be tested explicitly
  (Milestone 3).
- The Spanish zones have 6 to 46 speakers each. Variety results will have wide confidence intervals.
- US regions are assigned by state of birth. People move, and a state is a coarse proxy for a dialect region.
- Speaker and channel information probably leak into the neighbours. In the held-out demonstration, 11 of the 15
  nearest reference speakers had the same sex as the query, where chance would give 7 or 8. Milestone 3 measures
  this properly with a sex probe.
- The kNN probabilities are not calibrated. Temperature scaling comes in Milestone 3.
