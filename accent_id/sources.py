"""Reference-data sources.

Each source turns its own metadata into rows with the columns in ``RAW_COLUMNS``.
`manifest.build_manifest` then normalises labels, measures the audio and writes one
manifest for all sources. To add a corpus, subclass `Source`, implement
`load_raw`, and register the class in `SOURCES`.

Only the Speech Accent Archive is implemented. The other loaders are stubs that
document what their metadata provides; nothing is downloaded for them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from accent_id.config import ROOT, resolve

RAW_COLUMNS = [
    "rec_id",          # unique across all sources
    "source",
    "speaker_id",      # grouping key for speaker-disjoint folds
    "path",            # audio path relative to the repository root
    "start_s",         # segment start in the file (None = whole file)
    "end_s",           # segment end in the file (None = whole file)
    "l1_raw",
    "country_raw",
    "birthplace_raw",
    "sex_raw",
    "age",
    "age_onset",
]


class Source(ABC):
    name: str = ""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    @abstractmethod
    def load_raw(self) -> pd.DataFrame:
        """Rows with RAW_COLUMNS, one per recording or segment that has audio on disk."""

    def report(self) -> list[str]:
        """Free-text notes on rows that were dropped or fixed while loading."""
        return []


class SpeechAccentArchive(Source):
    """GMU Speech Accent Archive, Kaggle mirror rtatman/speech-accent-archive.

    Files: speakers_all.csv and recordings/recordings/{filename}.mp3. CSV columns:
    age, age_onset, birthplace, filename, native_language, sex, speakerid, country,
    file_missing?, and three unnamed empty columns. The CSV has 2,172 rows; 2,138 of
    them have an MP3. The `file_missing?` flag is wrong for 2 rows, so presence on disk
    is checked directly.
    """

    name = "saa"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.root = resolve(cfg["paths"]["raw"]) / cfg["download"]["saa_subdir"]
        self._notes: list[str] = []

    def load_raw(self) -> pd.DataFrame:
        csv_path = self.root / "speakers_all.csv"
        audio_dir = self.root / "recordings" / "recordings"
        if not csv_path.exists():
            raise FileNotFoundError(f"{csv_path} not found. Run `accent-id data download` first.")
        meta = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        meta = meta.loc[:, [c for c in meta.columns if not c.startswith("Unnamed")]]
        files = {p.stem: p for p in audio_dir.glob("*.mp3")}
        on_disk = meta["filename"].isin(files)
        self._notes.append(f"{len(meta)} CSV rows, {len(files)} MP3 files, {int(on_disk.sum())} rows with audio")
        flag_wrong = (meta["file_missing?"].str.upper() == "FALSE") & ~on_disk
        if flag_wrong.any():
            self._notes.append(f"marked present but no MP3: {meta.loc[flag_wrong, 'filename'].tolist()}")
        meta = meta[on_disk]
        if meta["filename"].duplicated().any():
            raise ValueError("duplicate filenames among rows with audio")
        orphan = set(files) - set(meta["filename"])
        if orphan:
            self._notes.append(f"MP3 files without a CSV row (ignored): {sorted(orphan)}")

        out = pd.DataFrame(
            {
                "rec_id": meta["filename"].values,
                "source": self.name,
                "speaker_id": ("saa:" + meta["speakerid"]).values,
                "path": [str(files[f].relative_to(ROOT)) for f in meta["filename"]],
                "start_s": None,
                "end_s": None,
                "l1_raw": meta["native_language"].values,
                "country_raw": meta["country"].values,
                "birthplace_raw": meta["birthplace"].values,
                "sex_raw": meta["sex"].values,
                "age": pd.to_numeric(meta["age"], errors="coerce").values,
                "age_onset": pd.to_numeric(meta["age_onset"], errors="coerce").values,
            }
        )
        return out[RAW_COLUMNS]

    def report(self) -> list[str]:
        return self._notes


class _Stub(Source):
    notes = ""

    def load_raw(self) -> pd.DataFrame:
        raise NotImplementedError(f"The {self.name} loader is a stub. {self.notes}")


class CommonVoiceEnglish(_Stub):
    """Mozilla Common Voice, English subset (CC0).

    Planned mapping: client_id -> speaker_id (several clips per speaker), `accents`
    free text (e.g. "Argentinian Spanish", "United States English") -> l1_raw and
    country_raw through a free-text parser plus l1_aliases.yaml; gender, age bucket ->
    sex_raw, age. No birthplace and no age of onset. Clips are 3-6 s, so recordings
    should be grouped per speaker before embedding.
    """

    name = "commonvoice"
    notes = "Common Voice: map `accents` free text to L1/country; group clips by client_id."


class EdAcc(_Stub):
    """Edinburgh International Accents of English Corpus (conversational, CC BY-SA).

    Planned mapping: one row per speaker turn from the segment annotations
    (start_s / end_s set), speaker metadata gives L1 and self-reported accent.
    """

    name = "edacc"
    notes = "EdAcc: one row per annotated segment with start_s/end_s; L1 from the speaker sheet."


class L2Arctic(_Stub):
    """L2-ARCTIC: 24 non-native speakers (Arabic, Mandarin, Hindi, Korean, Spanish,
    Vietnamese), about 1 h of read speech each (CC BY-NC 4.0).

    Planned mapping: speaker folder -> speaker_id, L1 from the speaker table, no
    country (set country_raw only where the documentation gives it).
    """

    name = "l2arctic"
    notes = "L2-ARCTIC: speaker folder -> speaker_id; L1 from the published speaker table."


SOURCES: dict[str, type[Source]] = {
    SpeechAccentArchive.name: SpeechAccentArchive,
    CommonVoiceEnglish.name: CommonVoiceEnglish,
    EdAcc.name: EdAcc,
    L2Arctic.name: L2Arctic,
}
