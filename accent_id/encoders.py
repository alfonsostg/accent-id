"""Frozen speech encoders. Each returns mean+std pooled vectors per window for every layer."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported MPS ops fall back to CPU

from abc import ABC, abstractmethod

import numpy as np

from accent_id.pooling import masked_mean_std, mean_std_np


def pick_device(pref: str = "auto") -> str:
    import torch

    if pref != "auto":
        return pref
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Encoder(ABC):
    def __init__(self, name: str, spec: dict, device: str):
        self.name = name
        self.spec = spec
        self.device = device
        self.sample_rate = spec["sample_rate"]
        self.batch_size = spec.get("batch_size", 8)

    @property
    @abstractmethod
    def n_layers(self) -> int:
        """Number of hidden-state outputs (layer indices 0..n_layers-1)."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Size of the pooled vector per layer (2 x hidden size for mean+std)."""

    @abstractmethod
    def _embed_batch(self, wavs: list[np.ndarray], layers: list[int]) -> np.ndarray:
        """(len(layers), len(wavs), dim) float32"""

    def layer_ids(self, layers="all") -> list[int]:
        if layers in (None, "all"):
            layers = self.spec.get("layers", "all")
        if layers == "all":
            return list(range(self.n_layers))
        ids = [int(x) for x in layers]
        bad = [i for i in ids if not 0 <= i < self.n_layers]
        if bad:
            raise ValueError(f"{self.name} has layers 0..{self.n_layers - 1}; got {bad}")
        return ids

    def embed_windows(self, wavs: list[np.ndarray], layers: list[int]) -> np.ndarray:
        """Pooled vectors for each window and layer: (len(layers), len(wavs), dim)."""
        if not wavs:
            return np.zeros((len(layers), 0, self.dim), dtype=np.float32)
        # Batch only windows of identical length. Padding changes the output of models
        # with group norm in the feature encoder (WavLM-base: up to 0.07 per value).
        out = np.zeros((len(layers), len(wavs), self.dim), dtype=np.float32)
        lengths = np.array([len(w) for w in wavs])
        for n in np.unique(lengths):
            same = np.flatnonzero(lengths == n)
            for i in range(0, len(same), self.batch_size):
                idx = same[i:i + self.batch_size]
                out[:, idx] = self._embed_batch([wavs[j] for j in idx], layers)
        return out


def _from_pretrained(cls, hf_id: str):
    """Load from the local Hugging Face cache without contacting the hub; download only
    if the weights are not cached yet. Audio never leaves the machine either way."""
    try:
        return cls.from_pretrained(hf_id, local_files_only=True)
    except OSError:
        return cls.from_pretrained(hf_id)


class HFSSLEncoder(Encoder):
    """wav2vec2-style models on the Hugging Face hub (WavLM, wav2vec2 / XLS-R, HuBERT)."""

    def __init__(self, name: str, spec: dict, device: str):
        super().__init__(name, spec, device)
        from transformers import AutoFeatureExtractor, AutoModel

        self.fe = _from_pretrained(AutoFeatureExtractor, spec["hf_id"])
        self.model = _from_pretrained(AutoModel, spec["hf_id"]).to(device).eval()
        self._use_mask = bool(getattr(self.fe, "return_attention_mask", False))

    @property
    def n_layers(self) -> int:
        return self.model.config.num_hidden_layers + 1

    @property
    def dim(self) -> int:
        return 2 * self.model.config.hidden_size

    def _embed_batch(self, wavs, layers):
        import torch

        lengths = torch.tensor([len(w) for w in wavs])
        inputs = self.fe(wavs, sampling_rate=self.sample_rate, return_tensors="pt", padding=True,
                         return_attention_mask=True)
        x = inputs["input_values"].to(self.device)
        attn = inputs["attention_mask"].to(self.device)
        with torch.inference_mode():
            out = self.model(x, attention_mask=attn if self._use_mask else None, output_hidden_states=True)
            frames = self.model._get_feat_extract_output_lengths(lengths).to(self.device)
            T = out.hidden_states[0].shape[1]
            mask = torch.arange(T, device=self.device)[None, :] < frames[:, None]
            pooled = [masked_mean_std(out.hidden_states[l].float(), mask) for l in layers]
        return torch.stack(pooled).cpu().numpy()


class MFCCEncoder(Encoder):
    """Baseline: 40 MFCCs (25 ms window, 10 ms hop), mean+std pooled. One "layer"."""

    @property
    def n_layers(self) -> int:
        return 1

    @property
    def dim(self) -> int:
        return 2 * self.spec.get("n_mfcc", 40)

    def _embed_batch(self, wavs, layers):
        import librosa

        sr = self.sample_rate
        vecs = []
        for w in wavs:
            m = librosa.feature.mfcc(y=w, sr=sr, n_mfcc=self.spec.get("n_mfcc", 40),
                                     n_fft=int(0.025 * sr), hop_length=int(0.010 * sr), n_mels=64)
            vecs.append(mean_std_np(m.T))
        return np.stack(vecs)[None]


KINDS = {"hf_ssl": HFSSLEncoder, "mfcc": MFCCEncoder}


def load_encoder(name: str, cfg: dict, device: str | None = None) -> Encoder:
    if name not in cfg["encoders"]:
        raise KeyError(f"Unknown encoder {name!r}. Known: {', '.join(cfg['encoders'])}")
    spec = cfg["encoders"][name]
    kind = spec["kind"]
    if kind not in KINDS:
        raise NotImplementedError(f"Encoder kind {kind!r} ({name}) is planned for Milestone 3.")
    return KINDS[kind](name, spec, device or pick_device(cfg.get("device", "auto")))
