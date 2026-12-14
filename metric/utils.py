from __future__ import annotations

import os
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from resemblyzer import preprocess_wav


def info(msg: str) -> None:
    sys.stderr.write(f"[INFO] {msg}\n")
    sys.stderr.flush()


def warn(msg: str) -> None:
    sys.stderr.write(f"[WARN] {msg}\n")
    sys.stderr.flush()


def load_torch(wav_path: str, target_sr: int = 16000, device: str = "cpu") -> torch.Tensor:
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"Audio not found: {wav_path}")
    waveform, sr = torchaudio.load(wav_path)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return waveform.squeeze(0).to(device)


def load_numpy_resemblyzer(wav_path: str) -> np.ndarray:
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"Audio not found: {wav_path}")
    wav, sr = sf.read(wav_path)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return preprocess_wav(wav, source_sr=sr).astype(np.float32)


def cosine_sim(e1, e2) -> float:
    if isinstance(e1, np.ndarray):
        e1 = torch.from_numpy(e1)
    if isinstance(e2, np.ndarray):
        e2 = torch.from_numpy(e2)
    e1 = F.normalize(e1.reshape(1, -1).float(), p=2, dim=1)
    e2 = F.normalize(e2.reshape(1, -1).float(), p=2, dim=1)
    return float((e1 * e2).sum().item())


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            try:
                out[key] = float(v)
            except (TypeError, ValueError):
                out[key] = v
    return out


def is_asr_rate(key: str) -> bool:
    return key.startswith("asr.") and (key.endswith("_wer") or key.endswith("_cer"))


def fmt_val(key: str, val) -> str:
    if not isinstance(val, float):
        return str(val) if val is not None else ""
    if np.isnan(val):
        return "nan"
    if is_asr_rate(key):
        return f"{val * 100:.2f}"
    return f"{val:.2f}"


def build_flat_row(res: dict) -> dict:
    flat = {}
    for section in ("quality", "asv", "asr"):
        if section in res:
            for k, v in res[section].items():
                flat[f"{section}.{k}"] = v
    return flat
