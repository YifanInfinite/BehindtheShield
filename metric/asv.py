"""Speaker Similarity: ECAPA-TDNN, x-vector, d-vector."""

from __future__ import annotations

import os

import torch
from resemblyzer import VoiceEncoder
from speechbrain.inference.speaker import EncoderClassifier

from .utils import cosine_sim, info, load_numpy_resemblyzer, load_torch


class ASVEvaluator:
    def __init__(self, device: str = "cpu", savedir: str | None = None):
        self.device = device
        root = savedir or os.path.join(os.path.dirname(__file__), "pretrained_models")

        info("Loading ECAPA-TDNN ...")
        self.ecapa = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=os.path.join(root, "spkrec-ecapa-voxceleb"),
            run_opts={"device": device},
        )
        info("Loading x-vector ...")
        self.xvec = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            savedir=os.path.join(root, "spkrec-xvect-voxceleb"),
            run_opts={"device": device},
        )
        info("Loading d-vector (Resemblyzer) ...")
        self.dvec = VoiceEncoder(device=device)

    @torch.no_grad()
    def _sb_embed(self, model, wav_path: str) -> torch.Tensor:
        wav = load_torch(wav_path, 16000, self.device).unsqueeze(0)
        lens = torch.tensor([1.0], device=self.device)
        return model.encode_batch(wav, lens)

    def compare(self, wav1: str, wav2: str) -> dict:
        return {
            "ecapa_tdnn_cos": cosine_sim(
                self._sb_embed(self.ecapa, wav1), self._sb_embed(self.ecapa, wav2)
            ),
            "xvector_cos": cosine_sim(
                self._sb_embed(self.xvec, wav1), self._sb_embed(self.xvec, wav2)
            ),
            "dvector_cos": cosine_sim(
                self.dvec.embed_utterance(load_numpy_resemblyzer(wav1)),
                self.dvec.embed_utterance(load_numpy_resemblyzer(wav2)),
            ),
        }
