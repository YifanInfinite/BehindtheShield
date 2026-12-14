"""Content Intelligibility: WER/CER Whisper + wav2vec 2.0."""

from __future__ import annotations

import jiwer
import torch
import whisper
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from .utils import info, load_torch, warn

_whisper_model = None
_w2v2_proc = None
_w2v2_model = None

_wer_transform = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ExpandCommonEnglishContractions(),
        jiwer.RemoveEmptyStrings(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)
_cer_transform = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfChars(),
    ]
)


def _load_whisper(size: str, device: str):
    global _whisper_model
    if _whisper_model is None:
        info(f"Loading Whisper-{size} ...")
        _whisper_model = whisper.load_model(size, device=device)
    return _whisper_model


def _load_w2v2(model_id: str, device: str):
    global _w2v2_proc, _w2v2_model
    if _w2v2_proc is None:
        info(f"Loading wav2vec 2.0 ({model_id}) ...")
        _w2v2_proc = Wav2Vec2Processor.from_pretrained(model_id)
        _w2v2_model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device).eval()
    return _w2v2_proc, _w2v2_model


def compute_wer_cer(ref: str, hyp: str):
    wer = jiwer.wer(
        ref, hyp, reference_transform=_wer_transform, hypothesis_transform=_wer_transform
    )
    cer = jiwer.cer(
        ref, hyp, reference_transform=_cer_transform, hypothesis_transform=_cer_transform
    )
    return wer, cer


class ASREvaluator:
    def __init__(
        self,
        whisper_size: str = "base",
        w2v2_id: str = "facebook/wav2vec2-base-960h",
        device: str = "cpu",
    ):
        self.whisper_size = whisper_size
        self.w2v2_id = w2v2_id
        self.device = device
        _load_whisper(whisper_size, device)
        _load_w2v2(w2v2_id, device)

    def transcribe_whisper(self, wav_path: str) -> str:
        m = _load_whisper(self.whisper_size, self.device)
        return m.transcribe(wav_path, language="en", fp16=(self.device == "cuda"))[
            "text"
        ].strip()

    @torch.no_grad()
    def transcribe_w2v2(self, wav_path: str) -> str:
        proc, model = _load_w2v2(self.w2v2_id, self.device)
        wav = load_torch(wav_path, 16000, self.device)
        inputs = proc(
            wav.cpu().numpy(), sampling_rate=16000, return_tensors="pt", padding=True
        )
        logits = model(inputs.input_values.to(self.device)).logits
        ids = torch.argmax(logits, dim=-1)
        return proc.batch_decode(ids)[0].strip()

    def evaluate(self, wav_path: str, ref_text: str) -> dict:
        result = {}
        hyp = self.transcribe_whisper(wav_path)
        wer, cer = compute_wer_cer(ref_text, hyp)
        result.update(whisper_hyp=hyp, whisper_wer=wer, whisper_cer=cer)

        hyp = self.transcribe_w2v2(wav_path)
        wer, cer = compute_wer_cer(ref_text, hyp)
        result.update(wav2vec2_hyp=hyp, wav2vec2_wer=wer, wav2vec2_cer=cer)

        return result
