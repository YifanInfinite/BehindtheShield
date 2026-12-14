"""Speech Quality: PESQ, STOI (ref), DNSMOS (no-ref)"""

# Quality evaluation (PESQ / STOI / DNSMOS) depends on **SpeechScore** .

from __future__ import annotations

import functools
import os
import sys
import types

import numpy as np
import resampy
import soundfile as sf

from .utils import flatten, warn

_SPEECHSCORE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "speechscore")

if _SPEECHSCORE_ROOT not in sys.path:
    sys.path.insert(0, _SPEECHSCORE_ROOT)

_orig_cwd = os.getcwd()
os.chdir(_SPEECHSCORE_ROOT)
try:
    from speechscore import SpeechScore
finally:
    os.chdir(_orig_cwd)


def _in_speechscore_dir(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        cwd = os.getcwd()
        os.chdir(_SPEECHSCORE_ROOT)
        try:
            return fn(*args, **kwargs)
        finally:
            os.chdir(cwd)

    return wrapper


def _audio_reader_16k(self, test_path, reference_path, target_sr: int = 16000):
    def _load_mono_16k(path):
        audio, sr = sf.read(path, always_2d=True)
        if audio.shape[1] > 1:
            audio = audio[..., 0:1]
        if sr != target_sr:
            audio = resampy.resample(audio, sr, target_sr, axis=0)
        return audio

    audios = [_load_mono_16k(test_path)]
    if reference_path is not None:
        audios.append(_load_mono_16k(reference_path))

    maxlen = max(a.shape[0] for a in audios)
    for i, audio in enumerate(audios):
        if audio.shape[0] != maxlen:
            padded = np.zeros((maxlen,), dtype=np.float32)
            padded[: audio.shape[0]] = audio[..., 0]
            audios[i] = padded
        else:
            audios[i] = audio[..., 0].astype(np.float32)

    return {"audio": audios, "rate": target_sr}


def _patch_scorer_16k(scorer):
    scorer.audio_reader = types.MethodType(_audio_reader_16k, scorer)


class QualityEvaluator:
    @_in_speechscore_dir
    def __init__(self):
        self._scorer_ref = SpeechScore(["PESQ", "STOI"])
        self._scorer_noref = SpeechScore(["DNSMOS"])
        _patch_scorer_16k(self._scorer_ref)
        _patch_scorer_16k(self._scorer_noref)

    def evaluate(self, test_wav: str, ref_wav: str | None = None) -> dict:
        result = {}
        result.update(flatten(self._call_noref(test_wav)))

        if ref_wav and os.path.isfile(ref_wav):
            result.update(flatten(self._call_ref(test_wav, ref_wav)))

        return result

    @_in_speechscore_dir
    def _call_noref(self, test_wav: str):
        return self._scorer_noref(
            test_path=test_wav,
            reference_path=None,
            window=None,
            score_rate=16000,
            return_mean=False,
        )

    @_in_speechscore_dir
    def _call_ref(self, test_wav: str, ref_wav: str):
        return self._scorer_ref(
            test_path=test_wav,
            reference_path=ref_wav,
            window=None,
            score_rate=16000,
            return_mean=False,
        )
