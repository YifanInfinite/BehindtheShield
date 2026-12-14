"""16 adaptive attacks: channel / filter / restoration / environment."""

from __future__ import annotations
import io
import os
import random
import sys
import tempfile
from pathlib import Path
import librosa
import numpy as np
import pyroomacoustics as pra
import scipy.signal as signal
import soundfile as sf

# audio-processing adaptive attacks

CHANNEL_ATTACKS = (
    "quantization",
    "tanh_distortion",
    "aac_simulation",
    "opus_simulation",
)
FILTER_ATTACKS = (
    "low_pass_filter",
    "high_pass_filter",
    "band_pass_filter",
    "time_masking",
)
RESTORATION_ATTACKS = (
    "sepformer_denoise",
    "mpsenet_denoise",
    "clearervoice_denoise",
    "cleanunet_denoise",
)
ENVIRONMENT_ATTACKS = (
    "add_gaussian_noise",
    "speed_change",
    "pitch_shift",
    "apply_rir",
)

ALL_ATTACKS = CHANNEL_ATTACKS + FILTER_ATTACKS + RESTORATION_ATTACKS + ENVIRONMENT_ATTACKS


class AudioAttacks:
    def __init__(self, sample_rate: int = 16000, credentials: dict | None = None):
        self.sr = sample_rate
        self._restorers: dict = {}
        if credentials:
            self.load_restorers(credentials)

    # channel-based

    def quantization(self, audio: np.ndarray, bit_depth: int = 8) -> np.ndarray:
        audio = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
        max_int = 2 ** (bit_depth - 1)
        q = np.clip(np.round(audio * max_int), -max_int, max_int - 1)
        return (q / max_int).astype(np.float32)

    def tanh_distortion(self, audio: np.ndarray, gain: float = 2.0) -> np.ndarray:
        return np.tanh(audio * gain).astype(np.float32)

    def aac_simulation(self, audio: np.ndarray) -> np.ndarray:
        D = librosa.stft(audio)
        mag, phase = librosa.magphase(D)
        mag[mag < np.max(mag) * 0.01] = 0
        return librosa.istft(mag * phase, length=len(audio)).astype(np.float32)

    def opus_simulation(self, audio: np.ndarray) -> np.ndarray:
        with io.BytesIO() as buf:
            sf.write(buf, audio, self.sr, format="OGG", subtype="OPUS")
            buf.seek(0)
            out, _ = sf.read(buf)
        n = min(len(audio), len(out))
        return np.asarray(out[:n], dtype=np.float32)


    # filter-based

    def low_pass_filter(self, audio: np.ndarray, cutoff: float = 3400) -> np.ndarray:
        sos = signal.butter(10, cutoff, "lp", fs=self.sr, output="sos")
        return signal.sosfilt(sos, audio).astype(np.float32)

    def high_pass_filter(self, audio: np.ndarray, cutoff: float = 300) -> np.ndarray:
        sos = signal.butter(10, cutoff, "hp", fs=self.sr, output="sos")
        return signal.sosfilt(sos, audio).astype(np.float32)

    def band_pass_filter(
        self, audio: np.ndarray, low: float = 300, high: float = 3400
    ) -> np.ndarray:
        sos = signal.butter(10, [low, high], "bp", fs=self.sr, output="sos")
        return signal.sosfilt(sos, audio).astype(np.float32)

    def time_masking(self, audio: np.ndarray, mask_duration: float = 0.1) -> np.ndarray:
        out = audio.copy()
        mask_len = int(self.sr * mask_duration)
        if len(audio) > mask_len:
            start = np.random.randint(0, len(audio) - mask_len)
            out[start : start + mask_len] = 0
        return out.astype(np.float32)

    # environment-based

    def add_gaussian_noise(self, audio: np.ndarray, snr_db: float = 20) -> np.ndarray:
        audio_pwr = float(np.mean(audio**2))
        noise_pwr = audio_pwr / (10 ** (snr_db / 10))
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, np.sqrt(noise_pwr), len(audio))
        return (audio + noise).astype(np.float32)

    def speed_change(self, audio: np.ndarray, speed_factor: float = 1.2) -> np.ndarray:
        return librosa.effects.time_stretch(audio, rate=speed_factor).astype(np.float32)

    def pitch_shift(self, audio: np.ndarray, n_steps: float = 2) -> np.ndarray:
        return librosa.effects.pitch_shift(
            audio, sr=self.sr, n_steps=n_steps
        ).astype(np.float32)

    def apply_rir(
        self,
        audio: np.ndarray,
        room_dim=None,
        absorption=None,
        ranges=None,
    ) -> np.ndarray:
        if ranges is not None:
            d_min, d_max = ranges["dim_range"]["min"], ranges["dim_range"]["max"]
            room_dim = [random.uniform(d_min[i], d_max[i]) for i in range(3)]
            absorption = random.uniform(
                ranges["abs_range"]["min"], ranges["abs_range"]["max"]
            )

        room_dim = room_dim or [5.0, 4.0, 3.0]
        absorption = 0.2 if absorption is None else absorption

        room = pra.ShoeBox(
            room_dim,
            fs=self.sr,
            materials=pra.Material(absorption),
            max_order=15,
        )
        room.add_source([1.0, 1.0, 1.0], signal=audio)
        mic_loc = [
            max(1.5, room_dim[0] - 1.5),
            max(1.5, room_dim[1] - 1.5),
            min(1.5, room_dim[2] - 0.5),
        ]
        room.add_microphone(mic_loc)
        room.simulate()

        out = room.mic_array.signals[0]
        n = min(len(audio), len(out))
        out = out[:n]
        peak = np.max(np.abs(out))
        if peak > 0:
            out = out * (np.max(np.abs(audio)) / peak)
        return out.astype(np.float32)

    # restoration-based

    def load_restorers(self, credentials: dict | None = None) -> None:
        credentials = credentials or {}
        self._restorers = {}

        def _try(name: str, factory):
            try:
                self._restorers[name] = factory()
            except Exception as e:
                print(f"[warn] {name} unavailable: {e}")

        _try(
            "sepformer_denoise",
            lambda: _SepformerDenoiser(
                savedir=credentials.get("sepformer_savedir", "pretrained_models/sepformer")
            ),
        )
        _try("clearervoice_denoise", _ClearerVoiceDenoiser)

        if credentials.get("mpsenet_path"):
            _try(
                "mpsenet_denoise",
                lambda: _MPSENetDenoiser(
                    checkpoint_path=credentials["mpsenet_path"],
                    mpsenet_root=credentials.get("mpsenet_root"),
                ),
            )
        if credentials.get("cleanunet_ckpt_path"):
            _try(
                "cleanunet_denoise",
                lambda: _CleanUNetDenoiser(
                    ckpt_iter=credentials["cleanunet_ckpt_path"],
                    cleanunet_root=credentials.get("cleanunet_root"),
                    config_path=credentials.get("cleanunet_config"),
                ),
            )

    def _run_restorer(self, name: str, audio: np.ndarray) -> np.ndarray:
        model = self._restorers.get(name)
        if model is None:
            raise RuntimeError(f"{name} not loaded; call load_restorers() first")
        return model.process(audio, self.sr)

    def sepformer_denoise(self, audio: np.ndarray) -> np.ndarray:
        return self._run_restorer("sepformer_denoise", audio)

    def clearervoice_denoise(self, audio: np.ndarray) -> np.ndarray:
        return self._run_restorer("clearervoice_denoise", audio)

    def mpsenet_denoise(self, audio: np.ndarray) -> np.ndarray:
        return self._run_restorer("mpsenet_denoise", audio)

    def cleanunet_denoise(self, audio: np.ndarray) -> np.ndarray:
        return self._run_restorer("cleanunet_denoise", audio)


# restoration backends
import torch
from speechbrain.inference.separation import SepformerSeparation
import torchaudio
import torch
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

class _SepformerDenoiser:
    def __init__(self, savedir: str = "pretrained_models/sepformer", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SepformerSeparation.from_hparams(
            source="speechbrain/sepformer-dns4-16k-enhancement",
            savedir=savedir,
            run_opts={"device": self.device},
        )

    def process(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        x = torch.from_numpy(np.asarray(audio, dtype=np.float32)).float().to(self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if sr != 16000:
            x = torchaudio.transforms.Resample(sr, 16000).to(self.device)(x)

        with torch.no_grad():
            enhanced = self.model.separate_batch(x)
            y = enhanced[0, :, 0]
            if sr != 16000:
                y = torchaudio.transforms.Resample(16000, sr).to(self.device)(
                    y.unsqueeze(0)
                ).squeeze(0)
            out = y.cpu().numpy()

        peak = np.abs(out).max()
        if peak > 1.0:
            out = out / peak * 0.9
        return out.astype(np.float32)


class _ClearerVoiceDenoiser:
    def __init__(self, device: str = "gpu"):
        self.pipe = pipeline(
            Tasks.acoustic_noise_suppression,
            model="damo/speech_frcrn_ans_cirm_16k",
            device=device,
        )

    def process(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            sf.write(path, audio, sr)
            raw = self.pipe(path)["output_pcm"]
            if isinstance(raw, (bytes, bytearray)):
                out = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            else:
                out = np.asarray(raw)
                if out.dtype == np.int16:
                    out = out.astype(np.float32) / 32768.0
            return out.flatten().astype(np.float32)
        finally:
            if os.path.exists(path):
                os.remove(path)


class _MPSENetDenoiser:
    def __init__(self, checkpoint_path: str, mpsenet_root: str | None = None):
        root = Path(mpsenet_root) if mpsenet_root else Path(checkpoint_path).resolve().parents[2]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from inference_noise import MPSENetDenoiser as _Impl  # type: ignore

        self._impl = _Impl(checkpoint_path=checkpoint_path)

    def process(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        return np.asarray(self._impl.process(audio), dtype=np.float32)


class _CleanUNetDenoiser:
    def __init__(
        self,
        ckpt_iter: str,
        cleanunet_root: str | None = None,
        config_path: str | None = None,
    ):
        root = Path(cleanunet_root) if cleanunet_root else Path(ckpt_iter).resolve().parents[3]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        if config_path is None:
            config_path = str(root / "configs" / "DNS-large-high.json")
        from denoise import CleanUNetDenoiser as _Impl 

        self._impl = _Impl(config_path=config_path, ckpt_iter=ckpt_iter)

    def process(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        return np.asarray(self._impl.process(audio, sr), dtype=np.float32)
