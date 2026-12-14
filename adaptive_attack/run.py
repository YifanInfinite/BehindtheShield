"""Run all 16 adaptive attacks"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import librosa
import soundfile as sf
import yaml

from .audio_attacks import ALL_ATTACKS, RESTORATION_ATTACKS, AudioAttacks


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_audio_files(input_path: Path) -> list[Path]:
    if input_path.suffix == ".txt":
        files = []
        with input_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if not parts:
                    continue
                p = Path(parts[1] if len(parts) >= 2 else parts[0])
                if p.exists():
                    files.append(p)
        return files
    return sorted(list(input_path.rglob("*.wav")) + list(input_path.rglob("*.flac")))


def apply_attack(attacker: AudioAttacks, method: str, audio, params: dict):
    filt = params.get("filter", {})
    if method == "quantization":
        return attacker.quantization(audio, bit_depth=params.get("quantization_bits", 8))
    if method == "add_gaussian_noise":
        return attacker.add_gaussian_noise(audio, snr_db=params.get("gaussian_snr_db", 20))
    if method == "pitch_shift":
        return attacker.pitch_shift(audio, n_steps=params.get("pitch_shift_steps", 2))
    if method == "speed_change":
        return attacker.speed_change(audio, speed_factor=params.get("speed_factor", 1.2))
    if method == "low_pass_filter":
        return attacker.low_pass_filter(audio, cutoff=filt.get("low_pass_cutoff", 3400))
    if method == "high_pass_filter":
        return attacker.high_pass_filter(audio, cutoff=filt.get("high_pass_cutoff", 300))
    if method == "band_pass_filter":
        return attacker.band_pass_filter(
            audio, low=filt.get("low", 300), high=filt.get("high", 3400)
        )
    if method == "apply_rir":
        rir = params.get("rir_simulation", {})
        if rir.get("use_random", False):
            return attacker.apply_rir(audio, ranges=rir)
        return attacker.apply_rir(
            audio,
            room_dim=rir.get("fixed_room_dim"),
            absorption=rir.get("fixed_absorption"),
        )
    return getattr(attacker, method)(audio)


def main():
    parser = argparse.ArgumentParser(description="Run 16 adaptive attacks.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).with_name("config.yaml")),
    )
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Subset of attack names; default = all 16.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    params = cfg.get("attack_params", {})
    sr = int(params.get("sample_rate", 16000))
    methods = args.methods or list(ALL_ATTACKS)

    attacker = AudioAttacks(sample_rate=sr, credentials=cfg.get("credentials", {}))

    input_dir = Path(cfg["paths"]["input_dir"])
    output_dir = Path(cfg["paths"]["output_dir"])
    files = collect_audio_files(input_dir)

    target_count = int(cfg.get("sample_count", 0) or 0)
    if target_count > 0 and len(files) > target_count:
        random.seed(cfg.get("seed", 42))
        files = random.sample(sorted(files), target_count)

    print(f"files={len(files)}  methods={methods}")
    print(f"output -> {output_dir}")

    for audio_path in files:
        print(f"\n>>> {audio_path.name}")
        try:
            audio, _ = librosa.load(str(audio_path), sr=sr)
        except Exception as e:
            print(f"  [fail] load: {e}")
            continue

        for method in methods:
            out_path = output_dir / method / audio_path.name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists():
                continue
            if method in RESTORATION_ATTACKS and method not in attacker._restorers:
                print(f"  [skip] {method}: model not loaded")
                continue
            proc = apply_attack(attacker, method, audio, params)
            sf.write(str(out_path), proc, sr)


    print("\ndone.")


if __name__ == "__main__":
    main()
