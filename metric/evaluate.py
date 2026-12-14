"""Unified audio evaluation"""

from __future__ import annotations

import argparse
import os

import numpy as np
from tqdm import tqdm

from .asr import ASREvaluator
from .asv import ASVEvaluator
from .quality import QualityEvaluator
from .utils import build_flat_row, fmt_val, info, is_asr_rate, warn


class UnifiedEvaluator:
    def __init__(
        self,
        device: str = "cuda",
        enable_quality: bool = True,
        enable_asv: bool = True,
        enable_asr: bool = True,
        whisper_size: str = "base",
        w2v2_id: str = "facebook/wav2vec2-base-960h",
    ):
        self.enable_quality = enable_quality
        self.enable_asv = enable_asv
        self.enable_asr = enable_asr

        if enable_quality:
            info("Init Quality (PESQ/STOI/DNSMOS) ...")
            self.quality = QualityEvaluator()
        if enable_asv:
            info("Init ASV (ECAPA/x-vector/d-vector) ...")
            self.asv = ASVEvaluator(device=device)
        if enable_asr:
            info("Init ASR (Whisper/wav2vec2) ...")
            self.asr = ASREvaluator(whisper_size, w2v2_id, device)

    def evaluate_one(
        self,
        test_wav: str,
        ref_wav: str | None = None,
        ref_text: str | None = None,
    ) -> dict:
        result: dict = {}
        if self.enable_quality:
            result["quality"] = self.quality.evaluate(test_wav, ref_wav)
        if self.enable_asv and ref_wav and os.path.isfile(ref_wav):
            result["asv"] = self.asv.compare(test_wav, ref_wav)
        if self.enable_asr and ref_text:
            result["asr"] = self.asr.evaluate(test_wav, ref_text)
        return result


def run_batch(list_path: str, output_dir: str, evaluator: UnifiedEvaluator) -> None:
    rows = []
    with open(list_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if lineno == 1 and parts[0].lower() == "speaker":
                continue
            if len(parts) < 3:
                continue
            speaker, ref_wav, test_wav = parts[0], parts[1], parts[2]
            ref_text = parts[3].strip() if len(parts) > 3 else None
            if not os.path.isfile(test_wav):
                warn(f"Skip missing test audio: {test_wav}")
                continue
            rows.append((speaker, test_wav, ref_wav, ref_text))

    os.makedirs(output_dir, exist_ok=True)
    list_stem = os.path.splitext(os.path.basename(list_path))[0]
    per_file_path = os.path.join(output_dir, f"{list_stem}_results.txt")
    summary_path = os.path.join(output_dir, f"{list_stem}_summary.txt")

    with open(list_path, "r", encoding="utf-8") as f:
        raw_lines = [l.rstrip("\n") for l in f if l.strip()]
    orig_header = (
        raw_lines[0] if raw_lines[0].split("\t")[0].lower() == "speaker" else None
    )
    orig_data = raw_lines[1:] if orig_header else raw_lines

    acc: dict = {}
    result_rows = []
    metric_keys = None

    for speaker, test_wav, ref_wav, ref_text in tqdm(rows, desc="Evaluating", unit="audio"):
        res = evaluator.evaluate_one(test_wav, ref_wav, ref_text)
        flat = build_flat_row(res)
        if metric_keys is None:
            metric_keys = list(flat.keys())
        for k, v in flat.items():
            acc.setdefault(k, []).append(v)
        result_rows.append(flat)


    with open(per_file_path, "w", encoding="utf-8") as f:
        if orig_header:
            f.write(orig_header + "\t" + "\t".join(metric_keys) + "\n")
        else:
            f.write(
                "speaker\toriginal_audio\tprotect_audio\ttext\t"
                + "\t".join(metric_keys)
                + "\n"
            )
        for orig_line, flat in zip(orig_data, result_rows):
            if flat is None:
                metric_vals = "\t".join(["nan"] * len(metric_keys))
            else:
                metric_vals = "\t".join(
                    fmt_val(k, flat.get(k, float("nan"))) for k in metric_keys
                )
            f.write(orig_line + "\t" + metric_vals + "\n")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("metric\tmean\tstd\tmin\tmax\tcount\n")
        for k in metric_keys:
            vals = [v for v in acc.get(k, []) if isinstance(v, float) and not np.isnan(v)]
            if not vals:
                f.write(f"{k}\tnan\tnan\tnan\tnan\t0\n")
                continue
            scale = 100.0 if is_asr_rate(k) else 1.0
            f.write(
                f"{k}\t{np.mean(vals)*scale:.2f}\t{np.std(vals)*scale:.2f}\t"
                f"{np.min(vals)*scale:.2f}\t{np.max(vals)*scale:.2f}\t{len(vals)}\n"
            )

    print("\n" + "=" * 80)
    print(f"{'Metric':<42} {'Mean':>9}  {'Std':>9}  {'Min':>9}  {'Max':>9}")
    print("-" * 80)
    for k in metric_keys:
        vals = [v for v in acc.get(k, []) if isinstance(v, float) and not np.isnan(v)]
        if not vals:
            print(f"  {k:<40} {'nan':>9}")
            continue
        scale = 100.0 if is_asr_rate(k) else 1.0
        unit = "%" if is_asr_rate(k) else " "
        print(
            f"  {k:<40} {np.mean(vals)*scale:>8.2f}{unit}  {np.std(vals)*scale:>8.2f}{unit}"
            f"  {np.min(vals)*scale:>8.2f}{unit}  {np.max(vals)*scale:>8.2f}{unit}"
        )
    print("=" * 80)
    info(f"Per-file results -> {per_file_path}")
    info(f"Summary          -> {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified audio evaluator: Quality + ASV + ASR"
    )
    parser.add_argument("--list", required=True, help="Input TSV list path")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--whisper_size", default="base")
    parser.add_argument("--w2v2_id", default="facebook/wav2vec2-base-960h")
    parser.add_argument("--no_quality", action="store_true")
    parser.add_argument("--no_asv", action="store_true")
    parser.add_argument("--no_asr", action="store_true")
    args = parser.parse_args()

    evaluator = UnifiedEvaluator(
        device=args.device,
        enable_quality=not args.no_quality,
        enable_asv=not args.no_asv,
        enable_asr=not args.no_asr,
        whisper_size=args.whisper_size,
        w2v2_id=args.w2v2_id,
    )
    run_batch(args.list, args.output_dir, evaluator)


if __name__ == "__main__":
    main()
