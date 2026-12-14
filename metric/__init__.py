__all__ = [
    "QualityEvaluator",
    "ASVEvaluator",
    "ASREvaluator",
    "UnifiedEvaluator",
    "run_batch",
]


def __getattr__(name: str):
    if name in ("UnifiedEvaluator", "run_batch"):
        from .evaluate import UnifiedEvaluator, run_batch

        return UnifiedEvaluator if name == "UnifiedEvaluator" else run_batch
    if name == "QualityEvaluator":
        from .quality import QualityEvaluator

        return QualityEvaluator
    if name == "ASVEvaluator":
        from .asv import ASVEvaluator

        return ASVEvaluator
    if name == "ASREvaluator":
        from .asr import ASREvaluator

        return ASREvaluator
    raise AttributeError(name)
