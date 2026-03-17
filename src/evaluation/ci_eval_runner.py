from __future__ import annotations

import sys

from src.evaluation.ragas_evaluator import run_evaluation
from src.evaluation.threshold_config import EVAL_THRESHOLDS


def main() -> int:
    scores = run_evaluation()
    failed = []
    for metric, threshold in EVAL_THRESHOLDS.items():
        value = scores.get(metric, 0.0)
        if value < threshold:
            failed.append((metric, value, threshold))

    if failed:
        messages = []
        for metric, value, threshold in failed:
            messages.append(
                f"{metric.capitalize()} dropped to {value:.2f} — below threshold of {threshold:.2f}."
            )
        for msg in messages:
            print(msg)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

