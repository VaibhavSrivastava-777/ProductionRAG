from __future__ import annotations

import json
from pathlib import Path
from typing import List

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

from config.settings import settings
from src.pipeline import rag_pipeline


def load_golden_dataset(path: Path | None = None) -> List[dict]:
    path = path or settings.golden_dataset_path
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation() -> dict:
    data = load_golden_dataset()

    questions = [item["question"] for item in data]
    reference_answers = [item["reference_answer"] for item in data]

    model_answers = []
    contexts = []

    for q in questions:
        resp = rag_pipeline.run(q)
        model_answers.append(resp.answer)
        contexts.append([c.chunk_text for c in resp.citations])

    dataset = {
        "question": questions,
        "answer": model_answers,
        "contexts": contexts,
        "ground_truth": reference_answers,
    }

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    scores = {m.name: float(result[m.name]) for m in result}

    # Persist for frontend
    out_path = Path("data/last_eval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)

    return scores

