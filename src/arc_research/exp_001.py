from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass

from .data import count_same_shape_tasks, load_split
from .global_transform import fit_rigid_hypothesis, predict_task


@dataclass
class SplitMetrics:
    split: str
    total_tasks: int
    total_outputs: int
    same_shape_tasks: int
    solved_tasks: int
    solved_outputs: int
    task_accuracy: float
    output_accuracy: float
    solved_task_ids: list[str]
    transform_counts: dict[str, int]


@dataclass
class HypothesisReport:
    hypothesis_id: str
    description: str
    transforms: list[str]
    training: SplitMetrics
    evaluation: SplitMetrics


def evaluate_split(split: str, transform_names: list[str]) -> SplitMetrics:
    challenges, solutions = load_split(split)
    solved_task_ids: list[str] = []
    transform_counts: Counter[str] = Counter()
    solved_tasks = 0
    solved_outputs = 0

    for task_id, task in challenges.items():
        fitted = fit_rigid_hypothesis(task, transform_names)
        if fitted is None:
            continue
        predictions = predict_task(task, fitted)
        correct_outputs = sum(
            prediction == target
            for prediction, target in zip(predictions, solutions[task_id], strict=True)
        )
        solved_outputs += correct_outputs
        if correct_outputs == len(task["test"]):
            solved_tasks += 1
            solved_task_ids.append(task_id)
            transform_counts[fitted.transform_name] += 1

    total_tasks = len(challenges)
    total_outputs = sum(len(task["test"]) for task in challenges.values())
    return SplitMetrics(
        split=split,
        total_tasks=total_tasks,
        total_outputs=total_outputs,
        same_shape_tasks=count_same_shape_tasks(challenges),
        solved_tasks=solved_tasks,
        solved_outputs=solved_outputs,
        task_accuracy=solved_tasks / total_tasks,
        output_accuracy=solved_outputs / total_outputs,
        solved_task_ids=solved_task_ids,
        transform_counts=dict(transform_counts),
    )


def build_report() -> dict[str, object]:
    hypotheses = [
        (
            "HYP-001",
            "Identity transform plus bijective color remapping.",
            ["identity"],
        ),
        (
            "HYP-002",
            "Single D4 rigid transform plus bijective color remapping.",
            [
                "identity",
                "rot90",
                "rot180",
                "rot270",
                "flip_h",
                "flip_v",
                "transpose",
                "anti_transpose",
            ],
        ),
    ]

    reports = []
    for hypothesis_id, description, transform_names in hypotheses:
        reports.append(
            HypothesisReport(
                hypothesis_id=hypothesis_id,
                description=description,
                transforms=transform_names,
                training=evaluate_split("training", transform_names),
                evaluation=evaluate_split("evaluation", transform_names),
            )
        )

    return {"experiment_id": "exp_001", "reports": [asdict(report) for report in reports]}


if __name__ == "__main__":
    print(json.dumps(build_report(), indent=2, sort_keys=False))

