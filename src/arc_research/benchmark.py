from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import Grid, Task, load_split
from .solvers import SOLVERS, TaskSolver


@dataclass
class Metrics:
    tasks: int
    outputs: int
    solved_tasks: int
    solved_outputs: int
    task_accuracy: float
    output_accuracy: float


@dataclass
class SplitReport:
    split: str
    overall: Metrics
    families: dict[str, Metrics]


@dataclass
class Comparison:
    split: str
    candidate: Metrics
    reference: Metrics
    task_accuracy_delta: float
    output_accuracy_delta: float


def score_task_predictions(
    prediction_pairs: list[dict[str, Grid]],
    targets: list[Grid],
) -> tuple[int, int]:
    solved_outputs = 0
    for prediction_pair, target in zip(prediction_pairs, targets, strict=True):
        if prediction_pair["attempt_1"] == target or prediction_pair["attempt_2"] == target:
            solved_outputs += 1
    solved_task = int(solved_outputs == len(targets))
    return solved_task, solved_outputs


def build_metrics(
    task_count: int,
    output_count: int,
    solved_tasks: int,
    solved_outputs: int,
) -> Metrics:
    return Metrics(
        tasks=task_count,
        outputs=output_count,
        solved_tasks=solved_tasks,
        solved_outputs=solved_outputs,
        task_accuracy=solved_tasks / task_count if task_count else 0.0,
        output_accuracy=solved_outputs / output_count if output_count else 0.0,
    )


def family_filters() -> dict[str, callable]:
    return {
        "same_shape": lambda task: all(
            (len(pair["input"]), len(pair["input"][0]))
            == (len(pair["output"]), len(pair["output"][0]))
            for pair in task["train"]
        ),
        "shape_change": lambda task: any(
            (len(pair["input"]), len(pair["input"][0]))
            != (len(pair["output"]), len(pair["output"][0]))
            for pair in task["train"]
        ),
        "repeated_output": lambda task: len(
            {tuple(tuple(row) for row in pair["output"]) for pair in task["train"]}
        )
        < len(task["train"]),
        "single_test": lambda task: len(task["test"]) == 1,
        "multi_test": lambda task: len(task["test"]) > 1,
    }


def evaluate_solver_on_split(split: str, solver: TaskSolver) -> SplitReport:
    challenges, solutions = load_split(split)
    families = family_filters()
    family_counts = {
        family_name: {"tasks": 0, "outputs": 0, "solved_tasks": 0, "solved_outputs": 0}
        for family_name in families
    }

    total_tasks = 0
    total_outputs = 0
    solved_tasks = 0
    solved_outputs = 0

    for task_id, task in challenges.items():
        prediction_pairs = solver(task)
        task_solved, output_solved = score_task_predictions(prediction_pairs, solutions[task_id])
        total_tasks += 1
        total_outputs += len(task["test"])
        solved_tasks += task_solved
        solved_outputs += output_solved

        for family_name, family_filter in families.items():
            if family_filter(task):
                family_counts[family_name]["tasks"] += 1
                family_counts[family_name]["outputs"] += len(task["test"])
                family_counts[family_name]["solved_tasks"] += task_solved
                family_counts[family_name]["solved_outputs"] += output_solved

    family_reports = {
        family_name: build_metrics(
            task_count=counts["tasks"],
            output_count=counts["outputs"],
            solved_tasks=counts["solved_tasks"],
            solved_outputs=counts["solved_outputs"],
        )
        for family_name, counts in family_counts.items()
    }

    return SplitReport(
        split=split,
        overall=build_metrics(total_tasks, total_outputs, solved_tasks, solved_outputs),
        families=family_reports,
    )


def compare_reports(candidate: SplitReport, reference: SplitReport) -> Comparison:
    return Comparison(
        split=candidate.split,
        candidate=candidate.overall,
        reference=reference.overall,
        task_accuracy_delta=candidate.overall.task_accuracy - reference.overall.task_accuracy,
        output_accuracy_delta=candidate.overall.output_accuracy - reference.overall.output_accuracy,
    )


def gate_submission(candidate_reports: list[SplitReport], reference_reports: list[SplitReport]) -> dict[str, object]:
    comparisons = [
        compare_reports(candidate_report, reference_report)
        for candidate_report, reference_report in zip(candidate_reports, reference_reports, strict=True)
    ]
    comparison_by_split = {comparison.split: comparison for comparison in comparisons}

    reasons: list[str] = []
    ready = True

    evaluation = comparison_by_split.get("evaluation")
    if evaluation is None:
        ready = False
        reasons.append("Missing evaluation comparison.")
    else:
        if evaluation.output_accuracy_delta <= 0 and evaluation.task_accuracy_delta <= 0:
            ready = False
            reasons.append("No validation lift over the reference solver on the evaluation split.")

    training = comparison_by_split.get("training")
    if training is not None and training.output_accuracy_delta < -0.01:
        ready = False
        reasons.append("Training output accuracy regressed by more than 1 percentage point.")

    if ready:
        reasons.append("Candidate solver clears the local validation gate.")

    return {
        "ready_to_submit": ready,
        "reasons": reasons,
        "comparisons": [asdict(comparison) for comparison in comparisons],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline benchmark and submission gate for ARC solvers.")
    parser.add_argument(
        "--candidate",
        choices=sorted(SOLVERS),
        required=True,
        help="Candidate solver name.",
    )
    parser.add_argument(
        "--reference",
        choices=sorted(SOLVERS),
        required=True,
        help="Reference solver name.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path.",
    )
    return parser.parse_args()


def build_benchmark_report(candidate_name: str, reference_name: str) -> dict[str, object]:
    candidate_solver = SOLVERS[candidate_name]
    reference_solver = SOLVERS[reference_name]

    candidate_reports = [
        evaluate_solver_on_split("training", candidate_solver),
        evaluate_solver_on_split("evaluation", candidate_solver),
    ]
    reference_reports = [
        evaluate_solver_on_split("training", reference_solver),
        evaluate_solver_on_split("evaluation", reference_solver),
    ]

    return {
        "candidate": candidate_name,
        "reference": reference_name,
        "candidate_reports": [asdict(report) for report in candidate_reports],
        "reference_reports": [asdict(report) for report in reference_reports],
        "submission_gate": gate_submission(candidate_reports, reference_reports),
    }


def main() -> None:
    args = parse_args()
    report = build_benchmark_report(args.candidate, args.reference)
    serialized = json.dumps(report, indent=2)
    print(serialized)

    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
