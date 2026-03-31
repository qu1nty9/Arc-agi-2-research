from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import Grid, Task, load_challenges, load_solutions, resolve_data_dir
from .solvers import submission_v1


def build_submission(challenges: dict[str, Task]) -> dict[str, list[dict[str, Grid]]]:
    return {
        task_id: submission_v1(task)
        for task_id, task in challenges.items()
    }


def score_submission(
    submission: dict[str, list[dict[str, Grid]]],
    solutions: dict[str, list[Grid]],
) -> dict[str, float | int]:
    total_outputs = 0
    solved_outputs = 0
    solved_tasks = 0

    for task_id, target_grids in solutions.items():
        task_correct = 0
        attempts = submission[task_id]
        for prediction_pair, target_grid in zip(attempts, target_grids, strict=True):
            total_outputs += 1
            if (
                prediction_pair["attempt_1"] == target_grid
                or prediction_pair["attempt_2"] == target_grid
            ):
                solved_outputs += 1
                task_correct += 1
        if task_correct == len(target_grids):
            solved_tasks += 1

    return {
        "total_tasks": len(solutions),
        "total_outputs": total_outputs,
        "solved_tasks": solved_tasks,
        "solved_outputs": solved_outputs,
        "task_accuracy": solved_tasks / len(solutions),
        "output_accuracy": solved_outputs / total_outputs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a first Kaggle baseline submission.")
    parser.add_argument(
        "--split",
        choices=["training", "evaluation", "test"],
        default="test",
        help="Which split to generate predictions for.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional explicit ARC data directory.",
    )
    parser.add_argument(
        "--output",
        default="submission.json",
        help="Where to write the generated submission JSON.",
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="If set, score predictions for training or evaluation splits.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    challenges = load_challenges(args.split, data_dir)
    submission = build_submission(challenges)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(submission, output_file)
        output_file.write("\n")
    print(f"Wrote submission to {output_path} using data from {data_dir}.")

    if args.score:
        if args.split == "test":
            raise SystemExit("Cannot score the test split without ground truth.")
        solutions = load_solutions(args.split, data_dir)
        metrics = score_submission(submission, solutions)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
