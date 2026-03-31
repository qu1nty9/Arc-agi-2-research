from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import Grid, Task, load_split
from .objects import extract_components, select_color, select_component
from .solvers import (
    COLOR_RENDERS,
    COLOR_SELECTORS,
    COMPONENT_RENDERS,
    COMPONENT_SELECTORS,
    adaptive_fallback,
    color_union_dsl,
    component_render_dsl,
    monochrome_hole_fill,
    object_attempt,
    object_attempt_v2,
    payload_marker_recolor,
    relational_component_dsl,
    rigid_attempt,
)

HeuristicFn = callable

HEURISTICS = {
    "payload_marker_recolor": payload_marker_recolor,
    "relational_component_dsl": relational_component_dsl,
    "component_render_dsl": component_render_dsl,
    "color_union_dsl": color_union_dsl,
    "monochrome_hole_fill": monochrome_hole_fill,
    "object_attempt": object_attempt,
    "object_attempt_v2": object_attempt_v2,
    "rigid_attempt": rigid_attempt,
    "adaptive_fallback": adaptive_fallback,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnostics for ARC heuristic portfolios and DSL ambiguity.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of top heuristic portfolios to keep per split.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path.",
    )
    return parser.parse_args()


def prediction_for_heuristic(task: Task, heuristic_name: str) -> list[Grid] | None:
    return HEURISTICS[heuristic_name](task)


def pair_score(attempt_1: list[Grid], attempt_2: list[Grid], targets: list[Grid]) -> tuple[int, int]:
    solved_outputs = 0
    for prediction_1, prediction_2, target in zip(attempt_1, attempt_2, targets, strict=True):
        solved_outputs += int(prediction_1 == target or prediction_2 == target)
    solved_task = int(solved_outputs == len(targets))
    return solved_task, solved_outputs


def evaluate_portfolios(split: str, top_k: int) -> list[dict[str, object]]:
    challenges, solutions = load_split(split)
    cached_predictions: dict[str, dict[str, list[Grid] | None]] = {}

    for task_id, task in challenges.items():
        cached_predictions[task_id] = {
            heuristic_name: prediction_for_heuristic(task, heuristic_name)
            for heuristic_name in HEURISTICS
        }

    scored_pairs: list[dict[str, object]] = []
    heuristic_names = list(HEURISTICS)
    for first_name in heuristic_names:
        for second_name in heuristic_names:
            solved_tasks = 0
            solved_outputs = 0
            for task_id, task in challenges.items():
                attempt_1 = cached_predictions[task_id][first_name]
                attempt_2 = cached_predictions[task_id][second_name]
                if attempt_1 is None:
                    attempt_1 = cached_predictions[task_id]["rigid_attempt"]
                if attempt_2 is None:
                    attempt_2 = cached_predictions[task_id]["adaptive_fallback"]
                assert attempt_1 is not None
                assert attempt_2 is not None
                task_solved, output_solved = pair_score(attempt_1, attempt_2, solutions[task_id])
                solved_tasks += task_solved
                solved_outputs += output_solved

            scored_pairs.append(
                {
                    "attempt_1": first_name,
                    "attempt_2": second_name,
                    "solved_tasks": solved_tasks,
                    "solved_outputs": solved_outputs,
                }
            )

    return sorted(
        scored_pairs,
        key=lambda item: (
            -int(item["solved_tasks"]),
            -int(item["solved_outputs"]),
            str(item["attempt_1"]),
            str(item["attempt_2"]),
        ),
    )[:top_k]


def component_candidates(task: Task) -> set[tuple[str, str]]:
    candidate_rules: set[tuple[str, str]] | None = None
    for pair in task["train"]:
        selectors = {
            selector_name: select_component(extract_components(pair["input"]), selector_name)
            for selector_name in COMPONENT_SELECTORS
        }
        valid_rules: set[tuple[str, str]] = set()
        for selector_name, component in selectors.items():
            if component is None:
                continue
            for render_name, render in COMPONENT_RENDERS.items():
                if render(component) == pair["output"]:
                    valid_rules.add((selector_name, render_name))
        candidate_rules = valid_rules if candidate_rules is None else candidate_rules & valid_rules
        if not candidate_rules:
            return set()
    return candidate_rules or set()


def color_candidates(task: Task) -> set[tuple[str, str]]:
    candidate_rules: set[tuple[str, str]] | None = None
    for pair in task["train"]:
        valid_rules: set[tuple[str, str]] = set()
        for selector_name in COLOR_SELECTORS:
            color = select_color(pair["input"], selector_name)
            if color is None:
                continue
            for render_name, render in COLOR_RENDERS.items():
                prediction = render(pair["input"], color)
                if prediction is not None and prediction == pair["output"]:
                    valid_rules.add((selector_name, render_name))
        candidate_rules = valid_rules if candidate_rules is None else candidate_rules & valid_rules
        if not candidate_rules:
            return set()
    return candidate_rules or set()


def find_solving_component_rules(task: Task, targets: list[Grid], candidate_rules: set[tuple[str, str]]) -> list[tuple[str, str]]:
    solving_rules: list[tuple[str, str]] = []
    for selector_name, render_name in sorted(candidate_rules):
        ok = True
        for example, target in zip(task["test"], targets, strict=True):
            component = select_component(extract_components(example["input"]), selector_name)
            if component is None or COMPONENT_RENDERS[render_name](component) != target:
                ok = False
                break
        if ok:
            solving_rules.append((selector_name, render_name))
    return solving_rules


def find_solving_color_rules(task: Task, targets: list[Grid], candidate_rules: set[tuple[str, str]]) -> list[tuple[str, str]]:
    solving_rules: list[tuple[str, str]] = []
    for selector_name, render_name in sorted(candidate_rules):
        ok = True
        for example, target in zip(task["test"], targets, strict=True):
            color = select_color(example["input"], selector_name)
            if color is None:
                ok = False
                break
            prediction = COLOR_RENDERS[render_name](example["input"], color)
            if prediction is None or prediction != target:
                ok = False
                break
        if ok:
            solving_rules.append((selector_name, render_name))
    return solving_rules


def analyze_ambiguity() -> dict[str, list[dict[str, object]]]:
    challenges, solutions = load_split("training")
    component_report: list[dict[str, object]] = []
    color_report: list[dict[str, object]] = []

    for task_id, task in challenges.items():
        component_rules = component_candidates(task)
        if len(component_rules) > 1:
            component_report.append(
                {
                    "task_id": task_id,
                    "candidate_rules": [list(rule) for rule in sorted(component_rules)],
                    "solving_rules": [
                        list(rule)
                        for rule in find_solving_component_rules(task, solutions[task_id], component_rules)
                    ],
                }
            )

        color_rules = color_candidates(task)
        if len(color_rules) > 1:
            color_report.append(
                {
                    "task_id": task_id,
                    "candidate_rules": [list(rule) for rule in sorted(color_rules)],
                    "solving_rules": [
                        list(rule) for rule in find_solving_color_rules(task, solutions[task_id], color_rules)
                    ],
                }
            )

    return {
        "component_render_dsl": component_report,
        "color_union_dsl": color_report,
    }


def build_report(top_k: int) -> dict[str, object]:
    return {
        "top_k": top_k,
        "heuristic_portfolios": {
            "training": evaluate_portfolios("training", top_k),
            "evaluation": evaluate_portfolios("evaluation", top_k),
        },
        "ambiguity": analyze_ambiguity(),
    }


def main() -> None:
    args = parse_args()
    report = build_report(args.top_k)
    serialized = json.dumps(report, indent=2)
    print(serialized)

    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
