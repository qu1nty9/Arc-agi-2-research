from __future__ import annotations

from collections import deque
from typing import Callable

from .data import Grid, Task
from .global_transform import TRANSFORMS, fit_rigid_hypothesis, predict_task
from .objects import (
    clone_grid,
    color_cells,
    crop_color_union,
    crop_component,
    extract_components,
    fill_color_union_bbox,
    fill_component_bbox,
    keep_color_same_shape,
    nonzero_colors,
    outline_component_bbox,
    remove_color_same_shape,
    select_color,
    select_component,
    select_related_component,
)
from .scene import (
    SCENE_COMPONENT_RENDERS,
    SCENE_COMPONENT_SELECTORS,
    render_scene_component,
    select_scene_component,
)

AttemptPair = dict[str, Grid]
TaskSolver = Callable[[Task], list[AttemptPair]]

COMPONENT_SELECTORS = [
    "largest",
    "smallest",
    "topmost",
    "bottommost",
    "leftmost",
    "rightmost",
    "largest_bbox",
    "smallest_bbox",
    "only_border_touching",
    "only_interior",
    "unique_color_component",
    "max_color_mass_largest",
    "min_color_mass_largest",
]

COMPONENT_RENDERS = {
    "crop": crop_component,
    "fill_bbox": fill_component_bbox,
    "outline_bbox": outline_component_bbox,
}

COLOR_SELECTORS = [
    "max_mass",
    "min_mass",
    "max_color",
    "min_color",
    "unique_color",
]

COLOR_RENDERS = {
    "crop_union": crop_color_union,
    "fill_union_bbox": fill_color_union_bbox,
    "same_shape_keep_color": keep_color_same_shape,
    "same_shape_remove_color": remove_color_same_shape,
}

RELATED_COMPONENT_FILTERS = [
    "any",
    "different_color",
    "same_color",
    "singleton",
    "non_singleton",
]

RELATED_COMPONENT_RELATIONS = [
    "nearest",
    "farthest",
    "above",
    "below",
    "left_of",
    "right_of",
]

RELATED_COMPONENT_RENDERS = [
    "crop",
    "fill_bbox",
    "outline_bbox",
    "same_shape_keep",
    "color_patch",
]

RELATED_ANCHOR_PRIORITY = {
    "largest": 0,
    "largest_bbox": 1,
    "max_color_mass_largest": 2,
    "unique_color_component": 3,
    "smallest": 4,
    "smallest_bbox": 5,
    "min_color_mass_largest": 6,
    "only_interior": 7,
    "only_border_touching": 8,
    "topmost": 9,
    "leftmost": 10,
    "rightmost": 11,
    "bottommost": 12,
}

RELATED_FILTER_PRIORITY = {
    "different_color": 0,
    "singleton": 1,
    "non_singleton": 2,
    "any": 3,
    "same_color": 4,
}

RELATED_RELATION_PRIORITY = {
    "nearest": 0,
    "above": 1,
    "below": 2,
    "left_of": 3,
    "right_of": 4,
    "farthest": 5,
}

RELATED_RENDER_PRIORITY = {
    "color_patch": 0,
    "crop": 1,
    "fill_bbox": 2,
    "outline_bbox": 3,
    "same_shape_keep": 4,
}

SCENE_SELECTOR_PRIORITY = {
    "unique_area": 0,
    "unique_bbox_area": 1,
    "unique_shape": 2,
    "unique_shape_border": 3,
    "unique_color_count": 4,
    "unique_direction_profile": 5,
    "unique_shape_direction_profile": 6,
}

SCENE_RENDER_PRIORITY = {
    "color_patch": 0,
    "crop": 1,
    "fill_bbox": 2,
    "outline_bbox": 3,
    "same_shape_keep": 4,
}


def copy_input_prediction(task: Task) -> list[Grid]:
    return [clone_grid(example["input"]) for example in task["test"]]


def repeated_output_fallback(task: Task) -> list[Grid] | None:
    """Reuse an exact train output only when it repeats across train pairs."""
    outputs = [tuple(tuple(row) for row in pair["output"]) for pair in task["train"]]
    output_counts: dict[tuple[tuple[int, ...], ...], int] = {}
    for output in outputs:
        output_counts[output] = output_counts.get(output, 0) + 1

    best_output, best_count = max(
        output_counts.items(),
        key=lambda item: (item[1], len(item[0]), len(item[0][0]) if item[0] else 0),
    )
    if best_count < 2:
        return None
    grid = [list(row) for row in best_output]
    return [clone_grid(grid) for _ in task["test"]]


def majority_fill_fallback(task: Task) -> list[Grid]:
    """Fill the most common output shape with the most common output color."""
    shape_counts: dict[tuple[int, int], int] = {}
    color_counts: dict[int, int] = {}

    for pair in task["train"]:
        shape = (len(pair["output"]), len(pair["output"][0]))
        shape_counts[shape] = shape_counts.get(shape, 0) + 1
        for row in pair["output"]:
            for cell in row:
                color_counts[cell] = color_counts.get(cell, 0) + 1

    height, width = max(shape_counts.items(), key=lambda item: item[1])[0]
    fill_color = max(color_counts.items(), key=lambda item: item[1])[0]
    grid = [[fill_color] * width for _ in range(height)]
    return [clone_grid(grid) for _ in task["test"]]


def adaptive_fallback(task: Task) -> list[Grid]:
    """Fallback family for the second attempt in the Kaggle baseline."""
    repeated_output = repeated_output_fallback(task)
    if repeated_output is not None:
        return repeated_output
    return majority_fill_fallback(task)


def rigid_attempt(task: Task) -> list[Grid]:
    """First attempt: rigid transform plus color remap, else copy input."""
    fitted = fit_rigid_hypothesis(task, list(TRANSFORMS))
    if fitted is None:
        return copy_input_prediction(task)
    return predict_task(task, fitted)


def pair_attempts(attempt_1: list[Grid], attempt_2: list[Grid]) -> list[AttemptPair]:
    return [
        {"attempt_1": grid_1, "attempt_2": grid_2}
        for grid_1, grid_2 in zip(attempt_1, attempt_2, strict=True)
    ]


def payload_marker_signature(cells: set[tuple[int, int]]) -> tuple[tuple[int, ...], ...]:
    rows = [row_idx for row_idx, _ in cells]
    cols = [col_idx for _, col_idx in cells]
    min_row, min_col = min(rows), min(cols)
    normalized = {(row_idx - min_row, col_idx - min_col) for row_idx, col_idx in cells}
    height = max(row_idx for row_idx, _ in normalized) + 1
    width = max(col_idx for _, col_idx in normalized) + 1
    return tuple(
        tuple(1 if (row_idx, col_idx) in normalized else 0 for col_idx in range(width))
        for row_idx in range(height)
    )


def payload_marker_recolor(task: Task) -> list[Grid] | None:
    """Marker component chooses the color; payload support determines geometry."""
    payload_color: int | None = None
    marker_color: int | None = None
    signature_to_output_color: dict[tuple[tuple[int, ...], ...], int] = {}

    for pair in task["train"]:
        input_grid = pair["input"]
        output_grid = pair["output"]
        if (len(input_grid), len(input_grid[0])) != (len(output_grid), len(output_grid[0])):
            return None

        input_colors = nonzero_colors(input_grid)
        output_colors = nonzero_colors(output_grid)
        if len(input_colors) != 2 or len(output_colors) != 1:
            return None

        input_supports = {color: color_cells(input_grid, color) for color in input_colors}
        output_support = {
            (row_idx, col_idx)
            for row_idx, row in enumerate(output_grid)
            for col_idx, cell in enumerate(row)
            if cell != 0
        }
        candidate_payloads = [color for color, support in input_supports.items() if support == output_support]
        if len(candidate_payloads) != 1:
            return None

        current_payload_color = candidate_payloads[0]
        current_marker_color = [color for color in input_colors if color != current_payload_color][0]
        if payload_color is None:
            payload_color = current_payload_color
            marker_color = current_marker_color
        elif payload_color != current_payload_color or marker_color != current_marker_color:
            return None

        signature = payload_marker_signature(input_supports[current_marker_color])
        output_color = output_colors[0]
        if signature in signature_to_output_color and signature_to_output_color[signature] != output_color:
            return None
        signature_to_output_color[signature] = output_color

        if any(output_grid[row_idx][col_idx] != output_color for row_idx, col_idx in output_support):
            return None
        if any(
            output_grid[row_idx][col_idx] != 0
            for row_idx in range(len(input_grid))
            for col_idx in range(len(input_grid[0]))
            if (row_idx, col_idx) not in output_support
        ):
            return None

    if payload_color is None or marker_color is None or not signature_to_output_color:
        return None

    predictions: list[Grid] = []
    for example in task["test"]:
        input_grid = example["input"]
        if set(nonzero_colors(input_grid)) != {payload_color, marker_color}:
            return None
        payload_support = color_cells(input_grid, payload_color)
        marker_support = color_cells(input_grid, marker_color)
        output_color = signature_to_output_color.get(payload_marker_signature(marker_support))
        if output_color is None:
            return None
        output_grid = [[0] * len(input_grid[0]) for _ in range(len(input_grid))]
        for row_idx, col_idx in payload_support:
            output_grid[row_idx][col_idx] = output_color
        predictions.append(output_grid)
    return predictions


def component_render_dsl(task: Task) -> list[Grid] | None:
    """Search a small DSL over connected-component selectors and renders."""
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
        if candidate_rules is None:
            candidate_rules = valid_rules
        else:
            candidate_rules &= valid_rules
        if not candidate_rules:
            return None

    selector_name, render_name = sorted(candidate_rules)[0]
    predictions: list[Grid] = []
    for example in task["test"]:
        component = select_component(extract_components(example["input"]), selector_name)
        if component is None:
            return None
        predictions.append(COMPONENT_RENDERS[render_name](component))
    return predictions


def color_union_dsl(task: Task) -> list[Grid] | None:
    """Search a small DSL over color selectors and union-based renders."""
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
        if candidate_rules is None:
            candidate_rules = valid_rules
        else:
            candidate_rules &= valid_rules
        if not candidate_rules:
            return None

    selector_name, render_name = sorted(candidate_rules)[0]
    predictions: list[Grid] = []
    for example in task["test"]:
        color = select_color(example["input"], selector_name)
        if color is None:
            return None
        prediction = COLOR_RENDERS[render_name](example["input"], color)
        if prediction is None:
            return None
        predictions.append(prediction)
    return predictions


def render_related_component(component, input_grid: Grid, render_name: str) -> Grid:
    if render_name == "crop":
        return crop_component(component)
    if render_name == "fill_bbox":
        return fill_component_bbox(component)
    if render_name == "outline_bbox":
        return outline_component_bbox(component)
    if render_name == "same_shape_keep":
        output = [[0] * len(input_grid[0]) for _ in range(len(input_grid))]
        for row_idx, col_idx in component.cells:
            output[row_idx][col_idx] = component.color
        return output
    if render_name == "color_patch":
        return [[component.color]]
    raise ValueError(f"Unknown related-component render: {render_name}")


def scene_rule_priority(rule: tuple[str, str]) -> tuple[int, int, tuple[str, str]]:
    selector_name, render_name = rule
    return (
        SCENE_SELECTOR_PRIORITY.get(selector_name, len(SCENE_SELECTOR_PRIORITY)),
        SCENE_RENDER_PRIORITY.get(render_name, len(SCENE_RENDER_PRIORITY)),
        rule,
    )


def related_rule_priority(rule: tuple[str, str, str, str]) -> tuple[int, int, int, int, tuple[str, str, str, str]]:
    anchor_selector, candidate_filter, relation_name, render_name = rule
    return (
        RELATED_ANCHOR_PRIORITY.get(anchor_selector, len(RELATED_ANCHOR_PRIORITY)),
        RELATED_FILTER_PRIORITY.get(candidate_filter, len(RELATED_FILTER_PRIORITY)),
        RELATED_RELATION_PRIORITY.get(relation_name, len(RELATED_RELATION_PRIORITY)),
        RELATED_RENDER_PRIORITY.get(render_name, len(RELATED_RENDER_PRIORITY)),
        rule,
    )


def relational_component_dsl(task: Task) -> list[Grid] | None:
    """Search a small DSL over anchor-based relational component selection."""
    candidate_rules: set[tuple[str, str, str, str]] | None = None

    for pair in task["train"]:
        components = extract_components(pair["input"])
        anchors = {
            selector_name: select_component(components, selector_name)
            for selector_name in COMPONENT_SELECTORS
        }
        valid_rules: set[tuple[str, str, str, str]] = set()
        for anchor_selector, anchor in anchors.items():
            if anchor is None:
                continue
            for candidate_filter in RELATED_COMPONENT_FILTERS:
                for relation_name in RELATED_COMPONENT_RELATIONS:
                    target = select_related_component(
                        components,
                        anchor,
                        relation=relation_name,
                        candidate_filter=candidate_filter,
                    )
                    if target is None:
                        continue
                    for render_name in RELATED_COMPONENT_RENDERS:
                        prediction = render_related_component(target, pair["input"], render_name)
                        if prediction == pair["output"]:
                            valid_rules.add(
                                (anchor_selector, candidate_filter, relation_name, render_name)
                            )
        if candidate_rules is None:
            candidate_rules = valid_rules
        else:
            candidate_rules &= valid_rules
        if not candidate_rules:
            return None

    if not candidate_rules:
        return None

    anchor_selector, candidate_filter, relation_name, render_name = sorted(
        candidate_rules,
        key=related_rule_priority,
    )[0]
    predictions: list[Grid] = []
    for example in task["test"]:
        components = extract_components(example["input"])
        anchor = select_component(components, anchor_selector)
        if anchor is None:
            return None
        target = select_related_component(
            components,
            anchor,
            relation=relation_name,
            candidate_filter=candidate_filter,
        )
        if target is None:
            return None
        predictions.append(render_related_component(target, example["input"], render_name))
    return predictions


def scene_component_dsl(task: Task) -> list[Grid] | None:
    """Search a small scene-graph DSL over unique structural component roles."""
    candidate_rules: set[tuple[str, str]] | None = None

    for pair in task["train"]:
        components = extract_components(pair["input"])
        valid_rules: set[tuple[str, str]] = set()
        for selector_name in SCENE_COMPONENT_SELECTORS:
            component = select_scene_component(components, selector_name)
            if component is None:
                continue
            for render_name in SCENE_COMPONENT_RENDERS:
                prediction = render_scene_component(component, pair["input"], render_name)
                if prediction == pair["output"]:
                    valid_rules.add((selector_name, render_name))
        if candidate_rules is None:
            candidate_rules = valid_rules
        else:
            candidate_rules &= valid_rules
        if not candidate_rules:
            return None

    if not candidate_rules:
        return None

    selector_name, render_name = sorted(candidate_rules, key=scene_rule_priority)[0]
    predictions: list[Grid] = []
    for example in task["test"]:
        components = extract_components(example["input"])
        component = select_scene_component(components, selector_name)
        if component is None:
            return None
        predictions.append(render_scene_component(component, example["input"], render_name))
    return predictions


def fill_internal_zero_components(grid: Grid, fill_color: int) -> Grid:
    height = len(grid)
    width = len(grid[0])
    seen: set[tuple[int, int]] = set()
    output = clone_grid(grid)

    for row_idx in range(height):
        for col_idx in range(width):
            if grid[row_idx][col_idx] != 0 or (row_idx, col_idx) in seen:
                continue

            queue = deque([(row_idx, col_idx)])
            seen.add((row_idx, col_idx))
            component: list[tuple[int, int]] = []
            touches_border = False

            while queue:
                current_row, current_col = queue.popleft()
                component.append((current_row, current_col))
                if current_row in (0, height - 1) or current_col in (0, width - 1):
                    touches_border = True
                for delta_row, delta_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    next_row = current_row + delta_row
                    next_col = current_col + delta_col
                    if (
                        0 <= next_row < height
                        and 0 <= next_col < width
                        and grid[next_row][next_col] == 0
                        and (next_row, next_col) not in seen
                    ):
                        seen.add((next_row, next_col))
                        queue.append((next_row, next_col))

            if not touches_border:
                for component_row, component_col in component:
                    output[component_row][component_col] = fill_color

    return output


def monochrome_hole_fill(task: Task) -> list[Grid] | None:
    """Fill interior holes when train examples preserve the original foreground."""
    fill_color: int | None = None

    for pair in task["train"]:
        input_grid = pair["input"]
        output_grid = pair["output"]
        if (len(input_grid), len(input_grid[0])) != (len(output_grid), len(output_grid[0])):
            return None

        input_colors = set(nonzero_colors(input_grid))
        output_colors = set(nonzero_colors(output_grid))
        if len(input_colors) != 1 or len(output_colors) not in (1, 2):
            return None
        if not input_colors.issubset(output_colors):
            return None

        new_colors = output_colors - input_colors
        if len(new_colors) != 1:
            return None
        current_fill_color = next(iter(new_colors))
        if fill_color is None:
            fill_color = current_fill_color
        elif fill_color != current_fill_color:
            return None

        for row_idx in range(len(input_grid)):
            for col_idx in range(len(input_grid[0])):
                input_cell = input_grid[row_idx][col_idx]
                output_cell = output_grid[row_idx][col_idx]
                if input_cell != 0 and output_cell != input_cell:
                    return None
                if input_cell == 0 and output_cell not in (0, fill_color):
                    return None

        if fill_internal_zero_components(input_grid, fill_color) != output_grid:
            return None

    if fill_color is None:
        return None
    return [fill_internal_zero_components(example["input"], fill_color) for example in task["test"]]


def object_attempt(task: Task) -> list[Grid] | None:
    """First object-centric exact-match rule stack for exp_004."""
    for heuristic in (
        payload_marker_recolor,
        component_render_dsl,
        color_union_dsl,
        monochrome_hole_fill,
    ):
        prediction = heuristic(task)
        if prediction is not None:
            return prediction
    return None


def object_attempt_v2(task: Task) -> list[Grid] | None:
    """Second object-centric stack with relational object selection added."""
    for heuristic in (
        payload_marker_recolor,
        relational_component_dsl,
        component_render_dsl,
        color_union_dsl,
        monochrome_hole_fill,
    ):
        prediction = heuristic(task)
        if prediction is not None:
            return prediction
    return None


def object_attempt_v3(task: Task) -> list[Grid] | None:
    """Third object-centric stack extended with scene-graph component roles."""
    prediction = object_attempt_v2(task)
    if prediction is not None:
        return prediction
    return scene_component_dsl(task)


def rigid_v1(task: Task) -> list[AttemptPair]:
    """Reference symbolic baseline used for exp_001-style local comparisons."""
    attempt_1 = rigid_attempt(task)
    return pair_attempts(attempt_1, attempt_1)


def submission_v1(task: Task) -> list[AttemptPair]:
    """Two-attempt Kaggle baseline from exp_002."""
    attempt_1 = rigid_attempt(task)
    attempt_2 = adaptive_fallback(task)
    return pair_attempts(attempt_1, attempt_2)


def object_v1(task: Task) -> list[AttemptPair]:
    """Object-centric candidate layered on top of the existing submission baseline."""
    object_prediction = object_attempt(task)
    baseline_pairs = submission_v1(task)
    baseline_attempt_1 = [pair["attempt_1"] for pair in baseline_pairs]
    baseline_attempt_2 = [pair["attempt_2"] for pair in baseline_pairs]

    if object_prediction is None:
        return baseline_pairs

    second_attempt = baseline_attempt_1
    if second_attempt == object_prediction:
        second_attempt = baseline_attempt_2
    return pair_attempts(object_prediction, second_attempt)


def object_v2(task: Task) -> list[AttemptPair]:
    """Object-centric stack extended with anchor-based relational selection rules."""
    object_prediction = object_attempt_v2(task)
    baseline_pairs = object_v1(task)
    baseline_attempt_1 = [pair["attempt_1"] for pair in baseline_pairs]
    baseline_attempt_2 = [pair["attempt_2"] for pair in baseline_pairs]

    if object_prediction is None:
        return baseline_pairs

    second_attempt = baseline_attempt_1
    if second_attempt == object_prediction:
        second_attempt = baseline_attempt_2
    return pair_attempts(object_prediction, second_attempt)


def object_v3(task: Task) -> list[AttemptPair]:
    """Scene-role selector stack layered on top of object_v2."""
    object_prediction = object_attempt_v3(task)
    baseline_pairs = object_v2(task)
    baseline_attempt_1 = [pair["attempt_1"] for pair in baseline_pairs]
    baseline_attempt_2 = [pair["attempt_2"] for pair in baseline_pairs]

    if object_prediction is None:
        return baseline_pairs

    second_attempt = baseline_attempt_1
    if second_attempt == object_prediction:
        second_attempt = baseline_attempt_2
    return pair_attempts(object_prediction, second_attempt)


SOLVERS: dict[str, TaskSolver] = {
    "rigid_v1": rigid_v1,
    "submission_v1": submission_v1,
    "object_v1": object_v1,
    "object_v2": object_v2,
    "object_v3": object_v3,
}
