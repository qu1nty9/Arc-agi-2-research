from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from .data import Grid, Task

ColorMap = dict[int, int]


def identity(grid: Grid) -> Grid:
    return [row[:] for row in grid]


def rot90(grid: Grid) -> Grid:
    height = len(grid)
    width = len(grid[0])
    return [[grid[height - 1 - row][col] for row in range(height)] for col in range(width)]


def rot180(grid: Grid) -> Grid:
    return [row[::-1] for row in grid[::-1]]


def rot270(grid: Grid) -> Grid:
    height = len(grid)
    width = len(grid[0])
    return [[grid[row][width - 1 - col] for row in range(height)] for col in range(width - 1, -1, -1)]


def flip_h(grid: Grid) -> Grid:
    return [row[::-1] for row in grid]


def flip_v(grid: Grid) -> Grid:
    return grid[::-1]


def transpose(grid: Grid) -> Grid:
    height = len(grid)
    width = len(grid[0])
    return [[grid[row][col] for row in range(height)] for col in range(width)]


def anti_transpose(grid: Grid) -> Grid:
    return rot180(transpose(grid))


TRANSFORMS = OrderedDict(
    [
        ("identity", identity),
        ("rot90", rot90),
        ("rot180", rot180),
        ("rot270", rot270),
        ("flip_h", flip_h),
        ("flip_v", flip_v),
        ("transpose", transpose),
        ("anti_transpose", anti_transpose),
    ]
)


@dataclass(frozen=True)
class FittedHypothesis:
    transform_name: str
    color_map: ColorMap


def infer_color_map(source: Grid, target: Grid) -> ColorMap | None:
    """Infer a bijective color map from a transformed input grid to an output grid."""
    if len(source) != len(target) or len(source[0]) != len(target[0]):
        return None

    color_map: ColorMap = {}
    reverse_map: ColorMap = {}
    for row_idx in range(len(source)):
        for col_idx in range(len(source[0])):
            source_color = source[row_idx][col_idx]
            target_color = target[row_idx][col_idx]
            if source_color in color_map and color_map[source_color] != target_color:
                return None
            if target_color in reverse_map and reverse_map[target_color] != source_color:
                return None
            color_map[source_color] = target_color
            reverse_map[target_color] = source_color
    return color_map


def merge_color_maps(left: ColorMap, right: ColorMap) -> ColorMap | None:
    """Merge two partial bijective color maps if they are compatible."""
    merged = dict(left)
    reverse_map = {target: source for source, target in merged.items()}
    for source_color, target_color in right.items():
        if source_color in merged and merged[source_color] != target_color:
            return None
        if target_color in reverse_map and reverse_map[target_color] != source_color:
            return None
        merged[source_color] = target_color
        reverse_map[target_color] = source_color
    return merged


def apply_color_map(grid: Grid, color_map: ColorMap) -> Grid:
    return [[color_map.get(cell, cell) for cell in row] for row in grid]


def fit_rigid_hypothesis(task: Task, transform_names: list[str]) -> FittedHypothesis | None:
    """Fit a single rigid transform plus a bijective color remap across all train pairs."""
    for transform_name in transform_names:
        transform = TRANSFORMS[transform_name]
        merged_color_map: ColorMap = {}
        valid = True
        for pair in task["train"]:
            transformed_input = transform(pair["input"])
            inferred_color_map = infer_color_map(transformed_input, pair["output"])
            if inferred_color_map is None:
                valid = False
                break
            merged_color_map = merge_color_maps(merged_color_map, inferred_color_map)
            if merged_color_map is None:
                valid = False
                break
        if valid and merged_color_map is not None:
            return FittedHypothesis(transform_name=transform_name, color_map=merged_color_map)
    return None


def predict_task(task: Task, hypothesis: FittedHypothesis) -> list[Grid]:
    """Predict outputs for every test example in a task."""
    transform = TRANSFORMS[hypothesis.transform_name]
    return [
        apply_color_map(transform(example["input"]), hypothesis.color_map)
        for example in task["test"]
    ]

