from __future__ import annotations

from collections import Counter

from .data import Grid
from .objects import (
    ConnectedComponent,
    binary_crop_component,
    crop_component,
    fill_component_bbox,
    outline_component_bbox,
)

SCENE_COMPONENT_SELECTORS = [
    "unique_area",
    "unique_bbox_area",
    "unique_shape",
    "unique_shape_border",
    "unique_color_count",
    "unique_direction_profile",
    "unique_shape_direction_profile",
]

SCENE_COMPONENT_RENDERS = [
    "crop",
    "fill_bbox",
    "outline_bbox",
    "same_shape_keep",
    "color_patch",
]


def component_shape_signature(component: ConnectedComponent) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(row) for row in binary_crop_component(component))


def component_direction_profile(
    component: ConnectedComponent,
    component_list: list[ConnectedComponent],
) -> tuple[int, int, int, int]:
    above = below = left = right = 0
    for other in component_list:
        if other.cells == component.cells:
            continue
        if other.bbox[2] < component.bbox[0]:
            above += 1
        if other.bbox[0] > component.bbox[2]:
            below += 1
        if other.bbox[3] < component.bbox[1]:
            left += 1
        if other.bbox[1] > component.bbox[3]:
            right += 1
    return (above, below, left, right)


def select_scene_component(
    component_list: list[ConnectedComponent],
    mode: str,
) -> ConnectedComponent | None:
    if not component_list:
        return None

    shape_signatures = {
        component.cells: component_shape_signature(component)
        for component in component_list
    }
    shape_counts = Counter(shape_signatures.values())
    color_component_counts = Counter(component.color for component in component_list)
    direction_profiles = {
        component.cells: component_direction_profile(component, component_list)
        for component in component_list
    }
    direction_profile_counts = Counter(direction_profiles.values())

    if mode == "unique_area":
        area_counts = Counter(component.area for component in component_list)
        candidates = [component for component in component_list if area_counts[component.area] == 1]
        return candidates[0] if len(candidates) == 1 else None
    if mode == "unique_bbox_area":
        bbox_area_counts = Counter(component.bbox_area for component in component_list)
        candidates = [
            component
            for component in component_list
            if bbox_area_counts[component.bbox_area] == 1
        ]
        return candidates[0] if len(candidates) == 1 else None
    if mode == "unique_shape":
        candidates = [
            component
            for component in component_list
            if shape_counts[shape_signatures[component.cells]] == 1
        ]
        return candidates[0] if len(candidates) == 1 else None
    if mode == "unique_shape_border":
        key_counts = Counter(
            (shape_signatures[component.cells], component.touches_border)
            for component in component_list
        )
        candidates = [
            component
            for component in component_list
            if key_counts[(shape_signatures[component.cells], component.touches_border)] == 1
        ]
        return candidates[0] if len(candidates) == 1 else None
    if mode == "unique_color_count":
        color_count_counts = Counter(
            color_component_counts[component.color] for component in component_list
        )
        candidates = [
            component
            for component in component_list
            if color_count_counts[color_component_counts[component.color]] == 1
        ]
        return candidates[0] if len(candidates) == 1 else None
    if mode == "unique_direction_profile":
        candidates = [
            component
            for component in component_list
            if direction_profile_counts[direction_profiles[component.cells]] == 1
        ]
        return candidates[0] if len(candidates) == 1 else None
    if mode == "unique_shape_direction_profile":
        key_counts = Counter(
            (shape_signatures[component.cells], direction_profiles[component.cells])
            for component in component_list
        )
        candidates = [
            component
            for component in component_list
            if key_counts[
                (shape_signatures[component.cells], direction_profiles[component.cells])
            ]
            == 1
        ]
        return candidates[0] if len(candidates) == 1 else None
    raise ValueError(f"Unknown scene-component selection mode: {mode}")


def render_scene_component(
    component: ConnectedComponent,
    input_grid: Grid,
    render_name: str,
) -> Grid:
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
    raise ValueError(f"Unknown scene-component render: {render_name}")
