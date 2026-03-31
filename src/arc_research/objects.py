from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from .data import Grid


@dataclass(frozen=True)
class ConnectedComponent:
    color: int
    cells: tuple[tuple[int, int], ...]
    area: int
    bbox: tuple[int, int, int, int]
    bbox_area: int
    touches_border: bool
    color_total: int


def clone_grid(grid: Grid) -> Grid:
    return [row[:] for row in grid]


def nonzero_colors(grid: Grid) -> list[int]:
    return sorted({cell for row in grid for cell in row if cell != 0})


def color_counts(grid: Grid) -> Counter[int]:
    return Counter(cell for row in grid for cell in row if cell != 0)


def color_cells(grid: Grid, color: int) -> set[tuple[int, int]]:
    return {
        (row_idx, col_idx)
        for row_idx, row in enumerate(grid)
        for col_idx, cell in enumerate(row)
        if cell == color
    }


def extract_components(grid: Grid) -> list[ConnectedComponent]:
    height = len(grid)
    width = len(grid[0])
    seen: set[tuple[int, int]] = set()
    components: list[ConnectedComponent] = []
    counts = color_counts(grid)

    for row_idx in range(height):
        for col_idx in range(width):
            color = grid[row_idx][col_idx]
            if color == 0 or (row_idx, col_idx) in seen:
                continue

            queue = deque([(row_idx, col_idx)])
            seen.add((row_idx, col_idx))
            cells: list[tuple[int, int]] = []

            while queue:
                current_row, current_col = queue.popleft()
                cells.append((current_row, current_col))
                for delta_row, delta_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    next_row = current_row + delta_row
                    next_col = current_col + delta_col
                    if (
                        0 <= next_row < height
                        and 0 <= next_col < width
                        and grid[next_row][next_col] == color
                        and (next_row, next_col) not in seen
                    ):
                        seen.add((next_row, next_col))
                        queue.append((next_row, next_col))

            rows = [cell_row for cell_row, _ in cells]
            cols = [cell_col for _, cell_col in cells]
            min_row, max_row = min(rows), max(rows)
            min_col, max_col = min(cols), max(cols)
            components.append(
                ConnectedComponent(
                    color=color,
                    cells=tuple(sorted(cells)),
                    area=len(cells),
                    bbox=(min_row, min_col, max_row, max_col),
                    bbox_area=(max_row - min_row + 1) * (max_col - min_col + 1),
                    touches_border=any(
                        cell_row in (0, height - 1) or cell_col in (0, width - 1)
                        for cell_row, cell_col in cells
                    ),
                    color_total=counts[color],
                )
            )

    return components


def crop_component(component: ConnectedComponent) -> Grid:
    min_row, min_col, max_row, max_col = component.bbox
    height = max_row - min_row + 1
    width = max_col - min_col + 1
    output = [[0] * width for _ in range(height)]
    for row_idx, col_idx in component.cells:
        output[row_idx - min_row][col_idx - min_col] = component.color
    return output


def fill_component_bbox(component: ConnectedComponent) -> Grid:
    min_row, min_col, max_row, max_col = component.bbox
    height = max_row - min_row + 1
    width = max_col - min_col + 1
    return [[component.color] * width for _ in range(height)]


def outline_component_bbox(component: ConnectedComponent) -> Grid:
    min_row, min_col, max_row, max_col = component.bbox
    height = max_row - min_row + 1
    width = max_col - min_col + 1
    output = [[0] * width for _ in range(height)]
    for row_idx in range(height):
        for col_idx in range(width):
            if row_idx in (0, height - 1) or col_idx in (0, width - 1):
                output[row_idx][col_idx] = component.color
    return output


def binary_crop_component(component: ConnectedComponent) -> Grid:
    min_row, min_col, max_row, max_col = component.bbox
    height = max_row - min_row + 1
    width = max_col - min_col + 1
    output = [[0] * width for _ in range(height)]
    for row_idx, col_idx in component.cells:
        output[row_idx - min_row][col_idx - min_col] = 1
    return output


def component_center(component: ConnectedComponent) -> tuple[float, float]:
    min_row, min_col, max_row, max_col = component.bbox
    return ((min_row + max_row) / 2.0, (min_col + max_col) / 2.0)


def select_related_component(
    component_list: list[ConnectedComponent],
    anchor: ConnectedComponent,
    relation: str,
    candidate_filter: str = "any",
) -> ConnectedComponent | None:
    def keep_candidate(component: ConnectedComponent) -> bool:
        if component.cells == anchor.cells:
            return False
        if candidate_filter == "any":
            return True
        if candidate_filter == "different_color":
            return component.color != anchor.color
        if candidate_filter == "same_color":
            return component.color == anchor.color
        if candidate_filter == "singleton":
            return component.area == 1
        if candidate_filter == "non_singleton":
            return component.area > 1
        raise ValueError(f"Unknown related-component filter: {candidate_filter}")

    candidates = [component for component in component_list if keep_candidate(component)]
    if not candidates:
        return None

    anchor_row, anchor_col = component_center(anchor)
    if relation == "nearest":
        return sorted(
            candidates,
            key=lambda component: (
                (component_center(component)[0] - anchor_row) ** 2
                + (component_center(component)[1] - anchor_col) ** 2,
                component.area,
                component.bbox[0],
                component.bbox[1],
                component.color,
            ),
        )[0]
    if relation == "farthest":
        return sorted(
            candidates,
            key=lambda component: (
                -(
                    (component_center(component)[0] - anchor_row) ** 2
                    + (component_center(component)[1] - anchor_col) ** 2
                ),
                component.area,
                component.bbox[0],
                component.bbox[1],
                component.color,
            ),
        )[0]
    if relation == "above":
        above_candidates = [component for component in candidates if component.bbox[2] < anchor.bbox[0]]
        if not above_candidates:
            return None
        return sorted(
            above_candidates,
            key=lambda component: (
                anchor.bbox[0] - component.bbox[2],
                abs(component_center(component)[1] - anchor_col),
                component.area,
                component.bbox[0],
                component.bbox[1],
            ),
        )[0]
    if relation == "below":
        below_candidates = [component for component in candidates if component.bbox[0] > anchor.bbox[2]]
        if not below_candidates:
            return None
        return sorted(
            below_candidates,
            key=lambda component: (
                component.bbox[0] - anchor.bbox[2],
                abs(component_center(component)[1] - anchor_col),
                component.area,
                component.bbox[0],
                component.bbox[1],
            ),
        )[0]
    if relation == "left_of":
        left_candidates = [component for component in candidates if component.bbox[3] < anchor.bbox[1]]
        if not left_candidates:
            return None
        return sorted(
            left_candidates,
            key=lambda component: (
                anchor.bbox[1] - component.bbox[3],
                abs(component_center(component)[0] - anchor_row),
                component.area,
                component.bbox[0],
                component.bbox[1],
            ),
        )[0]
    if relation == "right_of":
        right_candidates = [component for component in candidates if component.bbox[1] > anchor.bbox[3]]
        if not right_candidates:
            return None
        return sorted(
            right_candidates,
            key=lambda component: (
                component.bbox[1] - anchor.bbox[3],
                abs(component_center(component)[0] - anchor_row),
                component.area,
                component.bbox[0],
                component.bbox[1],
            ),
        )[0]
    raise ValueError(f"Unknown related-component relation: {relation}")


def select_component(component_list: list[ConnectedComponent], mode: str) -> ConnectedComponent | None:
    if not component_list:
        return None

    if mode == "largest":
        return sorted(
            component_list,
            key=lambda component: (-component.area, component.bbox[0], component.bbox[1], component.color),
        )[0]
    if mode == "smallest":
        return sorted(
            component_list,
            key=lambda component: (component.area, component.bbox[0], component.bbox[1], component.color),
        )[0]
    if mode == "topmost":
        return sorted(
            component_list,
            key=lambda component: (component.bbox[0], component.bbox[1], -component.area),
        )[0]
    if mode == "bottommost":
        return sorted(
            component_list,
            key=lambda component: (-component.bbox[2], -component.bbox[3], -component.area),
        )[0]
    if mode == "leftmost":
        return sorted(
            component_list,
            key=lambda component: (component.bbox[1], component.bbox[0], -component.area),
        )[0]
    if mode == "rightmost":
        return sorted(
            component_list,
            key=lambda component: (-component.bbox[3], -component.bbox[2], -component.area),
        )[0]
    if mode == "largest_bbox":
        return sorted(
            component_list,
            key=lambda component: (-component.bbox_area, component.bbox[0], component.bbox[1], component.color),
        )[0]
    if mode == "smallest_bbox":
        return sorted(
            component_list,
            key=lambda component: (component.bbox_area, component.bbox[0], component.bbox[1], component.color),
        )[0]
    if mode == "only_border_touching":
        border_components = [component for component in component_list if component.touches_border]
        return border_components[0] if len(border_components) == 1 else None
    if mode == "only_interior":
        interior_components = [component for component in component_list if not component.touches_border]
        return interior_components[0] if len(interior_components) == 1 else None
    if mode == "unique_color_component":
        by_color: dict[int, list[ConnectedComponent]] = {}
        for component in component_list:
            by_color.setdefault(component.color, []).append(component)
        unique_components = [group[0] for group in by_color.values() if len(group) == 1]
        return unique_components[0] if len(unique_components) == 1 else None
    if mode == "max_color_mass_largest":
        max_color_total = max(component.color_total for component in component_list)
        candidates = [component for component in component_list if component.color_total == max_color_total]
        return sorted(candidates, key=lambda component: (-component.area, component.bbox[0], component.bbox[1]))[0]
    if mode == "min_color_mass_largest":
        min_color_total = min(component.color_total for component in component_list)
        candidates = [component for component in component_list if component.color_total == min_color_total]
        return sorted(candidates, key=lambda component: (-component.area, component.bbox[0], component.bbox[1]))[0]
    raise ValueError(f"Unknown component selection mode: {mode}")


def select_color(grid: Grid, mode: str) -> int | None:
    counts = color_counts(grid)
    if not counts:
        return None
    if mode == "max_mass":
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    if mode == "min_mass":
        return sorted(counts.items(), key=lambda item: (item[1], item[0]))[0][0]
    if mode == "max_color":
        return max(counts)
    if mode == "min_color":
        return min(counts)
    if mode == "unique_color":
        return list(counts)[0] if len(counts) == 1 else None
    raise ValueError(f"Unknown color selection mode: {mode}")


def crop_color_union(grid: Grid, color: int) -> Grid | None:
    cells = color_cells(grid, color)
    if not cells:
        return None
    rows = [row_idx for row_idx, _ in cells]
    cols = [col_idx for _, col_idx in cells]
    min_row, max_row = min(rows), max(rows)
    min_col, max_col = min(cols), max(cols)
    output = [[0] * (max_col - min_col + 1) for _ in range(max_row - min_row + 1)]
    for row_idx, col_idx in cells:
        output[row_idx - min_row][col_idx - min_col] = color
    return output


def fill_color_union_bbox(grid: Grid, color: int) -> Grid | None:
    cells = color_cells(grid, color)
    if not cells:
        return None
    rows = [row_idx for row_idx, _ in cells]
    cols = [col_idx for _, col_idx in cells]
    height = max(rows) - min(rows) + 1
    width = max(cols) - min(cols) + 1
    return [[color] * width for _ in range(height)]


def keep_color_same_shape(grid: Grid, color: int) -> Grid:
    return [[cell if cell == color else 0 for cell in row] for row in grid]


def remove_color_same_shape(grid: Grid, color: int) -> Grid:
    return [[0 if cell == color else cell for cell in row] for row in grid]
