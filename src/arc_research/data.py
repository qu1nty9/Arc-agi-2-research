from __future__ import annotations

import json
from pathlib import Path
from typing import Any

Grid = list[list[int]]
Example = dict[str, Grid]
Task = dict[str, list[Example]]
Solutions = dict[str, list[Grid]]

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "competition_data"
    / "arc-prize-2026-arc-agi-2"
)


def resolve_data_dir(explicit: str | Path | None = None) -> Path:
    """Resolve a local or Kaggle ARC data directory."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    else:
        candidates.extend(
            [
                DATA_DIR,
                Path("/kaggle/input/arc-prize-2026-arc-agi-2"),
                Path("/kaggle/input/arc-prize-2026"),
            ]
        )
        kaggle_root = Path("/kaggle/input")
        if kaggle_root.exists():
            for child in kaggle_root.iterdir():
                if child.is_dir():
                    candidates.append(child)

    for candidate in candidates:
        if (candidate / "arc-agi_test_challenges.json").exists():
            return candidate
    raise FileNotFoundError("Could not resolve ARC Prize 2026 data directory.")


def load_challenges(split: str, data_dir: str | Path | None = None) -> dict[str, Task]:
    """Load ARC challenge tasks for a split."""
    if split not in {"training", "evaluation", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    challenges_path = resolve_data_dir(data_dir) / f"arc-agi_{split}_challenges.json"
    with challenges_path.open() as challenges_file:
        return json.load(challenges_file)


def load_solutions(split: str, data_dir: str | Path | None = None) -> Solutions:
    """Load ARC solutions for a split that has ground truth."""
    if split not in {"training", "evaluation"}:
        raise ValueError(f"Unsupported solution split: {split}")
    solutions_path = resolve_data_dir(data_dir) / f"arc-agi_{split}_solutions.json"
    with solutions_path.open() as solutions_file:
        return json.load(solutions_file)


def load_split(split: str, data_dir: str | Path | None = None) -> tuple[dict[str, Task], Solutions]:
    """Load ARC challenges and solutions for a split."""
    return load_challenges(split, data_dir), load_solutions(split, data_dir)


def load_test_split(data_dir: str | Path | None = None) -> dict[str, Task]:
    """Load ARC test challenges without solutions."""
    return load_challenges("test", data_dir)


def count_same_shape_tasks(challenges: dict[str, Task]) -> int:
    """Count tasks whose train pairs preserve grid shape."""
    return sum(
        all(
            (len(pair["input"]), len(pair["input"][0]))
            == (len(pair["output"]), len(pair["output"][0]))
            for pair in task["train"]
        )
        for task in challenges.values()
    )
