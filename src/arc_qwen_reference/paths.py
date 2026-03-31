from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DATA_DIR = REPO_ROOT / "data" / "competition_data" / "arc-prize-2026-arc-agi-2"
LOCAL_MODEL_DIR = REPO_ROOT / "data" / "models" / "qwen3_4b_grids15_sft139-transformers-bfloat16-v1"
LOCAL_OUTPUT_DIR = REPO_ROOT / "output" / "arc_qwen_reference"
DATA_DIR_ENV = "ARC_QWEN_DATA_DIR"
MODEL_DIR_ENV = "ARC_QWEN_MODEL_DIR"


def competition_rerun_enabled() -> bool:
    return bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))


def _iter_candidate_roots(*candidates: Path) -> list[Path]:
    ordered: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        candidate_str = str(candidate)
        if candidate_str in seen:
            continue
        ordered.append(candidate)
        seen.add(candidate_str)
    return ordered


def _resolve_named_file(filename: str, candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        direct_path = candidate / filename
        if direct_path.exists():
            return direct_path
        if candidate.exists():
            matches = sorted(candidate.rglob(filename))
            if matches:
                return matches[0]
    return None


def resolve_data_dir() -> Path:
    env_dir = os.getenv(DATA_DIR_ENV)
    candidates = _iter_candidate_roots(
        Path(env_dir) if env_dir else LOCAL_DATA_DIR,
        LOCAL_DATA_DIR,
        Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"),
        Path("/kaggle/input/arc-prize-2026-arc-agi-2"),
        Path("/kaggle/input/arc-prize-2026"),
    )
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        candidates.extend(child for child in kaggle_root.iterdir() if child.is_dir())

    challenge_file = _resolve_named_file("arc-agi_test_challenges.json", candidates)
    if challenge_file is not None:
        return challenge_file.parent
    raise FileNotFoundError("Could not resolve ARC-AGI-2 data directory.")


def resolve_data_file(split: str, kind: str) -> Path:
    if split not in {"training", "evaluation", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    if kind not in {"challenges", "solutions"}:
        raise ValueError(f"Unsupported file kind: {kind}")
    if split == "test" and kind == "solutions":
        raise ValueError("Test split does not have solutions.")
    return resolve_data_dir() / f"arc-agi_{split}_{kind}.json"


def resolve_model_dir() -> Path:
    env_dir = os.getenv(MODEL_DIR_ENV)
    candidates = _iter_candidate_roots(
        Path(env_dir) if env_dir else LOCAL_MODEL_DIR,
        LOCAL_MODEL_DIR,
        Path("/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1"),
        Path("/kaggle/input/qwen3-4b-grids15-sft139/transformers/bfloat16/1"),
    )
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        candidates.extend(child for child in kaggle_root.iterdir() if child.is_dir())

    config_path = _resolve_named_file("config.json", candidates)
    if config_path is not None:
        model_dir = config_path.parent
        if (model_dir / "tokenizer.json").exists():
            return model_dir
    raise FileNotFoundError("Could not resolve the extracted Qwen ARC model directory.")


def default_end_time(buffer_seconds: int = 600) -> float:
    import time

    return time.time() + 12 * 3600 - buffer_seconds


def default_worker_count(max_workers: int = 2) -> int:
    try:
        import torch

        gpu_count = torch.cuda.device_count()
    except Exception:
        gpu_count = 0
    return max(1, min(max_workers, gpu_count or 1))


def resolve_inference_output_dir() -> Path:
    if Path("/kaggle").exists():
        return Path("/kaggle/inference_outputs")
    return LOCAL_OUTPUT_DIR / "inference_outputs"


def resolve_worker_sync_dir() -> Path:
    if Path("/kaggle").exists():
        return Path("/kaggle/arc_qwen_reference_sync")
    return LOCAL_OUTPUT_DIR / "sync"
