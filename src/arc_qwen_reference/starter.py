# Adapted from 9-58-nvarc-arc-2025-winning-solution-for-t4.ipynb (cell 5)

from __future__ import annotations

import argparse
import json
import os
import time

from src.arc_qwen_reference.paths import (
    competition_rerun_enabled,
    default_end_time,
    default_worker_count,
    resolve_data_file,
    resolve_worker_sync_dir,
)


PREVIEW_EVAL_TASK_IDS = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the extracted Qwen ARC reference solver.")
    parser.add_argument(
        "--end-time",
        type=float,
        default=0.0,
        help="Unix timestamp deadline. Defaults to a 12h Kaggle-style budget minus 10 minutes.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_worker_count(),
        help="Number of worker processes to spawn.",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="For local evaluation, only run the small preview task set used in the notebook.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Optional explicit task id to run. Can be passed multiple times.",
    )
    return parser.parse_args()


def local_worker(rank: int, queue, end_time: float) -> None:
    import torch

    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    torch.set_default_device("cpu")

    sync_dir = resolve_worker_sync_dir()
    sync_dir.mkdir(parents=True, exist_ok=True)
    previous_worker_file = sync_dir / f"worker{rank - 1}"
    current_worker_file = sync_dir / f"worker{rank}"

    # Keep the original notebook's sequential import guard for Unsloth patching.
    if rank > 0:
        while not previous_worker_file.exists():
            time.sleep(5)

    from src.arc_qwen_reference.arc_solver import worker

    current_worker_file.write_text("Ok", encoding="utf-8")

    print(f"[Rank {rank}] start!")
    worker(rank, queue, end_time)
    print(f"[Rank {rank}] done!")


def main() -> None:
    args = parse_args()
    import torch.multiprocessing as mp

    end_time = args.end_time or default_end_time()
    rerun_mode = competition_rerun_enabled()
    split = "test" if rerun_mode else "evaluation"

    with resolve_data_file(split, "challenges").open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if args.task_id:
        task_ids = [task_id for task_id in args.task_id if task_id in data]
    elif args.preview_only and not rerun_mode:
        task_ids = [task_id for task_id in PREVIEW_EVAL_TASK_IDS if task_id in data]
    else:
        task_ids = sorted(data.keys())

    queue = mp.Manager().Queue()
    for task_id in task_ids:
        queue.put(task_id)

    worker_count = max(1, args.workers)
    for _ in range(worker_count):
        queue.put(None)

    mp.spawn(local_worker, args=(queue, end_time), nprocs=worker_count)


if __name__ == "__main__":
    main()
