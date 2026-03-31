from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from src.arc_qwen_reference.paths import (
    REPO_ROOT,
    competition_rerun_enabled,
    resolve_inference_output_dir,
)
from src.arc_qwen_reference.smoke_test import build_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kaggle-oriented launcher for the extracted Qwen ARC reference solver."
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "preview", "full", "submission"],
        default="preview",
        help="Workflow mode: smoke only, preview decode, full decode, or submission build.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Optional explicit task id to run. Can be passed multiple times.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker count forwarded to starter.py for decode modes.",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Force the notebook preview task set for decode modes.",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=0.0,
        help="Optional Unix timestamp deadline forwarded to starter.py.",
    )
    parser.add_argument(
        "--decoded-dir",
        default=None,
        help="Optional decoded output directory forwarded to submission.py.",
    )
    parser.add_argument(
        "--submission-output",
        default="submission.json",
        help="Output file for submission.py in full or submission modes.",
    )
    parser.add_argument(
        "--smoke-output",
        default=None,
        help="Optional JSON file for the smoke-test report.",
    )
    parser.add_argument(
        "--preview-limit",
        type=int,
        default=3,
        help="How many preview tasks smoke_test should summarize when task ids are not given.",
    )
    return parser.parse_args()


def module_command(module_name: str, *extra_args: str) -> list[str]:
    return [sys.executable, "-m", module_name, *extra_args]


def run_command(command: list[str]) -> None:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) if not existing_pythonpath else f"{REPO_ROOT}:{existing_pythonpath}"
    print(f"$ {' '.join(command)}")
    subprocess.run(command, check=True, env=env)


def smoke_args(args: argparse.Namespace) -> argparse.Namespace:
    split = "test" if competition_rerun_enabled() else "evaluation"
    return argparse.Namespace(
        split=split,
        task_id=args.task_id,
        preview_limit=args.preview_limit,
        output=args.smoke_output,
        strict=False,
    )


def run_smoke(args: argparse.Namespace) -> dict:
    report = build_report(smoke_args(args))
    output = json.dumps(report, indent=2, sort_keys=True)
    print(output)
    if args.smoke_output is not None:
        output_path = Path(args.smoke_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output, encoding="utf-8")
        print(f"Wrote smoke report to {output_path}")
    return report


def ensure_decode_ready(report: dict) -> None:
    readiness = report["readiness"]
    if readiness["can_attempt_decode"]:
        return
    raise SystemExit(
        "Smoke test says this environment is not ready for decode: "
        f"{readiness['recommended_next_step']}"
    )


def starter_command(args: argparse.Namespace) -> list[str]:
    command = module_command("src.arc_qwen_reference.starter")
    if args.end_time:
        command.extend(["--end-time", str(args.end_time)])
    command.extend(["--workers", str(args.workers)])
    if args.task_id:
        for task_id in args.task_id:
            command.extend(["--task-id", task_id])
    elif args.preview_only:
        command.append("--preview-only")
    return command


def submission_command(args: argparse.Namespace) -> list[str]:
    command = module_command("src.arc_qwen_reference.submission", "--output", args.submission_output)
    decoded_dir = args.decoded_dir or str(resolve_inference_output_dir())
    command.extend(["--decoded-dir", decoded_dir])
    return command


def main() -> None:
    args = parse_args()
    report = run_smoke(args)

    if args.mode == "smoke":
        return

    if args.mode in {"preview", "full"}:
        ensure_decode_ready(report)
        run_command(starter_command(args))

    if args.mode in {"full", "submission"}:
        run_command(submission_command(args))


if __name__ == "__main__":
    main()
