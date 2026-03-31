from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import Any

from src.arc_qwen_reference.paths import resolve_data_file, resolve_model_dir


REQUIRED_MODULES = ["torch", "transformers", "datasets", "peft", "unsloth"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a lightweight readiness check for the extracted Qwen ARC branch."
    )
    parser.add_argument(
        "--split",
        default="evaluation",
        choices=["training", "evaluation", "test"],
        help="Dataset split to inspect.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Optional task id to inspect. Can be passed multiple times.",
    )
    parser.add_argument(
        "--preview-limit",
        type=int,
        default=3,
        help="How many sample tasks to include when task ids are not explicitly provided.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the readiness report as JSON.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with a non-zero code when required dependencies or assets are missing.",
    )
    return parser.parse_args()


def module_status(module_name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(module_name)
    status: dict[str, Any] = {"name": module_name, "available": spec is not None}
    if spec is None:
        return status

    try:
        module = __import__(module_name)
    except Exception as exc:  # pragma: no cover - runtime specific
        status["import_error"] = f"{type(exc).__name__}: {exc}"
        return status

    version = getattr(module, "__version__", None)
    if version is not None:
        status["version"] = str(version)

    if module_name == "torch":
        try:
            status["cuda_available"] = bool(module.cuda.is_available())
            status["cuda_device_count"] = int(module.cuda.device_count())
        except Exception as exc:  # pragma: no cover - runtime specific
            status["cuda_probe_error"] = f"{type(exc).__name__}: {exc}"
    return status


def safe_resolve_path(label: str, resolver) -> dict[str, Any]:
    try:
        path = resolver()
    except Exception as exc:
        return {
            "label": label,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "label": label,
        "ok": True,
        "path": str(path),
        "exists": path.exists(),
    }


def summarize_model_dir(model_dir: Path) -> dict[str, Any]:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    shard_paths = sorted(model_dir.glob("model-*.safetensors"))
    shard_sizes = {path.name: path.stat().st_size for path in shard_paths}
    total_size = sum(shard_sizes.values())
    return {
        "path": str(model_dir),
        "architectures": config.get("architectures"),
        "torch_dtype": config.get("torch_dtype"),
        "vocab_size": config.get("vocab_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "num_attention_heads": config.get("num_attention_heads"),
        "num_key_value_heads": config.get("num_key_value_heads"),
        "shard_count": len(shard_paths),
        "total_safetensors_bytes": total_size,
        "total_safetensors_gb": round(total_size / (1024 ** 3), 3),
    }


def summarize_dataset(split: str, task_ids: list[str], preview_limit: int) -> dict[str, Any]:
    challenges_path = resolve_data_file(split, "challenges")
    with challenges_path.open("r", encoding="utf-8") as handle:
        challenges = json.load(handle)

    selected_ids = [task_id for task_id in task_ids if task_id in challenges]
    if not selected_ids:
        selected_ids = sorted(challenges.keys())[: max(0, preview_limit)]

    preview = []
    for task_id in selected_ids:
        task = challenges[task_id]
        preview.append(
            {
                "task_id": task_id,
                "train_examples": len(task.get("train", [])),
                "test_examples": len(task.get("test", [])),
                "train_input_shapes": [shape_of(example.get("input")) for example in task.get("train", [])],
                "train_output_shapes": [shape_of(example.get("output")) for example in task.get("train", [])],
                "test_input_shapes": [shape_of(example.get("input")) for example in task.get("test", [])],
            }
        )

    return {
        "split": split,
        "challenges_path": str(challenges_path),
        "task_count": len(challenges),
        "preview_task_ids": selected_ids,
        "preview": preview,
    }


def shape_of(grid: Any) -> list[int] | None:
    if not isinstance(grid, list) or not grid:
        return None
    if not isinstance(grid[0], list):
        return [len(grid)]
    return [len(grid), len(grid[0])]


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    module_reports = [module_status(name) for name in REQUIRED_MODULES]
    host = summarize_host()

    data_status = safe_resolve_path("data_dir", lambda: resolve_data_file(args.split, "challenges").parent)
    model_status = safe_resolve_path("model_dir", resolve_model_dir)

    report: dict[str, Any] = {
        "branch": "arc_qwen_reference",
        "split": args.split,
        "host": host,
        "dependencies": module_reports,
        "paths": {
            "data_dir": data_status,
            "model_dir": model_status,
        },
    }

    if data_status["ok"]:
        report["dataset"] = summarize_dataset(args.split, args.task_id, args.preview_limit)

    if model_status["ok"]:
        report["model"] = summarize_model_dir(Path(model_status["path"]))

    deps_ok = all(module["available"] and "import_error" not in module for module in module_reports)
    assets_ok = bool(data_status["ok"] and model_status["ok"])
    torch_status = next((item for item in module_reports if item["name"] == "torch"), None)
    gpu_ready = bool(torch_status and torch_status.get("cuda_available"))
    host_ok = bool(host["supported_for_reference_solver"])

    report["readiness"] = {
        "host_ok": host_ok,
        "assets_ok": assets_ok,
        "dependencies_ok": deps_ok,
        "gpu_ready": gpu_ready,
        "can_attempt_decode": bool(host_ok and assets_ok and deps_ok and gpu_ready),
        "recommended_next_step": recommend_next_step(
            host_ok=host_ok,
            assets_ok=assets_ok,
            deps_ok=deps_ok,
            gpu_ready=gpu_ready,
        ),
    }
    return report


def summarize_host() -> dict[str, Any]:
    system = platform.system()
    machine = platform.machine()
    python_version = platform.python_version()
    supported_host = system == "Linux" and machine.lower() in {"x86_64", "amd64"}
    preferred_python = sys.version_info[:2] in {(3, 10), (3, 11), (3, 12)}
    return {
        "system": system,
        "machine": machine,
        "python_version": python_version,
        "python_executable": sys.executable,
        "supported_for_reference_solver": supported_host,
        "preferred_python_range_ok": preferred_python,
    }


def recommend_next_step(*, host_ok: bool, assets_ok: bool, deps_ok: bool, gpu_ready: bool) -> str:
    if not host_ok:
        return "Use a Linux x86_64 environment with NVIDIA CUDA, such as Kaggle or a CUDA workstation."
    if not assets_ok:
        return "Fix path resolution for ARC data or model checkpoint first."
    if not deps_ok:
        return "Install the missing ML dependencies before attempting a learned-solver run."
    if not gpu_ready:
        return "Dependencies are present, but CUDA is not ready; prefer a GPU environment for this branch."
    return "Run a preview decode on 1 task or the notebook preview set."


def main() -> None:
    args = parse_args()
    report = build_report(args)

    output = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output, encoding="utf-8")

    print(output)

    if args.strict:
        readiness = report["readiness"]
        if not readiness["assets_ok"] or not readiness["dependencies_ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
