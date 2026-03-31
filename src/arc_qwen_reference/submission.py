# Adapted from 9-58-nvarc-arc-2025-winning-solution-for-t4.ipynb (cell 7)

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.arc_qwen_reference.paths import (
    competition_rerun_enabled,
    resolve_data_file,
    resolve_inference_output_dir,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build submission.json from decoded Qwen ARC outputs.")
    parser.add_argument(
        "--decoded-dir",
        default=None,
        help="Optional directory with decoded inference outputs. Defaults to the resolved output directory.",
    )
    parser.add_argument(
        "--output",
        default="submission.json",
        help="Path to the generated submission JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from src.arc_qwen_reference.arc_decoder import ArcDecoder
    from src.arc_qwen_reference.arc_loader import ArcDataset

    rerun_mode = competition_rerun_enabled()
    split = "test" if rerun_mode else "evaluation"

    data = ArcDataset.from_file(str(resolve_data_file(split, "challenges")))
    if not rerun_mode:
        data = data.load_replies(str(resolve_data_file("evaluation", "solutions")))

    decoder = ArcDecoder(data.split_multi_replies(), n_guesses=2)
    decoded_dir = Path(args.decoded_dir) if args.decoded_dir is not None else resolve_inference_output_dir()
    decoder.load_decoded_results(str(decoded_dir))

    submission = data.get_submission(decoder.run_selection_algo())
    output_path = Path(args.output)
    output_path.write_text(json.dumps(submission), encoding="utf-8")

    if not rerun_mode:
        decoder.benchmark_selection_algos()
        reload_submission = json.loads(output_path.read_text(encoding="utf-8"))
        print("*** Reload score:", data.validate_submission(reload_submission))


if __name__ == "__main__":
    main()
