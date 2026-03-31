from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = (
    REPO_ROOT
    / "references"
    / "privat_notebooks"
    / "9-58-nvarc-arc-2025-winning-solution-for-t4.ipynb"
)
TARGET_DIR = REPO_ROOT / "src" / "arc_qwen_reference"


def clean_writefile_cell(source: str) -> tuple[str, str]:
    lines = source.splitlines()
    magic = lines[0]
    filename = magic.split(maxsplit=1)[1].strip()
    body = "\n".join(lines[1:]).rstrip() + "\n"
    return filename, body


def extract_submission_cell(source: str) -> str:
    body = source.rstrip() + "\n"
    return body


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract raw code cells from the reference Qwen ARC notebook."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting files in src/arc_qwen_reference. By default extraction is non-destructive.",
    )
    return parser.parse_args()


def write_output(path: Path, body: str, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {path}. "
            "Re-run with --force only if you intentionally want to replace the adapted package file."
        )
    path.write_text(body, encoding="utf-8")


def main() -> None:
    args = parse_args()
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    writefile_cells = [2, 3, 4, 5]
    for cell_index in writefile_cells:
        source = "".join(notebook["cells"][cell_index]["source"])
        filename, body = clean_writefile_cell(source)
        output_path = TARGET_DIR / filename
        write_output(
            output_path,
            f"# Extracted from {NOTEBOOK_PATH.name} (cell {cell_index})\n\n{body}",
            force=args.force,
        )

    submission_source = "".join(notebook["cells"][7]["source"])
    submission_path = TARGET_DIR / "submission.py"
    write_output(
        submission_path,
        f"# Extracted from {NOTEBOOK_PATH.name} (cell 7)\n\n{extract_submission_cell(submission_source)}",
        force=args.force,
    )


if __name__ == "__main__":
    main()
