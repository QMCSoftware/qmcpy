#!/usr/bin/env python3
"""Suggest adding references to changed demos without a bibliography heading.

The reminder is advisory. The citation style checks live in check_ref_style.py.

Usage:
    python scripts/check_demo_references.py [--diff REF]

REF defaults to develop.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_ref_style import (
    _changed_files, _display_path, _find_sections_in_lines, _mask_fences,
    _notebook_markdown_cells, _notebook_source_lines,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMOS_DIR = REPO_ROOT / "demos"
PROMPT = "Any references worth citing? Consider adding them at the end of the notebook."


def _has_references(path):
    """Look for a References or Bibliography heading in any Markdown cell."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return any(
        _find_sections_in_lines(_mask_fences(_notebook_source_lines(cell)), is_docstring=False)
        for _, cell in _notebook_markdown_cells(notebook)
    )


def _parse_diff_flag(argv):
    ref = "develop"
    if "--diff" in argv:
        i = argv.index("--diff")
        if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            ref = argv[i + 1]
    return ref


def main(argv):
    ref = _parse_diff_flag(argv)
    try:
        changed = _changed_files(ref)
    except RuntimeError as exc:
        print(f"--diff {ref}: skipped ({exc})", file=sys.stderr)
        return 0

    demo_notebooks = sorted(p for p in changed if p.suffix == ".ipynb" and DEMOS_DIR in p.parents)
    missing = [p for p in demo_notebooks if not _has_references(p)]

    if missing:
        print(f"  - {PROMPT}")
        for p in missing:
            print(f"      - {_display_path(p, REPO_ROOT)}")
    elif demo_notebooks:
        print(f"  - clean: all {len(demo_notebooks)} changed demo(s) (vs {ref}) already have a References section")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
