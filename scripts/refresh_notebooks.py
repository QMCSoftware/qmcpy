"""Preview, refresh, or compare saved outputs of QMCPy demos."""
from __future__ import annotations

import argparse
from base64 import b64decode
from difflib import unified_diff
from io import BytesIO
from itertools import islice, zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from scripts.check_colab_notebooks import REPO_ROOT, is_bootstrap_cell, is_discoverable_notebook


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT)


def _select(notebook, base):
    """Select existing demos, including untracked files but excluding ignored files."""
    def paths(*args):
        names = _git(*args, "-z", "--", "demos").split(b"\0")
        return {REPO_ROOT / os.fsdecode(name) for name in names if name.endswith(b".ipynb")}

    untracked = paths("ls-files", "--others", "--exclude-standard")
    selected = {
        p for p in paths("ls-files") | untracked
        if is_discoverable_notebook(p) and p.is_file() and p.resolve() == p
    }
    if notebook:
        target = REPO_ROOT / notebook
        if target not in selected:
            raise ValueError(f"{notebook} is not a selected demo notebook")
        selected = {target}
    if base:
        selected &= paths("diff", "--name-only", base) | untracked
    return sorted(selected)


def _images(outputs, mime):
    return [o["data"] for o in outputs if mime in o.get("data", {})]


def _reuse_plots(old, new):
    """Avoid PNG churn when only compression or embedded metadata changed."""
    def pixels(value):
        from PIL import Image

        with Image.open(BytesIO(b64decode(value))) as image:
            return image.size, image.convert("RGBA").tobytes()

    mime = "image/png"
    for previous, current in zip(_images(old, mime), _images(new, mime)):
        try:
            if previous[mime] != current[mime] and pixels(previous[mime]) == pixels(current[mime]):
                current[mime] = previous[mime]
        except (ImportError, OSError, ValueError):
            continue  # Keep the new plot if comparison is unavailable.


def _execute(path, raw, timeout):
    """Run all cells in a fresh local kernel, keeping the original source and metadata."""
    import nbformat
    from nbclient import NotebookClient

    original = json.loads(raw)
    if original.get("nbformat") != 4:
        raise ValueError("expected a version 4 notebook")
    nb = nbformat.reads(raw.decode("utf-8"), as_version=4)
    nbformat.validate(nb)
    nb.metadata.pop("widgets", None)
    client = NotebookClient(
        nb, kernel_name="python3", timeout=timeout, record_timing=False, force_raise_errors=True,
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO_ROOT), env.get("PYTHONPATH"))))
    expected = 0
    with client.setup_kernel(cwd=str(path.parent), env=env):
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            # An unnumbered Colab bootstrap may define variables used in later cells.
            setup = cell.execution_count is None and is_bootstrap_cell(cell)
            cell.execution_count, cell.outputs = None, []
            if not cell.source.strip():
                continue
            client.execute_cell(cell, i, store_history=not setup)
            if setup:
                cell.execution_count = None
            else:
                expected += 1
                if cell.execution_count != expected:
                    raise ValueError(f"cell {i} did not execute in sequence")
    client.set_widgets_metadata()
    nbformat.validate(nb)
    executed = json.loads(nbformat.writes(nb))
    for old, new in zip(original["cells"], executed["cells"]):
        if old["cell_type"] == "code":
            _reuse_plots(old["outputs"], new["outputs"])
            old["execution_count"] = new["execution_count"]
            old["outputs"] = new["outputs"]
        old["metadata"].pop("execution", None)
    if "widgets" in executed["metadata"]:
        original["metadata"]["widgets"] = executed["metadata"]["widgets"]
    else:
        original["metadata"].pop("widgets", None)
    return original


def _refresh(path, timeout):
    """Replace one notebook atomically only if it was unchanged during execution."""
    raw = path.read_bytes()
    result = _execute(path, raw, timeout)
    if result == json.loads(raw):
        return False
    indent = 2 if raw.startswith(b'{\n  "') else 1
    data = json.dumps(result, indent=indent, ensure_ascii=False).encode() + b"\n"
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        temp.chmod(path.stat().st_mode)
        if path.read_bytes() != raw:
            raise RuntimeError("notebook changed during execution, refusing to overwrite it")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return True


def _text(cell):
    for output in cell.get("outputs", []):
        value = output.get("text", output.get("data", {}).get("text/plain", ""))
        yield from "".join(value).splitlines()


def _compare(path, base):
    """Report changed output cells without dumping binary images or HTML."""
    name = path.relative_to(REPO_ROOT).as_posix()
    if not _git("ls-tree", "--name-only", base, "--", name):
        print(f"{name} (new notebook)")
        return True
    old = json.loads(_git("show", f"{base}:{name}"))
    new = json.loads(path.read_bytes())
    changed = old["metadata"].get("widgets") != new["metadata"].get("widgets")
    if changed:
        print(f"{name}: widget state changed")
    for i, (a, b) in enumerate(zip_longest(old["cells"], new["cells"], fillvalue={})):
        changes = []
        if a.get("execution_count") != b.get("execution_count"):
            changes.append(f"count {a.get('execution_count')} -> {b.get('execution_count')}")
        if a.get("outputs", []) != b.get("outputs", []):
            changes.append("outputs")
            for mime in ("image/png", "image/svg+xml"):
                before, after = ([data[mime] for data in _images(c.get("outputs", []), mime)] for c in (a, b))
                if before != after:
                    changes.append(f"{mime} changed")
        if changes:
            changed = True
            print(f"{name} cell {i}: {', '.join(changes)}")
            lines = unified_diff(list(_text(a)), list(_text(b)), n=0)
            edits = (s for s in islice(lines, 2, None) if s.startswith(("-", "+")))
            for line in islice(edits, 6):
                print(f"  {line[:160]}")
    return changed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="execute trusted notebooks and update in place")
    mode.add_argument("--compare", action="store_true", help="compare saved outputs with Git without executing")
    parser.add_argument("--changed", action="store_true", help="select changes since the branch point")
    parser.add_argument("--base", help="comparison ref (default HEAD, or origin/develop for --changed)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per cell (default 1800)")
    parser.add_argument("--notebook", help="restrict to one path under demos/")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.base and not (args.changed or args.compare):
        parser.error("--base requires --changed or --compare")
    try:
        base = None
        if args.changed:
            remote = _git("branch", "-r", "--list", "origin/develop")
            ref = args.base or ("origin/develop" if remote else "develop")
            base = _git("merge-base", "HEAD", ref).decode().strip()
        elif args.compare:
            base = _git("rev-parse", "--verify", args.base or "HEAD").decode().strip()
        paths = _select(args.notebook, base)
    except (subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    changed = failed = 0
    for path in paths:
        name = path.relative_to(REPO_ROOT)
        try:
            if args.compare:
                changed += _compare(path, base)
            elif args.run:
                print(f"Running {name}", flush=True)
                changed += _refresh(path, args.timeout)
            else:
                print(name)
        except Exception as exc:
            failed += 1
            print(f"{name}: {exc}", file=sys.stderr)
    if args.run or args.compare:
        print(f"{len(paths)} notebook(s), {changed} changed, {failed} failed")
    else:
        print(f"{len(paths)} notebook(s) selected. Preview only. Add RUN=1 to make or --run to Python to execute.")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
