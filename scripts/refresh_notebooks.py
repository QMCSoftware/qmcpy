"""Preview, refresh, or compare saved outputs of QMCPy demos."""
from __future__ import annotations

import argparse
from base64 import b64decode
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import unified_diff
from io import BytesIO
from itertools import groupby, islice, zip_longest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter

from scripts.check_colab_notebooks import (
    BOOTSTRAP_CELL_MARKER, DEFAULT_MANIFEST, REPO_ROOT, cell_source_text, is_discoverable_notebook, load_json,
)

PARSLFEST = Path("demos/talk_paper_demos/Parslfest_2025")
_KERNEL_WARNING = re.compile(
    r"(?m)^(?:[A-Za-z]:)?[\\/][^:\r\n]*[\\/]ipykernel_\d+[\\/](\d+\.py):(\d+)(?=: [\w.]*Warning:)"
)


def _cpu_budget():
    """Leave one logical CPU free where possible."""
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return max(1, count - 1)


def _git(*args, stderr=None):
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, stderr=stderr)


def _select(notebook, base, *, skipped=None, deleted_from=None):
    """Include missing demos from the Git diff only when comparing notebooks."""
    def paths(*args):
        names = _git(*args, "-z", "--", "demos").split(b"\0")
        return {REPO_ROOT / os.fsdecode(name) for name in names if name.endswith(b".ipynb")}

    untracked = paths("ls-files", "--others", "--exclude-standard")
    selected = {
        p for p in paths("ls-files") | untracked
        if is_discoverable_notebook(p) and p.is_file() and p.resolve() == p
    }
    if deleted_from:
        deleted = paths("diff", "--name-only", "--diff-filter=D", deleted_from)
        selected.update(p for p in deleted if is_discoverable_notebook(p) and not p.exists())
    if notebook:
        target = REPO_ROOT / notebook
        if target not in selected:
            raise ValueError(f"{notebook} is not a selected demo notebook")
        if skipped is not None and REPO_ROOT / PARSLFEST in target.parents:
            raise ValueError(f"Use the benchmark Makefile in {PARSLFEST} to run ParslFest notebooks")
        selected = {target}
    if base:
        selected &= paths("diff", "--name-only", base) | untracked
    if skipped is not None and not notebook:
        for name, reason in load_json(DEFAULT_MANIFEST)["disabled"].items():
            path = REPO_ROOT / name
            if path in selected and "umbridge" in reason.lower().replace("-", ""):
                skipped.append(name)
                selected.remove(path)
    return sorted(selected)


def _expected_counts(cells):
    """Number nonempty code cells using the execution checker's Colab exception."""
    expected = {}
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        source = cell_source_text(cell)
        # The custom qmcpy[test] setup in the ParslFest demos counts as a normal cell.
        if not source.strip() or (
            cell.get("execution_count") is None and source.startswith(BOOTSTRAP_CELL_MARKER)
            and "import google.colab" in source
            and ("!pip install -q qmcpy" in source or "!pip install -q -e {repo_root}" in source)
        ):
            continue
        expected[i] = len(expected) + 1
    return expected


def _order_issues(cells):
    return {i: n for i, n in _expected_counts(cells).items() if cells[i].get("execution_count") != n}


def _images(outputs, mime):
    return [o["data"] for o in outputs if mime in o.get("data", {})]


def _indexed_plots(path):
    """Read Git's working-tree baseline once, matching cells by ID or position."""
    try:
        name = path.relative_to(REPO_ROOT).as_posix()
        cells = json.loads(_git("show", f":{name}", stderr=subprocess.DEVNULL))["cells"]
        return {c.get("id", i): _images(c.get("outputs", ()), "image/png") for i, c in enumerate(cells)}
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}  # Untracked notebook or unreadable baseline.


def _reuse_plots(old, new, indexed=()):
    """Prefer Git's static PNG, then the local copy, when dimensions and RGBA pixels match."""
    def pixels(value):
        from PIL import Image

        with Image.open(BytesIO(b64decode(value))) as image:
            if getattr(image, "is_animated", False):
                return None
            return image.size, image.convert("RGBA").tobytes()

    mime = "image/png"
    saved = zip_longest(indexed, _images(old, mime))
    for current, candidates in zip(_images(new, mime), saved):
        decoded = None
        for previous in candidates:
            if previous is None:
                continue
            if previous[mime] == current[mime]:
                break
            try:
                decoded = decoded or pixels(current[mime])
                if decoded is None:
                    break
                if pixels(previous[mime]) == decoded:
                    current[mime] = previous[mime]
                    break
            except (ImportError, OSError, TypeError, ValueError):
                continue  # Try the next copy if comparison is unavailable.


def _join_streams(outputs):
    """Join adjacent print fragments without moving text past a plot or warning."""
    for name, group in groupby(outputs, lambda out: out.get("name")):
        if name in ("stdout", "stderr"):
            first = next(group)
            first["text"] += "".join(out["text"] for out in group)
            yield first
        else:
            yield from group


def _clean_streams(cells):
    """Join stream fragments and point kernel warnings to the cell defining the code."""
    try:
        from ipykernel.compiler import get_file_name
    except ImportError:  # The kernel may run in another environment.
        get_file_name = None

    sources = {}

    def location(match):
        return f"Cell In[{sources.get(match[1], '?')}], line {match[2]}"

    for cell in cells:
        if cell.cell_type != "code":
            continue
        if get_file_name and cell.execution_count is not None:
            sources[Path(get_file_name(cell.source)).name] = cell.execution_count
        cell.outputs = list(_join_streams(cell.outputs))
        for output in cell.outputs:
            if output.get("name") == "stderr":
                output["text"] = _KERNEL_WARNING.sub(location, output["text"])


def _execute(path, raw, timeout):
    """Run all cells in a fresh local kernel, keeping the original source and metadata."""
    import nbformat
    from nbclient import NotebookClient

    original = json.loads(raw)
    if original.get("nbformat") != 4:
        raise ValueError("expected a version 4 notebook")
    # Cell IDs are valid only from format 4.5. Save repairs only after a full run.
    if original["nbformat_minor"] < 5 and any("id" in c for c in original["cells"]):
        for cell in original["cells"]:
            cell.pop("id", None)
        raw = json.dumps(original).encode()
    nb = nbformat.reads(raw.decode("utf-8"), as_version=4)
    nbformat.validate(nb)
    nb.metadata.pop("widgets", None)
    client = NotebookClient(
        nb, kernel_name="python3", timeout=timeout, record_timing=False, force_raise_errors=True,
    )
    # Skip registered kernels so ipykernel uses sys.executable.
    client.create_kernel_manager().kernel_spec_manager.kernel_dirs = []
    env = os.environ.copy()
    # Keep each kernel from starting another full set of numerical workers.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO_ROOT), env.get("PYTHONPATH"))))
    # Forward the selected demo's checkpoint to the terminal, never auto-confirm it.
    async def confirm(**_):
        request = await client.kc.get_stdin_msg(timeout=min(timeout, 10))
        client.kc.input(input(request["content"]["prompt"] + " "))

    expected = _expected_counts(nb.cells)
    checkpoints = {i for i in expected if nb.cells[i].source.partition("#")[0].strip() == "qp.util.stop_notebook()"}
    if checkpoints and not sys.stdin.isatty():
        raise RuntimeError("stop_notebook() needs an interactive terminal. Run this demo individually with NOTEBOOK=...")
    with client.setup_kernel(cwd=str(path.parent), env=env):
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            # An unnumbered Colab bootstrap may define variables used in later cells.
            cell.execution_count, cell.outputs = None, []
            if not cell.source.strip():
                continue
            if checkpoints:
                client.kc.allow_stdin = i in checkpoints
                client.on_cell_complete = confirm if i in checkpoints else None
            client.execute_cell(cell, i, store_history=i in expected)
            if i not in expected:
                cell.execution_count = None
            elif cell.execution_count != expected[i]:
                raise ValueError(f"cell {i} ran as {cell.execution_count}, expected {expected[i]}")
    client.set_widgets_metadata()
    # Later cells can update a display by its original output index.
    _clean_streams(nb.cells)
    nbformat.validate(nb)
    executed = json.loads(nbformat.writes(nb))
    indexed = _indexed_plots(path)
    for i, (old, new) in enumerate(zip(original["cells"], executed["cells"])):
        if old["cell_type"] == "code":
            _reuse_plots(old["outputs"], new["outputs"], indexed.get(old.get("id", i), ()))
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
    original = json.loads(raw)
    if result == original:
        return False
    if [c["source"] for c in original["cells"]] != [c["source"] for c in result["cells"]]:
        raise ValueError("refresh would change cell source, refusing to overwrite it")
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


def _refresh_group(paths, timeout):
    """Run related notebooks in order, continuing after individual failures."""
    changed = failed = 0
    for path in paths:
        name = path.relative_to(REPO_ROOT)
        print(f"Running {name}", flush=True)
        start = perf_counter()
        try:
            changed += _refresh(path, timeout)
            print(f"Finished {name} in {perf_counter() - start:.1f}s", flush=True)
        except Exception as exc:
            failed += 1
            print(f"{name}: {exc}", file=sys.stderr)
    return changed, failed


def _run(paths, timeout, jobs):
    """Let independent kernels execute concurrently, keeping shared outputs ordered."""
    jobs = min(jobs, _cpu_budget(), len(paths))
    if not paths:
        return 0, 0
    print(f"Running up to {jobs} notebook(s) at a time")
    if jobs == 1:
        return _refresh_group(paths, timeout)
    groups, serial = {}, []
    # UM-Bridge uses shared Docker ports and its own workers.
    disabled = load_json(DEFAULT_MANIFEST)["disabled"]
    for path in paths:
        if path.relative_to(REPO_ROOT).as_posix() in disabled:
            serial.append(path)
        else:
            key = path if path.parent == REPO_ROOT / "demos" else path.parent
            groups.setdefault(key, []).append(path)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(lambda group: _refresh_group(group, timeout), groups.values()))
    if serial:
        results.append(_refresh_group(serial, timeout))
    changed, failed = zip(*results)
    return sum(changed), sum(failed)


def _text(cell):
    for output in cell.get("outputs", []):
        value = output.get("text", output.get("data", {}).get("text/plain", ""))
        yield from "".join(value).splitlines()


def _compare(path, base, details):
    """Count changed cells and optionally collect their plain-text diffs."""
    name = path.relative_to(REPO_ROOT).as_posix()
    if not path.exists():
        return Counter(deleted=1), []
    new = json.loads(path.read_bytes())
    issues = _order_issues(new["cells"])
    counts, edits = Counter(Order=len(issues)), []
    if not _git("ls-tree", "--name-only", base, "--", name):
        counts["new"] = 1
        if details:
            edits.extend(f"@@ cell {i}: expected count {n} @@" for i, n in issues.items())
        return counts, edits
    old = json.loads(_git("show", f"{base}:{name}"))
    if old["metadata"].get("widgets") != new["metadata"].get("widgets"):
        counts["widgets"] = 1
    for i, (a, b) in enumerate(zip_longest(old["cells"], new["cells"], fillvalue={})):
        changes = []
        if a.get("cell_type") != b.get("cell_type") or cell_source_text(a) != cell_source_text(b):
            counts["Source"] += 1
            changes.append(f"{b.get('cell_type', a.get('cell_type'))} source differs")
        before_count, after_count = a.get("execution_count"), b.get("execution_count")
        if before_count != after_count:
            counts["Counts"] += 1
            changes.append(f"count {before_count} -> {after_count}")
        elif i in issues:
            changes.append(f"saved {after_count}")
        if i in issues:
            changes.append(f"expected {issues[i]}")
        lines = []
        if a.get("outputs", []) != b.get("outputs", []):
            counts["Outputs"] += 1
            changes.append("outputs")
            left, right = list(_text(a)), list(_text(b))
            if left != right:
                counts["Text"] += 1
                if details:
                    lines = unified_diff(left, right, n=0, lineterm="")
            images = []
            for mime in ("image/png", "image/svg+xml"):
                before, after = ([data[mime] for data in _images(c.get("outputs", []), mime)] for c in (a, b))
                if before != after:
                    images.append(f"{mime} changed")
            if images:
                counts["Images"] += 1
                changes.extend(images)
        if changes and details:
            edits.append(f"@@ cell {i}: {', '.join(changes)} @@")
            edits.extend(islice(lines, 2, None))
    return counts, edits


def _report(rows, base, ref, failed):
    """Print a Markdown table that also aligns in a terminal."""
    branch = _git("branch", "--show-current").decode().strip() or "HEAD"
    print(f"## Notebook comparison from {ref} (`{base[:8]}`) to the `{branch}` working tree\n")
    if not rows and not failed:
        print("No changed notebooks selected.")
        return
    changed = sum(any(c[k] for k in ("Counts", "Outputs", "widgets")) for _, c, _ in rows)
    new = sum(c["new"] for _, c, _ in rows)
    deleted = sum(c["deleted"] for _, c, _ in rows)
    print(f"**{len(rows) + failed} selected.** Saved counts and outputs differ in {changed} "
          f"and match in {len(rows) - changed - new - deleted}. {new} new, {deleted} deleted, {failed} failed.\n")
    if not rows:
        return
    columns = ("Source", "Counts", "Outputs", "Text", "Images", "Order")
    names = Counter(path.name for path, _, _ in rows)
    table = []
    totals = Counter()
    for path, counts, _ in rows:
        name = path.name if names[path.name] == 1 else path.relative_to(REPO_ROOT).as_posix()
        label = "`" + name.replace("|", r"\|") + "`"
        if counts["new"]:
            label += " (new)"
        elif counts["deleted"]:
            label += " (deleted)"
        elif counts["widgets"]:
            label += " (widget state changed)"
        values = ["-" if counts["deleted"] or (counts["new"] and c != "Order") else counts[c] for c in columns]
        table.append((label, values))
        totals.update(counts)
    if len(table) > 1:
        table.append(("**Total**", [totals[c] for c in columns]))
    width = max(len(label) for label, _ in table)
    print(f"| {'Notebook':<{width}} | " + " | ".join(columns) + " |")
    print("|-" + "-" * width + "-|" + "|".join("-" * (len(c) + 1) + ":" for c in columns) + "|")
    for label, values in table:
        print(f"| {label:<{width}} | " + " | ".join(f"{v:>{len(c)}}" for v, c in zip(values, columns)) + " |")
    print("\n**Source**, **Counts** and **Outputs** count cells that differ from the base. "
          "**Text** and **Images** can overlap within **Outputs**. "
          "**Order** counts missing or out-of-sequence execution numbers in the working tree. "
          "This comparison is read-only.")
    for path, _, edits in rows:
        if edits:
            print(f"\n### `{path.relative_to(REPO_ROOT).as_posix()}`\n\n```diff")
            print(*edits, sep="\n")
            print("```")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="execute trusted notebooks and update in place")
    mode.add_argument("--compare", action="store_true", help="compare saved outputs with Git without executing")
    parser.add_argument("--details", action="store_true", help="include per-cell diffs with --compare")
    parser.add_argument("--changed", action="store_true", help="select changes since the branch point")
    parser.add_argument("--base", help="comparison ref (default HEAD, or origin/develop for --changed)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per cell (default 1800)")
    parser.add_argument("--jobs", type=int, default=2, help="concurrent kernels (default 2, capped at CPUs minus one)")
    parser.add_argument("--notebook", help="run or preview one demo, including UM-Bridge demos skipped in bulk")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    if args.base and not (args.changed or args.compare):
        parser.error("--base requires --changed or --compare")
    if args.details and not args.compare:
        parser.error("--details requires --compare")
    try:
        base = None
        if args.changed:
            remote = _git("branch", "-r", "--list", "origin/develop")
            ref = args.base or ("origin/develop" if remote else "develop")
            base = _git("merge-base", "HEAD", ref).decode().strip()
        elif args.compare:
            ref = args.base or "HEAD"
            base = _git("rev-parse", "--verify", ref).decode().strip()
        # An explicit comparison can reveal order issues even in a file identical to HEAD.
        skipped = []
        paths = _select(args.notebook, base if args.changed or not args.notebook else None,
                        skipped=None if args.compare else skipped, deleted_from=base if args.compare else None)
        # The benchmark notebooks can delete or overwrite tracked outputs before failing.
        parslfest = [p for p in paths if REPO_ROOT / PARSLFEST in p.parents] if not args.compare else []
        paths = [p for p in paths if p not in parslfest]
    except (subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    if skipped:
        print("Skipping UM-Bridge demos in bulk (use NOTEBOOK=<path> for an individual run):")
        for name in skipped:
            print(f"  {name}")
    if parslfest:
        print(f"Skipping ParslFest notebooks. Use the benchmark Makefile in {PARSLFEST}:")
        for path in parslfest:
            print(f"  {path.relative_to(REPO_ROOT)}")
    skipped_count = len(skipped) + len(parslfest)
    if args.run:
        start = perf_counter()
        changed, failed = _run(paths, args.timeout, args.jobs)
        print(f"{len(paths)} notebook(s), {changed} changed, {failed} failed, "
              f"{skipped_count} skipped in {perf_counter() - start:.1f}s")
        return int(bool(failed))
    failed = order_issues = 0
    rows = []
    for path in paths:
        name = path.relative_to(REPO_ROOT)
        try:
            if args.compare:
                rows.append((path, *_compare(path, base, args.details or bool(args.notebook))))
            else:
                issues = _order_issues(json.loads(path.read_bytes())["cells"])
                order_issues += len(issues)
                print(f"{name} ({len(issues)} missing or out of order)" if issues else name)
        except Exception as exc:
            failed += 1
            print(f"{name}: {exc}", file=sys.stderr)
    if args.compare:
        label = f"the merge base with `{ref}`" if args.changed else f"`{ref}`"
        _report(rows, base, label, failed)
    else:
        print(f"{len(paths)} notebook(s) selected, {skipped_count} skipped. Execution count issues found: {order_issues}. "
              "Preview only. Use RUN=1 on the refresh target or --run with Python to execute.")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
