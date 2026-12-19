#!/usr/bin/env python3
"""Check (and, for unambiguous cases, fix) that bibliography/"References"
sections across ``qmcpy/`` docstrings, ``*.md`` files, and ``demos/**/*.ipynb``
notebooks follow this project's house citation convention: IEEE-style numbered
brackets (``[1]``, ``[2]``, ...) in citation order, one entry per number.

Scope, and what is deliberately excluded:

* ``qmcpy/**/*.py`` docstrings -- the ``References:`` section recognised by
  ``scripts/check_docstring.py``.
* Root ``*.md`` files and source ``docs/*.md`` files -- but NOT the files
  ``make copydocs`` generates as build-artifact copies (``docs/README.md``,
  ``docs/AGENTS.md``, ``docs/CONTRIBUTING.md``, ``docs/community.md``,
  ``docs/demos/``, ``docs/paper/``); checking a generated copy would just
  duplicate (or, once it drifts, contradict) findings from its source.
* ``demos/**/*.ipynb`` Markdown cells, including multi-cell bibliographies.
* ``paper/paper.md`` and every ``*.bib`` file are OUT OF SCOPE on purpose:
  that paper is built by Pandoc from BibTeX keys (``[@key]``) resolved
  against ``paper/paper.bib`` under a citation-style-language template, a
  completely different (and already-correct) mechanism. Rewriting its prose
  citations here would not match what Pandoc actually renders.

All checks are informational by default. With ``--strict``, only
``unused-reference`` remains a warning because reading lists need no inline citations.

* ``header-not-colon`` (docstrings only) -- ``References`` / ``**References**``
  instead of the canonical ``References:`` every other Google-style section
  uses (see ``docs/good_practices.md``).
* ``non-bracket-marker`` -- an entry numbered some way other than a plain
  ``[N]`` (``$[N]$``, ``N.``, an unnumbered bullet, an HTML anchor, ...).
* ``numbering-not-sequential`` -- a section's bracket/dot numbers are not
  exactly ``1, 2, 3, ...`` in the order they appear.
* ``missing-year`` -- an entry with no 4-digit year anywhere in its text.
* ``undefined-citation`` (``*.md``/``*.ipynb`` only) -- a ``[N]`` cited in
  the text has no matching ``[N]`` entry in that same document's References
  section.
* ``invalid-citation-range`` -- a citation range runs backwards.
* ``unused-reference`` (``*.md``/``*.ipynb`` only) -- no citation was found
  for an entry. Both ``[3, 4, 5]`` and ``[3]-[5]`` include ``[4]``.

What ``--fix`` actually rewrites (only the unambiguous, purely presentational
cases; everything else above is reported but left for a human, since blindly
renumbering or reformatting free-text citations risks breaking a
cross-reference elsewhere in the same document or silently mangling content
this script cannot reliably parse):

* ``**References**`` / ``References`` (bare header line) -> ``References:``
  in docstrings.
* ``$[N]$`` -> ``[N]`` in Markdown and notebooks, preserving inline code,
  fenced examples and HTML comments.

Usage:
    python scripts/check_ref_style.py [PATH ...] [--strict] [--fix] [--quiet]
                                      [--diff [REF]]

PATH defaults to the whole repository. ``--fix`` rewrites files in place and
then reports what remains. With ``--strict``, only unused references can
remain without failing the check. ``--diff [REF]`` (REF defaults to ``develop``)
restricts scanning/fixing to files that changed relative to REF -- committed
on the branch, modified in the working tree, or untracked. A malformed Markdown
cell reports its file and cell number. With ``--fix``, validation precedes all writes.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from .check_latex_math import _strip_math
else:
    from check_latex_math import _strip_math

REPO_ROOT = Path(__file__).resolve().parent.parent

# Build-artifact copies made by `make copydocs` -- never scan these directly,
# their source (root *.md or demos/) is already in scope.
_GENERATED_MD = {
    REPO_ROOT / "docs" / "README.md",
    REPO_ROOT / "docs" / "AGENTS.md",
    REPO_ROOT / "docs" / "CONTRIBUTING.md",
    REPO_ROOT / "docs" / "community.md",
}
_GENERATED_DIRS = (REPO_ROOT / "docs" / "demos", REPO_ROOT / "docs" / "paper")

# A docstring/markdown/notebook line that *is* a References-type heading.
_DOCSTRING_HEADER = re.compile(r"^\*{0,2}References:?\*{0,2}\s*$")
_MD_HEADING = re.compile(r"^#{1,6}\s.*\b(?:References|Bibliography)\b", re.IGNORECASE)
_MD_BOLD_HEADING = re.compile(
    r"^\*\*[^*]*\b(?:References|Bibliography)\b[^*]*\*\*\s*$", re.IGNORECASE
)
# Any other canonical Google docstring section that would end a References
# block (kept in sync with check_docstring.py's GOOGLE_SECTIONS).
_NEXT_DOCSTRING_SECTION = re.compile(
    r"^\*{0,2}(Args|Arguments|Attributes|Example|Examples|Keyword Args|Note|"
    r"Notes|Raises|Return|Returns|See Also|Todo|Warning|Warnings|Warns|Yield|"
    r"Yields)\*{0,2}:?\s*$"
)

# Entry markers, tried in this order. Each yields (kind, number|None, rest).
_MARKERS = [
    ("dollar-bracket", re.compile(r"^\$\[(\d+)\]\$\s*(.*)$")),
    ("bracket", re.compile(r"^\[(\d+)\]\s*(.*)$")),
    ("dot", re.compile(r"^(\d+)\.\s+(.*)$")),
    ("anchor", re.compile(r'^<a\s+id="[^"]*">\s*</a>\s*(.*)$')),
    ("bullet", re.compile(r"^[-*]\s+(.*)$")),
]
_YEAR = re.compile(r"(?:19|20)\d{2}")


def _classify_marker(line):
    """Return (kind, number_or_None, rest_of_line) if `line` starts an entry."""
    for kind, pattern in _MARKERS:
        m = pattern.match(line)
        if m:
            groups = m.groups()
            number = int(groups[0]) if kind != "anchor" and kind != "bullet" else None
            rest = groups[-1]
            return kind, number, rest
    return None


class Section:
    """One detected References section: its header and parsed entries."""

    def __init__(self, header_lineno, header_text, is_docstring):
        self.header_lineno = header_lineno
        self.header_text = header_text
        self.is_docstring = is_docstring
        self.entries = []  # list of [lineno, kind, number, text] (mutable)

    def add(self, lineno, kind, number, text):
        self.entries.append([lineno, kind, number, text])

    def extend_last(self, text):
        """Append a continuation line to the most recently added entry."""
        if self.entries:
            self.entries[-1][3] = f"{self.entries[-1][3]} {text}".strip()


def _find_sections_in_lines(lines, is_docstring, *, section_breaks=()):
    """Split `lines` (1-indexed access via enumerate below) into Sections.

    A section runs from a References-type header to the next header of the
    same kind (docstring: any canonical section; markdown: any heading line
    at or above the References heading's own level, approximated here by any
    line starting with '#'), a notebook section break, or end of text.
    """
    sections = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].rstrip("\n")
        is_header = (
            _DOCSTRING_HEADER.match(line.strip())
            if is_docstring
            else (_MD_HEADING.match(line.strip()) or _MD_BOLD_HEADING.match(line.strip()))
        )
        if not is_header:
            i += 1
            continue
        section = Section(i + 1, line.strip(), is_docstring)
        j = i + 1
        entry_open = False  # True right after a marker line, until a blank line
        while j < n and j not in section_breaks:
            body_line = lines[j].rstrip("\n")
            stripped = body_line.strip()
            if is_docstring and _NEXT_DOCSTRING_SECTION.match(stripped):
                break
            if is_docstring and stripped in ('"""', "'''"):
                # End of the docstring itself -- stop before folding the
                # closing triple-quote into the last entry's text.
                break
            if not is_docstring and stripped.startswith("#"):
                break
            if not stripped:
                entry_open = False
                j += 1
                continue
            classified = _classify_marker(stripped)
            if classified is not None:
                kind, number, rest = classified
                # An anchor-only line (`<a id="ref1"></a>`) is usually
                # immediately followed by the real `[N] ...` marker line;
                # fold it into that next entry instead of double-counting.
                if kind == "anchor" and not rest:
                    j += 1
                    continue
                section.add(j + 1, kind, number, rest)
                entry_open = True
            elif entry_open:
                # A continuation line of the entry above (e.g. title/venue/year
                # on their own lines) -- fold into that entry's text so
                # `missing-year` sees the whole citation, not just its first line.
                section.extend_last(stripped)
            j += 1
        sections.append(section)
        i = j
    return sections


def _check_section(path, section):
    """Return a list of (lineno, category, detail) findings for one section."""
    findings = []
    if section.is_docstring and ":" not in section.header_text:
        findings.append((
            section.header_lineno, "header-not-colon",
            f"`{section.header_text}` should be `References:` "
            "(matches every other Google-style section header)",
        ))
    numbered_kinds = {"bracket", "dollar-bracket", "dot"}
    seen_numbers = []
    for lineno, kind, number, text in section.entries:
        if kind != "bracket":
            findings.append((
                lineno, "non-bracket-marker",
                f"entry marker is {kind!r}, not a plain `[N]`: {text[:60]!r}",
            ))
        if kind in numbered_kinds and number is not None:
            seen_numbers.append((lineno, number))
        if not _YEAR.search(text):
            findings.append((
                lineno, "missing-year",
                f"no 4-digit year found in entry: {text[:60]!r}",
            ))
    expected = list(range(1, len(seen_numbers) + 1))
    actual = [num for _, num in seen_numbers]
    if seen_numbers and actual != expected:
        findings.append((
            seen_numbers[0][0], "numbering-not-sequential",
            f"entries numbered {actual} in a References section with "
            f"{len(seen_numbers)} entries; expected {expected}",
        ))
    return findings


def _fix_lines(lines, is_docstring):
    """Apply only the unambiguous fixes; return (new_lines, changed)."""
    changed = False
    new_lines = list(lines)
    visible = lines if is_docstring else _mask_fences(lines)
    for i, line in enumerate(lines):
        stripped = line.rstrip("\n")
        newline_suffix = line[len(stripped):]
        fixed = stripped
        if is_docstring and _DOCSTRING_HEADER.match(fixed.strip()) and ":" not in fixed.strip():
            leading_ws = fixed[: len(fixed) - len(fixed.lstrip())]
            body = fixed.strip()
            if body.startswith("**") and body.endswith("**"):
                # `**References**` -> `**References:**` (colon inside the bold markers)
                fixed = f"{leading_ws}**{body[2:-2]}:**"
            else:
                fixed = f"{leading_ws}{body}:"
        fixed = re.sub(r"\$(\[\d+\])\$",
                       lambda m: m[1] if visible[i].startswith(m[0], m.start()) else m[0], fixed)
        if fixed != stripped:
            new_lines[i] = fixed + newline_suffix
            changed = True
    return new_lines, changed


# --------------------------------------------------------------------------
# File discovery
# --------------------------------------------------------------------------

def _iter_python_files(root):
    yield from sorted((root / "qmcpy").rglob("*.py"))


def _iter_markdown_files(root):
    for p in sorted(root.glob("*.md")):
        yield p
    for p in sorted((root / "docs").rglob("*.md")):
        if p in _GENERATED_MD or any(str(p).startswith(str(d)) for d in _GENERATED_DIRS):
            continue
        yield p


def _iter_notebook_files(root):
    yield from sorted((root / "demos").rglob("*.ipynb"))


# --------------------------------------------------------------------------
# Citation/entry key matching (cited [N] vs. defined [N], same document)
# --------------------------------------------------------------------------

# A prose citation is always preceded by whitespace/punctuation or
# line-start ("following [2]", "[1] Author..."); require that so code-like
# indexing (`s(1)[0]`, `w[0]`, `data['x'][-1]`) in a doctest/example line
# doesn't get mistaken for citing reference [0].
# Only positive numbers form a citation group. The two hyphens in [1 -- 3]
# distinguish a range from a character class such as [0-9].
_CITATION = re.compile(
    r"(?<![\w)\]'\"])\[(?:(\d+)"
    r"(?:(?:\]\s*(?:–|--?)\s*\[|\s*--\s*)(\d+))?"
    r"|(?P<group>[1-9]\d*(?:\s*,\s*[1-9]\d*)+))\]"
)
_CODE_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_MARKDOWN_TOKEN = re.compile(r"<!--|--!?>|`+")
_BLOCK_HEADING = re.compile(r"^[ \t]*(?:#{1,6}(?:\s|$)|[=-]+\s*$)")
_PARAGRAPH_START = re.compile(r"^[ \t]*(?:[-+*]|\d{1,9}[.)])\s")


def _is_escaped(line, offset):
    start = offset
    while start and line[start - 1] == "\\":
        start -= 1
    return (offset - start) % 2 != 0


def _inline_code_ends(lines, tokens):
    """Find a matching backtick run within the same Markdown paragraph."""
    ends = {}
    next_run = {}
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index]
        if not line.strip() or _CODE_FENCE.match(line):
            next_run.clear()
            continue
        heading = _BLOCK_HEADING.match(line)
        if heading:
            next_run.clear()
        for token in reversed(tokens[index]):
            if token[0].startswith("`"):
                width = len(token[0])
                start = token.start()
                # An escape consumes the first backtick of an opener only.
                opener_width = width - _is_escaped(line, start)
                if opener_width in next_run:
                    ends[index, start] = next_run[opener_width]
                next_run[width] = (index, token.end())
        if heading or _PARAGRAPH_START.match(line):
            next_run.clear()
    return ends


def _mask_fences(lines):
    """Mask code and HTML comments without shifting visible text."""
    masked = []
    tokens = [list(_MARKDOWN_TOKEN.finditer(line)) for line in lines]
    code_ends = _inline_code_ends(lines, tokens)
    fence = code_end = None
    in_comment = False
    for index, line in enumerate(lines):
        match = _CODE_FENCE.match(line)
        if fence is not None:
            if match and match.group(1).startswith(fence) and not line[match.end():].strip():
                fence = None
            masked.append("")
        elif match and not in_comment:
            fence = match.group(1)
            masked.append("")
        else:
            visible, start = list(line), 0
            for token in tokens[index]:
                marker = token[0]
                if in_comment:
                    if marker in {"-->", "--!>"}:
                        visible[start:token.end()] = " " * (token.end() - start)
                        in_comment = False
                elif code_end is not None:
                    if code_end == (index, token.end()):
                        visible[start:token.end()] = " " * (token.end() - start)
                        code_end = None
                elif marker == "<!--" and not _is_escaped(line, token.start()):
                    in_comment = True
                    start = token.start()
                elif marker.startswith("`"):
                    start = token.start()
                    code_end = code_ends.get((index, start))
                    # Neutralize literal backticks for the downstream math scanner.
                    visible[start:token.end()] = " " * (token.end() - start)
            if in_comment or code_end is not None:
                end = len(line.rstrip("\r\n"))
                visible[start:end] = " " * (end - start)
            masked.append("".join(visible))
    return masked


def _citation_key_findings(scan_lines, definitions):
    """Cross-reference in-text ``[N]`` citations against defined entries.

    Args:
        scan_lines: ``[(loc, line_text), ...]`` for every line in the
            document EXCEPT a References entry's own defining marker line
            (those come in via `definitions` instead, so a definition is
            never also counted as a self-citation).
        definitions: ``[(loc, number), ...]``, one per ``[N] ...`` entry.

    Returns:
        list of ``(loc, category, detail)`` for undefined citations,
        reversed ranges and unused references.
    """
    defined = {}
    for loc, number in definitions:
        defined.setdefault(number, loc)

    cited, findings = {}, []
    for loc, line in scan_lines:
        for m in _CITATION.finditer(line):
            if m["group"]:
                for number in m["group"].split(","):
                    cited.setdefault(int(number), loc)
                continue
            first = int(m[1])
            last = int(m[2]) if m[2] else first
            if last < first:
                findings.append((loc, "invalid-citation-range", f"{m[0]} runs backwards"))
                continue
            # A typo such as [1]–[999999999] must not allocate a billion entries.
            if last - first > len(defined):
                findings.append((loc, "undefined-citation", f"{m[0]} spans more entries than defined"))
                numbers = (n for n in defined if first <= n <= last)
            else:
                numbers = range(first, last + 1)
            for number in numbers:
                cited.setdefault(number, loc)

    for number, loc in sorted(cited.items()):
        if number not in defined:
            findings.append((
                loc, "undefined-citation",
                f"[{number}] is cited here but no References entry defines it",
            ))
    for number, loc in sorted(defined.items()):
        if number not in cited:
            findings.append((
                loc, "unused-reference",
                f"no citation found for [{number}] in this document",
            ))
    return findings


def _bracket_entries(section):
    """This section's `[N] ...`-marker entries, as (lineno, number) pairs."""
    return [
        (lineno, number) for lineno, kind, number, _ in section.entries
        if kind == "bracket" and number is not None
    ]


# --------------------------------------------------------------------------
# Per-file-type check/fix
# --------------------------------------------------------------------------

def check_python_file(path):
    # Docstrings often list sources for the whole algorithm without inline
    # citations. Check entry formatting only.
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    findings = []
    for section in _find_sections_in_lines(lines, is_docstring=True):
        findings.extend(_check_section(path, section))
    return findings


def fix_python_file(path):
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    new_lines, changed = _fix_lines(lines, is_docstring=True)
    if changed:
        path.write_text("".join(new_lines), encoding="utf-8")
    return changed


def check_markdown_file(path):
    return _check_markdown(path, [path.read_text(encoding="utf-8").splitlines(keepends=True)])


_REFERENCE_DETAILS = re.compile(
    r"[,.(]\s*(?:19|20)\d{2}\b|\b(?:doi:\s*10\.\d+|https?://(?:dx\.)?doi\.org/10\.\d+)",
    re.IGNORECASE,
)
_COMPACT_REFERENCE = re.compile(r"(?:[A-Z][\w'’-]*\.?\s+)+(?:19|20)\d{2}\.?")


def _reference_continuation_end(lines):
    """Return the end of leading bibliography entries in a new Markdown cell."""
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        marker = _classify_marker(line)
        entry = i
        if marker and marker[0] == "anchor" and not marker[2] and i + 1 < len(lines):
            entry += 1
            marker = _classify_marker(lines[entry].strip())
        if not marker or marker[0] not in {"bracket", "dollar-bracket"}:
            break

        end = entry + 1
        while end < len(lines):
            line = lines[end].strip()
            if not line or line.startswith("#") or _classify_marker(line):
                break
            end += 1
        # A bare [N] can start a prose sentence. Look for a citation-style
        # date, a DOI, or a compact author-and-year entry in a later cell.
        details = " ".join([marker[2]] + [line.strip() for line in lines[entry + 1:end]])
        if not (_REFERENCE_DETAILS.search(details) or _COMPACT_REFERENCE.fullmatch(details)):
            break
        i = end
    return i


def _check_markdown(path, blocks, *, interrupted_blocks=()):
    """Scan text per cell and let bibliographies continue into adjacent cells."""
    blocks = [_mask_fences(block) for block in blocks]
    lines, section_breaks = [], set()
    for index, block in enumerate(blocks):
        if index in interrupted_blocks:
            section_breaks.add(len(lines))
        elif index:
            continuation = _reference_continuation_end(block)
            if continuation < len(block):
                section_breaks.add(len(lines) + continuation)
        lines.extend(block)
    findings = []
    sections = _find_sections_in_lines(lines, is_docstring=False, section_breaks=section_breaks)
    for section in sections:
        findings.extend(_check_section(path, section))

    definitions = [pair for s in sections for pair in _bracket_entries(s)]
    definition_linenos = {lineno for lineno, _ in definitions}
    prose = (line for block in blocks for _, line in _strip_math(block))
    scan_lines = [(i, line) for i, line in enumerate(prose, 1) if i not in definition_linenos]
    findings.extend(_citation_key_findings(scan_lines, definitions))
    return findings


def fix_markdown_file(path):
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    new_lines, changed = _fix_lines(lines, is_docstring=False)
    if changed:
        path.write_text("".join(new_lines), encoding="utf-8")
    return changed


def _notebook_markdown_cells(notebook):
    for idx, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") == "markdown":
            yield idx, cell


def _notebook_source_lines(cell):
    """Normalize either notebook source representation to a list of lines."""
    source = cell.get("source", [])
    return (source if isinstance(source, str) else "".join(source)).splitlines(keepends=True)


def validate_markdown_notebooks(paths):
    """Report malformed notebook inputs before checking or rewriting files."""
    for path in paths:
        if path.suffix.lower() != ".ipynb":
            continue
        try:
            with path.open(encoding="utf-8") as handle:
                notebook = json.load(handle)
            # Escaped lone surrogates parse as JSON but fail when either formatter writes UTF-8.
            json.dumps(notebook, ensure_ascii=False).encode("utf-8")
            if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
                raise ValueError("expected a notebook with a list of cells")
            for idx, cell in enumerate(notebook["cells"]):
                if not isinstance(cell, dict):
                    raise ValueError(f"cell {idx} must be an object")
                if cell.get("cell_type") == "markdown":
                    source = cell.get("source", [])
                    if not (isinstance(source, str) or isinstance(source, list)
                            and all(isinstance(line, str) for line in source)):
                        raise ValueError(f"cell {idx} source must be a string or list of strings")
        except (OSError, ValueError) as exc:
            print(f"error: invalid notebook {path}: {exc}", file=sys.stderr)
            return False
    return True


def check_notebook_file(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    blocks, locations = [], []
    interrupted_blocks = set()
    previous = -1
    for idx, cell in _notebook_markdown_cells(notebook):
        if idx != previous + 1:
            interrupted_blocks.add(len(blocks))
        lines = _notebook_source_lines(cell)
        blocks.append(lines)
        locations.extend(f"cell {idx}, line {i}" for i in range(1, len(lines) + 1))
        previous = idx
    findings = _check_markdown(path, blocks, interrupted_blocks=interrupted_blocks)
    return [(locations[n - 1], cat, detail) for n, cat, detail in findings]


def fix_notebook_file(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    for _, cell in _notebook_markdown_cells(notebook):
        lines = _notebook_source_lines(cell)
        new_lines, cell_changed = _fix_lines(lines, is_docstring=False)
        if cell_changed:
            cell["source"] = "".join(new_lines) if isinstance(cell.get("source"), str) else new_lines
            changed = True
    if changed:
        # ensure_ascii=False: keep existing unicode bytes as-is (matches how
        # this repo's notebooks are already saved) instead of rewriting every
        # non-ASCII character in the file into a \uXXXX escape, which would
        # turn a one-line fix into a repo-wide encoding diff.
        path.write_text(
            json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return changed


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def _display_path(f, root):
    """Path for printing: relative to `root` when possible, else relative to
    the current directory (e.g. a file outside `root` entirely, such as a
    scratch file under the OS's temp directory), else absolute."""
    for base in (root, Path.cwd()):
        try:
            return f.relative_to(base).as_posix()
        except ValueError:
            continue
    return f.as_posix()


def _changed_files(ref):
    """Return resolved paths of files that changed relative to `ref`.

    Union of files committed on the branch (``ref...HEAD``), files modified
    in the working tree, and untracked files. Raises ``RuntimeError`` if git
    is unavailable or ``ref`` cannot be resolved.
    """
    commands = (
        ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{ref}...HEAD"],
        ["git", "diff", "--name-only", "--diff-filter=ACMR", "HEAD"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    )
    names = set()
    for cmd in commands:
        try:
            out = subprocess.run(
                [*cmd, "-z"], capture_output=True, check=True, cwd=REPO_ROOT,
            ).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"`{' '.join(cmd)}` failed: {exc}") from exc
        names.update(os.fsdecode(name) for name in out.split(b"\0") if name)
    return {(REPO_ROOT / n).resolve() for n in names}


def _parse_diff_flag(argv):
    """Pull ``--diff [REF]`` out of `argv`; return (remaining_argv, ref|None)."""
    args, ref, i = [], None, 0
    while i < len(argv):
        a = argv[i]
        if a == "--diff":
            nxt = argv[i + 1] if i + 1 < len(argv) else ""
            if nxt and not nxt.startswith("-"):
                ref, i = nxt, i + 2
            else:
                ref, i = "develop", i + 1
            continue
        if a.startswith("--diff="):
            ref = a.split("=", 1)[1] or "develop"
            i += 1
            continue
        args.append(a)
        i += 1
    return args, ref


def _summary(total, n_files, by_cat, label):
    if total == 0:
        return f"{label}: no issues in {n_files} file(s)"
    breakdown = ", ".join(f"{v} {k}" for k, v in sorted(by_cat.items()))
    return f"{label}: {total} issue(s) across {n_files} file(s): {breakdown}"


def main(argv):
    argv, diff_ref = _parse_diff_flag(list(argv))
    strict = "--strict" in argv
    quiet = "--quiet" in argv
    do_fix = "--fix" in argv
    paths = [a for a in argv if not a.startswith("-")]
    root = REPO_ROOT

    if paths:
        py_files, md_files, nb_files = [], [], []
        for p in map(Path, paths):
            p = p.resolve()
            if p.suffix == ".py":
                py_files.append(p)
            elif p.suffix == ".md":
                md_files.append(p)
            elif p.suffix == ".ipynb":
                nb_files.append(p)
            elif p.is_dir():
                py_files.extend(sorted(p.rglob("*.py")))
                md_files.extend(sorted(p.rglob("*.md")))
                nb_files.extend(sorted(p.rglob("*.ipynb")))
    else:
        py_files = list(_iter_python_files(root))
        md_files = list(_iter_markdown_files(root))
        nb_files = list(_iter_notebook_files(root))

    if diff_ref is not None:
        try:
            changed = _changed_files(diff_ref)
        except RuntimeError as exc:
            print(f"--diff {diff_ref}: skipped ({exc})", file=sys.stderr)
            changed = None
        else:
            py_files = [f for f in py_files if f.resolve() in changed]
            md_files = [f for f in md_files if f.resolve() in changed]
            nb_files = [f for f in nb_files if f.resolve() in changed]
    elif paths:
        changed = None  # Report unused entries in explicitly requested files too.
    else:
        # unused-reference is noisy on pre-existing bibliography-style
        # References sections (e.g. community.md's publication list) that
        # were never meant to be inline-cited. Always restrict that one
        # category to files changed relative to develop, even when the
        # whole repo is otherwise in scope (no --diff passed), so plain
        # `make check`/`check_ref_style` stays quiet about files nobody's
        # touching; --diff already does this for every category.
        try:
            changed = _changed_files("develop")
        except RuntimeError:
            changed = None

    if not validate_markdown_notebooks(nb_files):
        return 2

    checkers = (
        (py_files, check_python_file, fix_python_file),
        (md_files, check_markdown_file, fix_markdown_file),
        (nb_files, check_notebook_file, fix_notebook_file),
    )

    total = 0
    by_cat = {}
    per_file = {}
    n_fixed = 0
    for files, check_fn, fix_fn in checkers:
        for f in files:
            try:
                if do_fix:
                    if fix_fn(f):
                        n_fixed += 1
                findings = check_fn(f)
            except (SyntaxError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                print(f"{_display_path(f, root)}: skipped ({exc})", file=sys.stderr)
                continue
            if changed is not None and f.resolve() not in changed:
                findings = [finding for finding in findings if finding[1] != "unused-reference"]
            if findings:
                per_file[f] = findings
                for _, cat, _ in findings:
                    by_cat[cat] = by_cat.get(cat, 0) + 1
                    total += 1

    n_files = len(py_files) + len(md_files) + len(nb_files)
    if total and not quiet:
        print()
        for f, findings in per_file.items():
            for lineno, cat, detail in findings:
                print(f"  - {_display_path(f, root)}:{lineno}: {cat}: {detail}")
    if do_fix:
        print(f"  - fixed {n_fixed} file(s) (header colon / `$[N]$` -> `[N]`)")
    print("  - " + _summary(total, n_files, by_cat, f"{n_files} file(s) scanned"))

    failed = strict and any(cat != "unused-reference" for cat in by_cat)
    if total == 0:
        print(f"clean  (0 of {n_files} files)")
    else:
        prefix = "ERROR" if failed else "WARNING"
        print(
            f"{prefix}: {len(per_file)} file(s) with issues  "
            f"({len(per_file)} of {n_files} files)"
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
