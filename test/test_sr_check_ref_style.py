from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from scripts.check_demo_references import _has_references
from scripts.check_ref_style import check_markdown_file, check_notebook_file, fix_notebook_file, main


class TestCheckRefStyle(unittest.TestCase):

    def test_markdown_code_is_not_treated_as_a_citation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.md"
            path.write_text(
                "Use `values[1]` in this example.\n\n"
                "```python\n"
                "values[2]\n"
                "```\n",
                encoding="utf-8",
            )

            self.assertEqual(check_markdown_file(path), [])

    def test_bibliography_heading_defines_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.md"
            path.write_text(
                "This method is described in [1].\n\n"
                "## Bibliography\n\n"
                "[1] A. Author, Example, 2024.\n",
                encoding="utf-8",
            )

            self.assertEqual(check_markdown_file(path), [])

    def test_citation_at_start_of_prose_line_is_used(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.md"
            path.write_text(
                "[1] describes the method.\n\n"
                "## References\n\n"
                "[1] A. Author, Example, 2024.\n",
                encoding="utf-8",
            )

            self.assertEqual(check_markdown_file(path), [])

    def test_notebook_code_spans_and_fences_are_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.ipynb"
            path.write_text(
                json.dumps({
                    "cells": [{
                        "cell_type": "markdown",
                        "source": [
                            "Use `[1]`.\n",
                            "```text\n",
                            "See [2].\n",
                        ],
                    }, {"cell_type": "markdown", "source": "See [3]."}],
                }),
                encoding="utf-8",
            )

            findings = check_notebook_file(path)
            self.assertEqual([(loc, category) for loc, category, _ in findings],
                             [("cell 1, line 1", "undefined-citation")])

    def test_fenced_refs(self):
        self._check_hidden_refs("~~~markdown\n## References\n~~~example\n[1] Example, 2024.\n~~~\n")

    def test_html_comments(self):
        self._check_hidden_refs("\n<!--\n## References\n[1] Hidden, 2024.\n-->", "<!-- [9] --> ")
        self._check_hidden_refs("", "<!--\n[9] --!> ")

    def test_visible_citations_after_literal_delimiters(self):
        samples = (
            r"Use \<!-- and \` literally. See [9].",
            "A literal `.\n\nSee [9]. Another literal `.",
            "Keep ``[2]` and\n[3]`` as code. See [9].",
        )
        with tempfile.TemporaryDirectory() as directory:
            for suffix, check in ((".md", check_markdown_file), (".ipynb", check_notebook_file)):
                path = Path(directory) / ("example" + suffix)
                for sample in samples:
                    with self.subTest(suffix=suffix, sample=sample):
                        text = sample if suffix == ".md" else json.dumps({
                            "cells": [{"cell_type": "markdown", "source": sample}],
                        })
                        path.write_text(text, encoding="utf-8")
                        findings = check(path)
                        self.assertEqual([cat for _, cat, _ in findings], ["undefined-citation"])
                        self.assertIn("[9]", findings[0][2])

    def _check_hidden_refs(self, sample, prefix=""):
        with tempfile.TemporaryDirectory() as directory:
            for suffix, check in ((".md", check_markdown_file), (".ipynb", check_notebook_file)):
                path = Path(directory) / ("example" + suffix)
                for prose, expected in (("", []), ("See [1].\n", ["undefined-citation"])):
                    with self.subTest(suffix=suffix, prose=prose):
                        text = prefix + prose + sample
                        if suffix == ".ipynb":
                            text = json.dumps({"cells": [{"cell_type": "markdown", "source": text}]})
                        path.write_text(text, encoding="utf-8")
                        findings = check(path)
                        self.assertEqual([cat for _, cat, _ in findings], expected)
                        if expected:
                            self.assertIn("[1]", findings[0][2])

    def test_split_refs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "demo.ipynb")
            sources = ["See [1, 2].", "## References", '[1] A. Author, "A paper," 2024.', ["[2] B 2025."],
                       "## Next\n[3] is undefined."]
            cells = [{"cell_type": "markdown", "source": s} for s in sources]
            path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
            self.assertEqual([(loc, cat) for loc, cat, _ in check_notebook_file(path)],
                             [("cell 4, line 2", "undefined-citation")])

    def test_split_markers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "demo.ipynb")
            for marker in ("-", "1."):
                with self.subTest(marker=marker):
                    sources = ["## References", f"{marker} A. Author, Paper, 2024."]
                    cells = [{"cell_type": "markdown", "source": s} for s in sources]
                    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
                    self.assertEqual([(loc, cat) for loc, cat, _ in check_notebook_file(path)],
                                     [("cell 1, line 1", "non-bracket-marker")])

    def test_reference_section_ends_before_later_notebook_prose(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "demo.ipynb")
            cases = (
                ("**Example**\n\n1. Double the sample size.", []),
                ("- Double the sample size.", []),
                ("[1] describes the method.", []),
                ("[2] describes a method published in 2024.", [("cell 1, line 1", "undefined-citation")]),
            )
            for later, expected in cases:
                with self.subTest(later=later):
                    sources = ["See [1].\n\n## References\n[1] A. Author, 2024.", later]
                    cells = [{"cell_type": "markdown", "source": s} for s in sources]
                    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
                    self.assertEqual([(loc, cat) for loc, cat, _ in check_notebook_file(path)], expected)

    def test_split_refs_keep_multiline_entry_and_stop_at_list(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "demo.ipynb")
            sources = [
                "See [1].\n\n## References",
                ["[1] The example uses the data from:\n", "A. Author, Reference dataset, 2024.\n",
                 "\n", "1. Double the sample size."],
            ]
            cells = [{"cell_type": "markdown", "source": s} for s in sources]
            path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
            self.assertEqual(check_notebook_file(path), [])

    def test_code_cells_end_reference_sections(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "demo.ipynb")
            cells = [
                {"cell_type": "markdown", "source": "See [1].\n\n## References\n[1] A, 2024."},
                {"cell_type": "code", "source": "print('Hello')"},
                {"cell_type": "markdown", "source": "[2] B, 2025."},
            ]
            path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
            self.assertEqual([(loc, cat) for loc, cat, _ in check_notebook_file(path)],
                             [("cell 2, line 1", "undefined-citation")])

    def test_demo_references(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "demo.ipynb")
            tail = [{"cell_type": "code", "source": "# References"}] * 5
            for source, expected in (("## References", True), (["**Biblio", "graphy**"], True),
                                     ("~~~\n## References\n~~~", False)):
                cell = {"cell_type": "markdown", "source": source}
                path.write_text(json.dumps({"cells": [cell, *tail]}), encoding="utf-8")
                self.assertEqual(_has_references(path), expected, source)

    def test_notebook_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.ipynb"
            for citation, expected in ((1, []), (2, ["undefined-citation", "unused-reference"])):
                text = f"See [{citation}].\n\n## References\n\n[1] A. Author, Example, 2024.\n"
                for source in (text, text.splitlines(keepends=True), [text], list(text)):
                    with self.subTest(source=source):
                        notebook = {"cells": [{"cell_type": "markdown", "source": source}]}
                        path.write_text(json.dumps(notebook), encoding="utf-8")
                        findings = check_notebook_file(path)
                        self.assertEqual([finding[1] for finding in findings], expected)
                        if expected:
                            self.assertEqual(findings[0][0], "cell 0, line 1")
                        with redirect_stdout(StringIO()):
                            status = main([str(path), "--strict"])
                        self.assertEqual(status, int(bool(expected)))

    def test_unused_warning(self):
        with tempfile.TemporaryDirectory() as folder:
            for ext in (".md", ".ipynb"):
                path = Path(folder, "reading" + ext)
                for prose, status in (("", 0), ("See [2].\n", 1)):
                    with self.subTest(ext=ext, prose=prose), redirect_stdout(StringIO()) as out:
                        text = prose + "\n## References\n\n[1] A. Author, 2024.\n"
                        if ext == ".ipynb":
                            text = json.dumps({"cells": [{"cell_type": "markdown", "source": text}]})
                        path.write_text(text, encoding="utf-8")
                        self.assertEqual(main([str(path), "--strict"]), status)
                        self.assertIn("unused-reference", out.getvalue())
                        self.assertIn("ERROR:" if status else "WARNING:", out.getvalue())
                        self.assertEqual("undefined-citation" in out.getvalue(), bool(status))

    def test_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            for ext, check in ((".md", check_markdown_file), (".ipynb", check_notebook_file)):
                path = Path(folder, "ranges" + ext)
                for span in ("[3]–[5]", "[3]-[5]", "[3] -- [5]", "[3 -- 5]", "[3, 4, 5]", "[3,4,5]"):
                    for missing in (False, True):
                        with self.subTest(ext=ext, span=span, missing=missing):
                            text = (f"**REMARK.** For additional references, see [1, 2] and {span}.\n"
                                    "See [1] (Sec. 1, pp. 1-2). Ignore `[6]–[8]`, `[6, 7]` and [0-9].\n"
                                    "The domain is $[0, 1]$ or $$\n[4, 6]\n$$.\n\n## References\n")
                            entries = (1, 2, 3, 5) if missing else range(1, 6)
                            text += "".join(f"[{i}] A. Author, 2024.\n" for i in entries)
                            if ext == ".ipynb":
                                text = json.dumps({"cells": [{"cell_type": "markdown", "source": list(text)}]})
                            path.write_text(text, encoding="utf-8")
                            findings = check(path)
                            if missing:
                                errors = [msg for _, cat, msg in findings if cat == "undefined-citation"]
                                self.assertEqual(len(errors), 1)
                                self.assertIn("[4]", errors[0])
                            else:
                                self.assertEqual(findings, [])

    def test_bad_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "ranges.md")
            path.write_text("See [3]–[1] and [1]–[9999].\n\n## References\n[1] A, 2024.\n",
                            encoding="utf-8")
            self.assertEqual([cat for _, cat, _ in check_markdown_file(path)],
                             ["invalid-citation-range", "undefined-citation"])
            with redirect_stdout(StringIO()):
                self.assertEqual(main([str(path), "--strict"]), 1)

    def test_notebook_fix_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.ipynb"
            for as_string in (False, True):
                with self.subTest(as_string=as_string):
                    sample = "```markdown\n$[2]$ Example, 2024.\n```\n"
                    prose = ("Keep `$[2]$`, ``$[3]$`` and <!-- $[4]$ --><!-- $[5]$ --!>. See $[1]$.\n"
                             r"Use \<!-- and \` literally. See $[1]$."
                             "\n\n"
                             "## References\n\n$[1]$ A. Author, Example, 2024.\n")
                    text = prose + sample
                    source = text if as_string else list(text)  # Split even the citation markers.
                    notebook = {"cells": [{"cell_type": "markdown", "source": source}]}
                    path.write_text(json.dumps(notebook), encoding="utf-8")
                    self.assertTrue(fix_notebook_file(path))
                    fixed = json.loads(path.read_text())["cells"][0]["source"]
                    expected = prose.replace("$[1]$", "[1]") + sample
                    self.assertEqual(fixed, expected if as_string else expected.splitlines(keepends=True))
                    self.assertEqual(check_notebook_file(path), [])
                    self.assertFalse(fix_notebook_file(path))

    def test_fix_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            good = Path(directory) / "a.ipynb"
            bad = Path(directory) / "b.ipynb"
            source = "See $[1]$.\n\n## References\n\n[1] A. Author, 2024.\n"
            cell = {"cell_type": "markdown", "metadata": {}, "source": source}
            notebook = {"nbformat": 4, "nbformat_minor": 4, "metadata": {}, "cells": [cell]}
            original = json.dumps(notebook).encode()
            cell["source"] = None
            malformed = json.dumps(notebook).encode()
            good.write_bytes(original)
            bad.write_bytes(malformed)
            for flags in (["--strict"], ["--fix", "--strict"]):
                with self.subTest(flags=flags), redirect_stderr(StringIO()) as stderr:
                    self.assertEqual(main([*flags, directory]), 2)
                    self.assertIn("b.ipynb: cell 0 source", stderr.getvalue())
                    self.assertEqual(good.read_bytes(), original)
                    self.assertEqual(bad.read_bytes(), malformed)
            bad.write_bytes(original)
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["--fix", "--strict", directory]), 0)
            for path in (good, bad):
                fixed = json.loads(path.read_bytes())["cells"][0]["source"]
                self.assertEqual(fixed, source.replace("$[1]$", "[1]"))


if __name__ == "__main__":
    unittest.main()
