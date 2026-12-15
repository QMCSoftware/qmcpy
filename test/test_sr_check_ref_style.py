from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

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
        sample = "~~~markdown\n## References\n~~~example\n[1] Example, 2024.\n~~~\n"
        with tempfile.TemporaryDirectory() as directory:
            for suffix, check in ((".md", check_markdown_file), (".ipynb", check_notebook_file)):
                path = Path(directory) / ("example" + suffix)
                for prose, expected in (("", []), ("See [1].\n", ["undefined-citation"])):
                    with self.subTest(suffix=suffix, prose=prose):
                        text = prose + sample
                        if suffix == ".ipynb":
                            text = json.dumps({"cells": [{"cell_type": "markdown", "source": text}]})
                        path.write_text(text, encoding="utf-8")
                        self.assertEqual([category for _, category, _ in check(path)], expected)

    def test_notebook_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.ipynb"
            for as_string in (False, True):
                for citation, expected in ((1, []), (2, ["undefined-citation", "unused-reference"])):
                    with self.subTest(as_string=as_string, citation=citation):
                        text = f"See [{citation}].\n\n## References\n\n[1] A. Author, Example, 2024.\n"
                        source = text if as_string else text.splitlines(keepends=True)
                        notebook = {"cells": [{"cell_type": "markdown", "source": source}]}
                        path.write_text(json.dumps(notebook), encoding="utf-8")
                        findings = check_notebook_file(path)
                        self.assertEqual([finding[1] for finding in findings], expected)
                        if expected:
                            self.assertEqual(findings[0][0], "cell 0, line 1")
                        with redirect_stdout(StringIO()):
                            status = main([str(path), "--strict"])
                        self.assertEqual(status, int(bool(expected)))

    def test_notebook_fix_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.ipynb"
            for as_string in (False, True):
                with self.subTest(as_string=as_string):
                    sample = "```markdown\n$[2]$ Example, 2024.\n```\n"
                    prose = "See $[1]$.\n\n## References\n\n$[1]$ A. Author, Example, 2024.\n"
                    text = prose + sample
                    source = text if as_string else text.splitlines(keepends=True)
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
