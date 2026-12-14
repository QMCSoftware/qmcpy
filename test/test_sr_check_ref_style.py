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
                            "Use `values[1]`.\n",
                            "```python\n",
                            "values[2]\n",
                            "```\n",
                        ],
                    }],
                }),
                encoding="utf-8",
            )

            self.assertEqual(check_notebook_file(path), [])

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
                    text = "See $[1]$.\n\n## References\n\n$[1]$ A. Author, Example, 2024.\n"
                    source = text if as_string else text.splitlines(keepends=True)
                    notebook = {"cells": [{"cell_type": "markdown", "source": source}]}
                    path.write_text(json.dumps(notebook), encoding="utf-8")
                    self.assertTrue(fix_notebook_file(path))
                    fixed = json.loads(path.read_text())["cells"][0]["source"]
                    expected = text.replace("$[1]$", "[1]")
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
            with redirect_stderr(StringIO()) as stderr:
                self.assertEqual(main(["--fix", directory]), 2)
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
