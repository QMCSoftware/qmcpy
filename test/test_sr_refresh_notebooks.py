"""Fast tests for the local demo refresh commands. No kernel or network required."""

from base64 import b64encode
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import refresh_notebooks as refresh
from scripts.check_colab_notebooks import BOOTSTRAP_CELL_MARKER


class TestRefreshNotebooks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        root = patch.object(refresh, "REPO_ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.path = self.root / "demos" / "café example.ipynb"
        self.path.parent.mkdir()
        self.original = {"nbformat": 4, "nbformat_minor": 4, "metadata": {"keep": True}, "cells": [{
            "cell_type": "code", "metadata": {"tags": ["demo"]}, "source": ["print(2)"],
            "execution_count": 7, "outputs": [{"output_type": "stream", "name": "stdout", "text": "1\n"}],
        }]}
        self.path.write_text(json.dumps(self.original), encoding="utf-8")

    def test_changed(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

        git("init", "-q")
        removed = self.path.with_name("deleted.ipynb")
        removed.write_bytes(self.path.read_bytes())
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
        removed.unlink()
        extra = self.path.with_name("extra.ipynb")
        extra.write_bytes(self.path.read_bytes())
        self.path.with_name("sc_scratch.ipynb").write_bytes(self.path.read_bytes())
        self.assertEqual(refresh._select(None, "HEAD"), [extra])
        self.original["cells"][0]["outputs"][0]["text"] = "2\n"
        self.original["cells"][0]["outputs"].append({
            "output_type": "display_data", "metadata": {}, "data": {"image/png": "iVBORw0KGgo="},
        })
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        before = self.path.read_bytes()
        with patch.object(refresh, "_execute") as execute, redirect_stdout(StringIO()) as output:
            self.assertEqual(refresh.main(["--changed", "--base", "HEAD"]), 0)
            self.assertEqual(refresh.main(["--compare"]), 0)
            execute.assert_not_called()
        self.assertIn("2 notebook(s) selected", output.getvalue())
        self.assertIn("cell 0", output.getvalue())
        self.assertIn("-1\n  +2", output.getvalue())
        self.assertIn("image/png changed", output.getvalue())
        self.assertNotIn("iVBORw0KGgo=", output.getvalue())
        self.assertEqual(self.path.read_bytes(), before)

    def test_failure(self):
        before = self.path.read_bytes()
        with patch.object(refresh, "_select", return_value=[self.path]), \
                patch.object(refresh, "_execute", side_effect=TimeoutError("timeout")):
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(refresh.main(["--run"]), 1)
        self.assertEqual(self.path.read_bytes(), before)

    def test_concurrent_edit(self):
        def edit(path, raw, timeout):
            path.write_bytes(b"new edit")
            return dict(self.original, cells=[])

        with patch.object(refresh, "_execute", edit), self.assertRaisesRegex(RuntimeError, "changed"):
            refresh._refresh(self.path, 10)
        self.assertEqual(self.path.read_bytes(), b"new edit")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    @unittest.skipUnless(find_spec("nbclient"), "requires notebook stack")
    def test_refresh(self):
        import nbformat

        bootstrap = (BOOTSTRAP_CELL_MARKER + "\ntry:\n import google.colab\nexcept ImportError:\n"
                     " IN_COLAB = False\nif IN_COLAB:\n !pip install -q qmcpy\n")
        cells = self.original["cells"]
        cells.insert(0, dict(cells[0], source=bootstrap, execution_count=None, outputs=[]))
        cells.append(dict(cells[1], source=" "))
        self.path.write_text(json.dumps(self.original), encoding="utf-8")

        def run(cell, index, store_history):
            self.assertEqual(store_history, index == 1)
            self.assertEqual(cell.outputs, [])
            cell.execution_count = index
            if store_history:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text="2\n"))

        with patch("nbclient.NotebookClient") as client:
            client.return_value.execute_cell.side_effect = run
            self.assertTrue(refresh._refresh(self.path, 10))
            self.assertEqual(client.return_value.execute_cell.call_count, 2)
        saved = json.loads(self.path.read_bytes())
        self.assertEqual([c["execution_count"] for c in saved["cells"]], [None, 1, None])
        for i, (cell, original) in enumerate(zip(saved["cells"], cells)):
            self.assertEqual(cell["source"], original["source"])
            self.assertEqual(cell["metadata"], original["metadata"])
            self.assertEqual(list(refresh._text(cell)), ["2"] if i == 1 else [])
        self.assertEqual(saved["metadata"], self.original["metadata"])

    @unittest.skipUnless(find_spec("PIL"), "requires Pillow")
    def test_plots(self):
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        def plot(color, level):
            stream = BytesIO()
            meta = PngInfo()
            meta.add_text("Software", f"version {level}")
            Image.new("RGB", (4, 4), color).save(stream, "PNG", compress_level=level, pnginfo=meta)
            return {"data": {"image/png": b64encode(stream.getvalue()).decode()}}

        old, new = plot("red", 0), [plot("red", 9), plot("blue", 9)]
        self.assertNotEqual(old, new[0])
        refresh._reuse_plots([{}, old, old], new)
        self.assertEqual(new, [old, plot("blue", 9)])
