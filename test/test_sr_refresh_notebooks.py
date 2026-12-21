"""Fast tests for the local demo refresh commands. No kernel or network required."""

from base64 import b64encode
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Barrier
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

    def _commit(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

        git("init", "-q")
        removed = self.path.with_name("deleted.ipynb")
        removed.write_bytes(self.path.read_bytes())
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
        removed.unlink()

    @unittest.skipUnless(shutil.which("make"), "requires make")
    def test_format(self):
        shutil.copy(Path(__file__).resolve().parents[1] / "makefile", self.root)

        def dry_run(*args):
            return subprocess.check_output(
                ["make", "-n", "PYTHON=python", *args], cwd=self.root, text=True,
                env=dict(os.environ, RUN="1", REFRESH="1"),
            )

        preview = dry_run("format", "RUN=1")
        self.assertIn("scripts.refresh_notebooks", preview)
        self.assertIn("--changed", preview)
        self.assertNotIn("--run", preview)
        run = dry_run("format", "REFRESH=1", "JOBS=4")
        self.assertIn("--run", run)
        self.assertIn('--jobs "4"', run)
        self.assertNotIn("scripts.refresh_notebooks", dry_run("check", "REFRESH=1"))

    def test_changed(self):
        self._commit()
        extra = self.path.with_name("extra.ipynb")
        extra.write_bytes(self.path.read_bytes())
        self.path.with_name("sc_scratch.ipynb").write_bytes(self.path.read_bytes())
        self.assertEqual(refresh._select(None, "HEAD"), [extra])
        self.original["cells"][0]["execution_count"] = 1
        self.original["cells"][0]["outputs"][0]["text"] = "2\n"
        self.original["cells"][0]["outputs"].append({
            "output_type": "display_data", "metadata": {},
            "data": {"image/png": "iVBORw0KGgo=", "image/svg+xml": "<svg/>"},
        })
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        before = self.path.read_bytes()
        with patch.object(refresh, "_execute") as execute, redirect_stdout(StringIO()) as output:
            self.assertEqual(refresh.main(["--changed", "--base", "HEAD"]), 0)
            self.assertEqual(refresh.main(["--compare"]), 0)
            with redirect_stdout(StringIO()) as details:
                self.assertEqual(refresh.main(["--compare", "--details"]), 0)
            execute.assert_not_called()
        self.assertIn("2 notebook(s) selected", output.getvalue())
        self.assertIn("differ in 1 and match in 0", output.getvalue())
        self.assertIn("`extra.ipynb` (new)", output.getvalue())
        self.assertIn("1 new, 1 deleted, 0 failed", output.getvalue())
        self.assertIn("`deleted.ipynb` (deleted)", output.getvalue())
        self.assertIn("| Source | Counts | Outputs | Text | Images | Order |", output.getvalue())
        total = next(line for line in output.getvalue().splitlines() if "**Total**" in line)
        self.assertEqual([int(c) for c in total.split("|")[2:-1]], [0, 1, 1, 1, 1, 1])
        self.assertNotIn("cell 0", output.getvalue())
        self.assertIn("cell 0: count 7 -> 1", details.getvalue())
        self.assertIn("-1\n+2", details.getvalue())
        self.assertIn("image/png changed", details.getvalue())
        self.assertNotIn("iVBORw0KGgo=", details.getvalue())
        self.assertNotIn("<svg/>", details.getvalue())
        self.assertEqual(self.path.read_bytes(), before)

    def test_deleted(self):
        self._commit()
        subprocess.run(["git", "add", "-u"], cwd=self.root, check=True)
        for args in ([], ["--notebook", "demos/deleted.ipynb"]):
            with self.subTest(args=args), redirect_stdout(StringIO()) as output:
                self.assertEqual(refresh.main(["--compare", *args]), 0)
                self.assertIn("0 new, 1 deleted, 0 failed", output.getvalue())
                self.assertIn("`deleted.ipynb` (deleted)", output.getvalue())
        self.assertFalse(self.path.with_name("deleted.ipynb").exists())

    def test_details(self):
        cell = self.original["cells"][0]
        cell["outputs"][0]["text"] = "old\n" * 8
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        self._commit()
        cell["outputs"][0]["text"] = "new\n" * 8
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(refresh.main(["--compare", "--notebook", str(self.path)]), 0)
        self.assertEqual(output.getvalue().count("-old\n"), 8)
        self.assertEqual(output.getvalue().count("+new\n"), 8)

    def test_source_only(self):
        self._commit()
        self.original["cells"][0]["source"] = ["print(1)"]
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(refresh.main(["--compare", "--details"]), 0)
        self.assertIn("differ in 0 and match in 1", output.getvalue())
        self.assertIn("code source differs", output.getvalue())
        self.assertIn("saved 7, expected 1", output.getvalue())

    def test_order(self):
        setup = BOOTSTRAP_CELL_MARKER + "\nimport google.colab\n!pip install -q "
        code = self.original["cells"][0]
        cells = [
            dict(code, source=setup + "qmcpy", execution_count=None), dict(code, source=" "),
            dict(code, source=setup + '"qmcpy[test]"', execution_count=None),
            dict(code, execution_count=2), dict(code, execution_count=2),
        ]
        self.assertEqual(refresh._order_issues(cells), {2: 1, 4: 3})

    def test_unchanged_file(self):
        self._commit()
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(refresh.main([]), 0)
            self.assertEqual(refresh.main(["--compare", "--notebook", str(self.path)]), 0)
        self.assertIn("1 missing or out of order", output.getvalue())
        self.assertIn("saved 7, expected 1", output.getvalue())

    def test_source_guard(self):
        before = self.path.read_bytes()
        self.original["cells"][0]["source"] = ["print(3)"]
        with patch.object(refresh, "_execute", return_value=self.original):
            with self.assertRaisesRegex(ValueError, "change cell source"):
                refresh._refresh(self.path, 10)
        self.assertEqual(self.path.read_bytes(), before)

    @unittest.skipUnless(find_spec("nbclient"), "requires notebook stack")
    def test_bad_run(self):
        before = self.path.read_bytes()
        with patch("nbclient.NotebookClient") as client:
            client.return_value.execute_cell.side_effect = lambda cell, *a, **kw: cell.update(execution_count=3)
            with self.assertRaisesRegex(ValueError, "cell 0 ran as 3, expected 1"):
                refresh._refresh(self.path, 10)
        self.assertEqual(self.path.read_bytes(), before)

    def test_failure(self):
        before = self.path.read_bytes()
        with patch.object(refresh, "_select", return_value=[self.path]), \
                patch.object(refresh, "_execute", side_effect=TimeoutError("timeout")):
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(refresh.main(["--run"]), 1)
        self.assertEqual(self.path.read_bytes(), before)

    def test_refresh_leaves_parslfest_outputs_intact(self):
        benchmark = self.root / refresh.PARSLFEST / "01_sequential.ipynb"
        saved_notebook = benchmark.parent / "output" / "01_sequential_output.ipynb"
        saved_log = saved_notebook.with_name("parallel_output_2.txt")
        saved_notebook.parent.mkdir(parents=True)
        original = self.path.read_bytes()
        benchmark.write_bytes(original)
        saved_notebook.write_bytes(original)
        saved_log.write_bytes(b"saved parallel benchmark\n")
        self._commit()
        for path in (self.path, benchmark, saved_notebook):
            path.write_bytes(original + b"\n")
        before = {path: path.read_bytes() for path in (benchmark, saved_notebook, saved_log)}

        def execute(path, raw, timeout):
            if path != self.path:
                saved_notebook.unlink(missing_ok=True)
                saved_log.unlink(missing_ok=True)
                raise subprocess.CalledProcessError(2, "make")
            return json.loads(raw)

        with patch.object(refresh, "_execute", side_effect=execute) as run:
            for args in ([], ["--changed", "--base", "HEAD"]):
                with self.subTest(args=args), redirect_stdout(StringIO()) as output:
                    self.assertEqual(refresh.main(["--run", "--jobs", "1", *args]), 0)
                    self.assertIn("Skipping ParslFest notebooks", output.getvalue())
                    self.assertIn("2 skipped", output.getvalue())
            self.assertEqual([call.args[0] for call in run.call_args_list], [self.path, self.path])
            run.reset_mock()
            for path in (benchmark, saved_notebook):
                target = path.relative_to(self.root).as_posix()
                with self.subTest(notebook=target):
                    with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as error:
                        refresh.main(["--run", "--notebook", target])
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn("benchmark Makefile", errors.getvalue())
                    with redirect_stdout(StringIO()) as output:
                        self.assertEqual(refresh.main(["--compare", "--notebook", target]), 0)
                        self.assertIn(f"`{path.name}`", output.getvalue())
            run.assert_not_called()
        self.assertEqual({path: path.read_bytes() for path in before}, before)

    @patch.object(refresh, "_cpu_budget", return_value=2)
    def test_parallel(self, _):
        other = self.path.with_name("other.ipynb")
        other.write_bytes(self.path.read_bytes())
        before = self.path.read_bytes()
        ready = Barrier(2, timeout=5)

        def execute(path, raw, timeout):
            ready.wait()
            if path == self.path:
                raise TimeoutError("timeout")
            result = json.loads(raw)
            result["cells"][0]["execution_count"] = 1
            return result

        with patch.object(refresh, "_select", return_value=[self.path, other]), \
                patch.object(refresh, "_execute", execute), redirect_stdout(StringIO()) as output, \
                redirect_stderr(StringIO()) as errors:
            self.assertEqual(refresh.main(["--run"]), 1)
        self.assertIn("2 notebook(s), 1 changed, 1 failed", output.getvalue())
        self.assertIn(f"{self.path.name}: timeout", errors.getvalue())
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(refresh._order_issues(json.loads(other.read_bytes())["cells"]))

    @patch.object(refresh, "_cpu_budget", return_value=2)
    def test_shared_jobs(self, _):
        demos = self.root / "demos"
        data = [demos / "portfolio" / name for name in ("data.ipynb", "plot.ipynb")]
        docker = [demos / "umbridge.ipynb", demos / "talk" / "beam.ipynb"]
        disabled = {p.relative_to(self.root).as_posix(): "Need Umbridge" for p in docker}
        with patch.object(refresh, "_select", return_value=docker + data), \
                patch.object(refresh, "load_json", return_value={"disabled": disabled}), \
                patch.object(refresh, "_refresh_group", return_value=(0, 0)) as run, \
                redirect_stdout(StringIO()) as output:
            self.assertEqual(refresh.main(["--run", "--jobs", "99"]), 0)
        self.assertIn("up to 2 notebook(s)", output.getvalue())
        self.assertEqual([call.args[0] for call in run.call_args_list], [data, docker])

    def test_jobs(self):
        for count, budget in [(None, 1), (1, 1), (2, 1), (16, 15)]:
            with patch.object(refresh.os, "process_cpu_count", return_value=count, create=True):
                self.assertEqual(refresh._cpu_budget(), budget)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            refresh.main(["--jobs", "0", "--run"])
        self.assertEqual(error.exception.code, 2)

    def test_concurrent_edit(self):
        def edit(path, raw, timeout):
            path.write_bytes(b"new edit")
            return dict(self.original, metadata={})

        with patch.object(refresh, "_execute", edit), self.assertRaisesRegex(RuntimeError, "changed"):
            refresh._refresh(self.path, 10)
        self.assertEqual(self.path.read_bytes(), b"new edit")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    @unittest.skipUnless(find_spec("nbclient") and find_spec("ipykernel"), "requires notebook stack")
    def test_refresh(self):
        import nbformat
        from jupyter_client import AsyncKernelManager

        bootstrap = (BOOTSTRAP_CELL_MARKER + "\ntry:\n import google.colab\nexcept ImportError:\n"
                     " IN_COLAB = False\nif IN_COLAB:\n !pip install -q qmcpy\n")
        cells = self.original["cells"]
        cells[0]["source"] = ["from qmcpy import Sobol\n", "s = Sobol(1, seed=7)\n", "print(2)"]
        cells.insert(0, dict(cells[0], source=bootstrap, execution_count=None, outputs=[]))
        cells.append(dict(cells[1], source=" "))
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": "For example, see [1].\n\n## References\n[1] Example."})
        self.path.write_text(json.dumps(self.original), encoding="utf-8")

        def run(cell, index, store_history):
            self.assertEqual(store_history, index == 1)
            self.assertEqual(cell.outputs, [])
            cell.execution_count = index
            if store_history:
                cell.outputs.extend(nbformat.v4.new_output("stream", name="stdout", text=s) for s in ("2", "\n"))

        spec = self.root / "python3"
        spec.mkdir()
        (spec / "kernel.json").write_text('{"argv":["other-python"],"display_name":"Other"}', encoding="utf-8")
        with patch("nbclient.NotebookClient") as client:
            manager = AsyncKernelManager()
            manager.kernel_spec_manager.kernel_dirs = [str(self.root)]
            client.return_value.create_kernel_manager.return_value = manager
            client.return_value.execute_cell.side_effect = run
            self.assertTrue(refresh._refresh(self.path, 10))
            self.assertEqual(manager.kernel_spec.argv[0], sys.executable)
            self.assertEqual(client.return_value.execute_cell.call_count, 2)
            self.assertEqual(client.return_value.setup_kernel.call_args.kwargs["env"]["OMP_NUM_THREADS"], "1")
        saved = json.loads(self.path.read_bytes())
        self.assertEqual([c["execution_count"] for c in saved["cells"] if c["cell_type"] == "code"], [None, 1, None])
        for i, (cell, original) in enumerate(zip(saved["cells"], cells)):
            self.assertEqual(cell["source"], original["source"])
            self.assertEqual(cell["metadata"], original["metadata"])
            self.assertEqual(list(refresh._text(cell)), ["2"] if i == 1 else [])
        self.assertEqual(saved["metadata"], self.original["metadata"])

    def test_streams(self):
        out = {"output_type": "stream", "name": "stdout", "text": "part"}
        err = dict(out, name="stderr", text="warning")
        plot = {"output_type": "display_data", "data": {}}
        outputs = [out.copy(), out, err, out, plot, out]
        self.assertEqual(list(refresh._join_streams(outputs)), [dict(out, text="partpart"), err, out, plot, out])

    @unittest.skipUnless(find_spec("PIL"), "requires Pillow")
    def test_plots(self):
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        def plot(color, level, second=None, duration=100):
            stream = BytesIO()
            meta = PngInfo()
            meta.add_text("Software", f"version {level}")
            options = dict(compress_level=level, pnginfo=meta)
            if second:
                options.update(save_all=True, append_images=[Image.new("RGB", (4, 4), second)], duration=duration)
            Image.new("RGB", (4, 4), color).save(stream, "PNG", **options)
            return {"data": {"image/png": b64encode(stream.getvalue()).decode()}}

        old, new = plot("red", 0), [plot("red", 9), plot("blue", 9)]
        self.assertNotEqual(old, new[0])
        refresh._reuse_plots([{}, old, old], new)
        self.assertEqual(new, [old, plot("blue", 9)])

        # Even if a previous refresh already saved the new encoding, prefer Git's.
        self._commit()
        cell = self.original["cells"][0]
        cell["outputs"] = [old, old, old]
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        cell["outputs"] = [plot("red", 9), plot("blue", 0), old]
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        new = [plot("red", 9), plot("blue", 9), plot("green", 9)]
        refresh._reuse_plots(cell["outputs"], new, refresh._indexed_plots(self.path)[0])
        self.assertEqual(new, [old, plot("blue", 0), plot("green", 9)])
        self.assertEqual(refresh._indexed_plots(self.path.with_name("untracked.ipynb")), {})

        animated = plot("red", 9, "blue")
        for previous, current in [(old, animated), (animated, old), (animated, plot("red", 9, "green")),
                                  (animated, plot("red", 9, "blue", 200))]:
            expected = current["data"]["image/png"]
            refresh._reuse_plots([previous], [current], [previous["data"]])
            self.assertEqual(current["data"]["image/png"], expected)
