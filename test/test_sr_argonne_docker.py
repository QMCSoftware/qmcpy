import json
import subprocess
import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

# These tests run committed notebook cells in isolated namespaces.
# pylint: disable=exec-used


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "demos/talk_paper_demos/Argonne_Talk_2023_May/Argonne_2023_Talk_Figures.ipynb"
)


class TestArgonneDocker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

        def compile_cell(tag):
            [cell] = [
                cell
                for cell in notebook["cells"]
                if cell["cell_type"] == "code" and tag in cell["metadata"].get("tags", [])
            ]
            return compile("".join(cell["source"]), f"{NOTEBOOK} ({tag})", "exec")

        cls.setup_cell = compile_cell("beam-container-setup")
        cls.cleanup_cell = compile_cell("beam-container-cleanup")
        cls.parallel_archive_cell = compile_cell("beam-parallel-archive")

    def setUp(self):
        self.namespace = {"deepcopy": deepcopy}
        self.model = Mock()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "requests": SimpleNamespace(
                        ConnectionError=ConnectionError, Timeout=TimeoutError
                    ),
                    "umbridge_util": SimpleNamespace(PooledHTTPModel=self.model),
                },
            )
        )
        stack.enter_context(patch("shutil.which", return_value="docker"))
        self.sleep = stack.enter_context(patch("time.sleep"))
        self.docker_output = stack.enter_context(patch("subprocess.check_output"))
        self.docker_run = stack.enter_context(patch("subprocess.run"))
        self.docker_output.side_effect = ["owned-container\n", "127.0.0.1:56789\n"]

    def test_connects_on_assigned_port_and_cleans_up_only_owned_container(self):
        self.model.side_effect = [
            ConnectionError("starting"),
            TimeoutError("starting"),
            Mock(),
        ]
        exec(self.setup_cell, self.namespace)

        launch, port_lookup = self.docker_output.call_args_list
        self.assertEqual(launch.args[0][:2], ["docker", "run"])
        self.assertIn("--rm", launch.args[0])
        self.assertIn("127.0.0.1::4243", launch.args[0])
        self.assertNotIn("--name", launch.args[0])
        self.assertEqual(
            port_lookup,
            call(["docker", "port", "owned-container", "4243/tcp"], text=True),
        )
        self.assertEqual(
            self.model.call_args_list, [call("http://127.0.0.1:56789", "forward")] * 3
        )
        self.assertEqual(self.sleep.call_args_list, [call(1), call(1)])
        self.docker_run.assert_not_called()

        exec(self.cleanup_cell, self.namespace)
        exec(self.cleanup_cell, self.namespace)
        self.docker_run.assert_called_once_with(
            ["docker", "stop", "owned-container"], check=True
        )

    def test_rerun_replaces_only_the_container_created_by_this_kernel(self):
        self.docker_output.side_effect = [
            "first-container",
            "127.0.0.1:56789",
            "second-container",
            "127.0.0.1:56790",
        ]
        exec(self.setup_cell, self.namespace)
        exec(self.setup_cell, self.namespace)
        self.docker_run.assert_called_once_with(
            ["docker", "stop", "first-container"], check=True
        )

        exec(self.cleanup_cell, self.namespace)
        self.assertEqual(
            self.docker_run.call_args_list,
            [
                call(["docker", "stop", "first-container"], check=True),
                call(["docker", "stop", "second-container"], check=True),
            ],
        )

    def test_failed_launch_does_not_remove_any_container(self):
        self.docker_output.side_effect = subprocess.CalledProcessError(125, "docker run")
        with self.assertRaises(subprocess.CalledProcessError):
            exec(self.setup_cell, self.namespace)
        self.docker_run.assert_not_called()
        self.model.assert_not_called()

    def test_failed_port_lookup_removes_the_new_container(self):
        self.docker_output.side_effect = [
            "owned-container",
            subprocess.CalledProcessError(1, "docker port"),
        ]
        with self.assertRaises(subprocess.CalledProcessError):
            exec(self.setup_cell, self.namespace)
        self.docker_run.assert_called_once_with(
            ["docker", "stop", "owned-container"], check=True
        )
        self.model.assert_not_called()

    def test_exhausted_startup_timeouts_remove_the_new_container(self):
        self.model.side_effect = TimeoutError("server unavailable")
        with self.assertRaisesRegex(TimeoutError, "server unavailable"):
            exec(self.setup_cell, self.namespace)
        self.assertEqual(self.model.call_count, 30)
        self.assertEqual(self.sleep.call_count, 29)
        self.docker_run.assert_called_once_with(
            ["docker", "stop", "owned-container"], check=True
        )

    def test_parallel_archive_cell_reports_its_own_tip(self):
        with np.load(NOTEBOOK.parent / "ld_parallel.npz", allow_pickle=False) as archive:
            expected_tip = archive.get("best_solution")[-1]

        plt = Mock()
        plt.subplots.return_value = Mock(), [Mock(), Mock()]
        output = StringIO()
        with redirect_stdout(output):
            exec(
                self.parallel_archive_cell,
                {"figpath": f"{NOTEBOOK.parent}/", "np": np, "plt": plt},
            )
        self.assertEqual(float(output.getvalue()), expected_tip)
