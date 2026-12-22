import json
import subprocess
import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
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
        self.namespace = {}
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
                    "umbridge": SimpleNamespace(Model=object),
                },
            )
        )
        stack.enter_context(patch("shutil.which", return_value="docker"))
        # Load the real Docker helper with a stub client, even in test_core.
        stack.enter_context(patch.object(sys, "path", [str(NOTEBOOK.parent), *sys.path]))
        sys.modules.pop("umbridge_util", None)
        import umbridge_util

        umbridge_util.PooledHTTPModel = self.model
        sys.modules["talk_paper_demos.Argonne_Talk_2023_May.umbridge_util"] = umbridge_util
        self.server = umbridge_util.DockerServer()
        self.sleep = stack.enter_context(patch("time.sleep"))
        self.docker_output = stack.enter_context(patch("subprocess.check_output"))
        self.docker_run = stack.enter_context(patch("subprocess.run"))
        self.docker_output.side_effect = ["owned-container\n", "127.0.0.1:56789\n"]

    def test_connects_on_assigned_port_and_cleans_up_only_owned_container(self):
        self.model.side_effect = [
            ConnectionError("starting"),
            TimeoutError("starting"),
            Mock(output_index=None),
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
        self.assertIsNot(self.namespace["model"], self.namespace["modeli"])
        self.assertIsNone(getattr(self.namespace["model"], "output_index", None))
        self.assertEqual(getattr(self.namespace["modeli"], "output_index", None), -1)
        self.docker_run.assert_not_called()

        exec(self.cleanup_cell, self.namespace)
        exec(self.cleanup_cell, self.namespace)
        self.docker_run.assert_called_once_with(
            ["docker", "stop", "owned-container"], check=True, stdout=subprocess.DEVNULL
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
            ["docker", "stop", "first-container"], check=True, stdout=subprocess.DEVNULL
        )

        exec(self.cleanup_cell, self.namespace)
        self.assertEqual(
            self.docker_run.call_args_list,
            [
                call(["docker", "stop", "first-container"], check=True, stdout=subprocess.DEVNULL),
                call(["docker", "stop", "second-container"], check=True, stdout=subprocess.DEVNULL),
            ],
        )

    def test_failed_launch_does_not_remove_any_container(self):
        self.docker_output.side_effect = subprocess.CalledProcessError(125, "docker run")
        with self.assertRaises(subprocess.CalledProcessError):
            exec(self.setup_cell, self.namespace)
        self.docker_run.assert_not_called()
        self.model.assert_not_called()

    def test_interrupted_launch_recovers_only_a_complete_container_id(self):
        container_id = "a" * 64
        interruption = KeyboardInterrupt()
        cidfiles = []

        for recorded_id in ("", container_id[:12], container_id):
            with self.subTest(recorded_id=recorded_id):
                self.docker_run.reset_mock()

                def interrupt_launch(command, *, text):
                    self.assertEqual(command[:2], ["docker", "run"])
                    self.assertTrue(text)
                    cidfile = Path(command[command.index("--cidfile") + 1])
                    self.assertFalse(cidfile.exists())
                    cidfiles.append(cidfile)
                    cidfile.write_text(recorded_id, encoding="ascii")
                    raise interruption

                self.docker_output.side_effect = interrupt_launch
                with self.assertRaises(KeyboardInterrupt) as error:
                    self.server.start("image", 4243)
                self.assertIs(error.exception, interruption)
                self.assertIsNone(self.server.container_id)
                self.assertFalse(cidfiles[-1].parent.exists())
                if recorded_id == container_id:
                    self.docker_run.assert_called_once_with(
                        ["docker", "rm", "--force", "--volumes", container_id],
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                else:
                    self.docker_run.assert_not_called()

        self.assertEqual(len(set(cidfiles)), 3)
        self.model.assert_not_called()

    def test_interrupted_cidfile_directory_cleanup_stops_container_before_rerun(self):
        container_id = "a" * 64
        interruption = KeyboardInterrupt()

        class InterruptedDirectory(TemporaryDirectory):
            def __exit__(self, *args):
                super().__exit__(*args)
                raise interruption

        def launch(command, *, text):
            self.assertEqual(command[:2], ["docker", "run"])
            self.assertTrue(text)
            cidfile = Path(command[command.index("--cidfile") + 1])
            cidfile.write_text(container_id, encoding="ascii")
            return container_id + "\n"

        self.docker_output.side_effect = launch
        with patch("umbridge_util.TemporaryDirectory", InterruptedDirectory):
            with self.assertRaises(KeyboardInterrupt) as error:
                exec(self.setup_cell, self.namespace)
        self.assertIs(error.exception, interruption)
        self.docker_run.assert_called_once_with(
            ["docker", "stop", container_id], check=True, stdout=subprocess.DEVNULL
        )
        self.assertIsNone(self.namespace["beam_server"].container_id)
        self.model.assert_not_called()

        self.docker_output.side_effect = ["replacement", "127.0.0.1:5002"]
        exec(self.setup_cell, self.namespace)
        self.docker_run.assert_called_once()
        self.model.assert_called_once_with("http://127.0.0.1:5002", "forward")
        self.assertEqual(self.namespace["beam_server"].container_id, "replacement")

    def test_interrupted_launch_preserves_id_when_removal_fails(self):
        container_id = "b" * 64
        interruption = KeyboardInterrupt()
        remove_error = subprocess.CalledProcessError(1, "docker rm")

        def interrupt_launch(command, *, text):
            if "--cidfile" in command:
                cidfile = Path(command[command.index("--cidfile") + 1])
                cidfile.write_text(container_id, encoding="ascii")
                raise interruption
            if command[:3] == ["docker", "container", "ls"]:
                return container_id + "\n"
            raise AssertionError(command)

        self.docker_output.side_effect = interrupt_launch
        self.docker_run.side_effect = [remove_error, None]
        with self.assertRaises(KeyboardInterrupt) as error:
            self.server.start("image", 4243)
        self.assertIs(error.exception, interruption)
        self.assertIs(error.exception.__cause__, remove_error)
        self.assertEqual(self.server.container_id, container_id)
        self.assertTrue(self.server._remove_on_stop)

        self.docker_output.side_effect = ["replacement", "127.0.0.1:5002"]
        self.server.start("image", 4243)
        self.assertEqual(
            self.docker_run.call_args_list,
            [call(
                ["docker", "rm", "--force", "--volumes", container_id],
                check=True,
                stdout=subprocess.DEVNULL,
            )] * 2,
        )
        self.model.assert_called_once_with("http://127.0.0.1:5002", "forward")
        self.assertEqual(self.server.container_id, "replacement")

    def test_failed_port_lookup_removes_the_new_container(self):
        self.docker_output.side_effect = [
            "owned-container",
            subprocess.CalledProcessError(1, "docker port"),
        ]
        with self.assertRaises(subprocess.CalledProcessError):
            exec(self.setup_cell, self.namespace)
        self.docker_run.assert_called_once_with(
            ["docker", "stop", "owned-container"], check=True, stdout=subprocess.DEVNULL
        )
        self.model.assert_not_called()

    def test_exhausted_startup_timeouts_remove_the_new_container(self):
        self.model.side_effect = TimeoutError("server unavailable")
        with self.assertRaisesRegex(TimeoutError, "server unavailable"):
            exec(self.setup_cell, self.namespace)
        self.assertEqual(self.model.call_count, 60)
        self.assertEqual(self.sleep.call_count, 59)
        self.docker_run.assert_called_once_with(
            ["docker", "stop", "owned-container"], check=True, stdout=subprocess.DEVNULL
        )

    def test_server_startup_failure(self):
        for error in (TimeoutError(), RuntimeError(), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                self.docker_output.side_effect = ["owned", "127.0.0.1:5001"]
                self.docker_run.reset_mock()
                self.model.side_effect = error
                with self.assertRaises(type(error)):
                    self.server.start("image", 4243)
                self.assertIsNone(self.server.container_id)
                self.server.stop()
                self.docker_run.assert_called_once_with(
                    ["docker", "stop", "owned"], check=True, stdout=subprocess.DEVNULL
                )
        self.assertEqual(self.sleep.call_count, 59)

    def test_stop_failure(self):
        stop_failure = subprocess.CalledProcessError(1, "docker stop")
        list_failure = subprocess.CalledProcessError(1, "docker container ls")
        self.docker_run.side_effect = stop_failure
        for listing in ("owned\n", list_failure):
            with self.subTest(listing=listing):
                self.server.container_id = "owned"
                self.docker_output.reset_mock()
                self.docker_output.side_effect = [listing]
                output = StringIO()
                with redirect_stdout(output), self.assertRaises(subprocess.CalledProcessError) as error:
                    self.server.stop()
                self.assertIs(error.exception, stop_failure)
                self.docker_output.assert_called_once_with(
                    ["docker", "container", "ls", "--all", "--quiet", "--no-trunc", "--filter", "id=owned"],
                    text=True,
                )
                self.assertEqual(output.getvalue(), "")
                self.assertEqual(self.server.container_id, "owned")

    def test_startup_error_survives_failed_cleanup(self):
        startup_failure = subprocess.CalledProcessError(1, "docker port")
        cleanup_failure = subprocess.CalledProcessError(1, "docker stop")
        self.docker_output.side_effect = ["owned", startup_failure, "owned\n"]
        self.docker_run.side_effect = cleanup_failure
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.server.start("image", 4243)
        self.assertIs(error.exception, startup_failure)
        self.assertIs(error.exception.__cause__, cleanup_failure)
        self.assertEqual(self.server.container_id, "owned")

    def test_setup_cells_relaunch_after_auto_removal(self):
        failure = subprocess.CalledProcessError(1, "docker port")
        already_removed = subprocess.CalledProcessError(1, "docker stop", stderr="No such container")
        stops = [
            call(["docker", "stop", cid], check=True, stdout=subprocess.DEVNULL)
            for cid in ("bad", "a", "b")
        ]
        for name, port in (
            ("Argonne_2023_Talk_Figures", 4243),
            ("umbridge", 4243),
            ("MCQMC2022_Article_Figures", 4243),
            ("Purdue_Talk_Figures", 4243),
            ("prob_failure_gp_ci", 4242),
        ):
            with self.subTest(name=name):
                path = next(NOTEBOOK.parents[2].rglob(name + ".ipynb"))
                cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
                code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
                [setup] = [s for s in code if "import DockerServer" in s]
                [cleanup] = [s for s in code if s.strip().endswith("_server.stop()")]
                ns = {}
                self.docker_run.reset_mock()
                self.docker_run.side_effect = [already_removed, None, None]
                self.docker_output.side_effect = [
                    "bad", failure, "", "a", "127.0.0.1:5001", "b", "127.0.0.1:5002"
                ]
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    exec(setup, ns)
                self.assertIs(error.exception, failure)
                self.assertEqual(self.docker_run.call_args_list, stops[:1])
                self.docker_output.assert_called_with(
                    ["docker", "container", "ls", "--all", "--quiet", "--no-trunc", "--filter", "id=bad"],
                    text=True,
                )
                exec(setup, ns)
                exec(setup, ns)
                self.docker_output.assert_called_with(
                    ["docker", "port", "b", f"{port}/tcp"], text=True
                )
                self.model.assert_called_with("http://127.0.0.1:5002", "forward")
                self.assertEqual(self.docker_run.call_args_list, stops[:2])
                with redirect_stdout(StringIO()) as output:
                    exec(cleanup, ns)
                    exec(cleanup, ns)
                self.assertEqual(output.getvalue(), "UM-Bridge container stopped.\n")
                self.assertEqual(self.docker_run.call_args_list, stops)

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
