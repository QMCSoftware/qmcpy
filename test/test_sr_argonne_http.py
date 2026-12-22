import importlib.util
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from threading import Barrier, local
from unittest.mock import MagicMock, call, patch

import pytest

pytest.importorskip("umbridge")

spec = importlib.util.spec_from_file_location(
    "argonne_http",
    Path(__file__).resolve().parents[1]
    / "demos/talk_paper_demos/Argonne_Talk_2023_May/umbridge_util.py",
)
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class TestArgonneHTTPMetadata(unittest.TestCase):
    @patch.object(client.requests, "post")
    @patch.object(client.requests, "get")
    def test_bounded_metadata_requests(self, get, post):
        get.return_value.json.return_value = {
            "protocolVersion": 1.0,
            "models": ["forward"],
        }
        post.return_value.json.side_effect = [
            {"support": {"Evaluate": True}},
            {"inputSizes": [3]},
            {"outputSizes": [31]},
        ]
        url = "http://localhost:4243"
        model = client.PooledHTTPModel(url, "forward")
        self.assertTrue(model.supports_evaluate())
        self.assertEqual(model.get_input_sizes({"d": 3}), [3])
        self.assertEqual(model.get_output_sizes(), [31])

        get.assert_called_once_with(f"{url}/Info", timeout=2)
        self.assertEqual(
            post.call_args_list,
            [
                call(f"{url}/ModelInfo", json={"name": "forward"}, timeout=2),
                call(
                    f"{url}/InputSizes",
                    json={"name": "forward", "config": {"d": 3}},
                    timeout=2,
                ),
                call(
                    f"{url}/OutputSizes",
                    json={"name": "forward", "config": {}},
                    timeout=2,
                ),
            ],
        )

    @patch.object(client.requests, "post")
    @patch.object(client.requests, "get")
    def test_startup_read_timeout_propagates(self, get, post):
        get.return_value.json.return_value = {
            "protocolVersion": 1.0,
            "models": ["forward"],
        }
        post.side_effect = client.requests.exceptions.ReadTimeout("still starting")
        with self.assertRaisesRegex(client.requests.Timeout, "still starting"):
            client.PooledHTTPModel("http://localhost:4243", "forward")


class TestArgonneHTTP(unittest.TestCase):
    def setUp(self):
        sessions = patch.object(client.PooledHTTPModel, "_sessions", local())
        sessions.start()
        self.addCleanup(sessions.stop)
        self.model = object.__new__(client.PooledHTTPModel)
        self.model.url = "http://localhost:4243"
        self.model.name = "forward"
        self.model.supports_evaluate = lambda: True
        patcher = patch.object(client.requests, "Session")
        self.factory = patcher.start()
        self.addCleanup(patcher.stop)
        self.factory.return_value.post.return_value.json.return_value = {
            "output": [[1.0]]
        }

    def test_reuse(self):
        for _ in range(2):
            self.assertEqual(self.model([[1.1]], {"d": 1}), [[1.0]])
        self.factory.assert_called_once_with()
        self.assertEqual(self.factory.return_value.post.call_count, 2)
        self.factory.return_value.post.assert_called_with(
            "http://localhost:4243/Evaluate",
            json={"name": "forward", "input": [[1.1]], "config": {"d": 1}},
            timeout=60,
        )

    @patch.dict(client.os.environ, QMCPY_BEAM_CLOSE="1")
    def test_connection_close(self):
        self.factory.return_value.headers = {}
        self.model([[1.1]])
        self.assertEqual(self.factory.return_value.headers["Connection"], "close")

    def test_threads(self):
        sessions = []
        barrier = Barrier(2)

        def make_session():
            session = MagicMock()
            session.post.return_value.json.return_value = {"output": [[1.0]]}
            sessions.append(session)
            return session

        def evaluate(_):
            barrier.wait(timeout=5)
            return [self.model([[1.1]]) for _ in range(2)]

        self.factory.side_effect = make_session
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(evaluate, range(2)))
        self.assertEqual(results, [[[[1.0]], [[1.0]]]] * 2)
        self.assertEqual(len(sessions), 2)
        self.assertTrue(all(session.post.call_count == 2 for session in sessions))

    def test_copy(self):
        self.model([[1.1]])
        self.assertEqual(deepcopy(self.model)([[1.1]]), [[1.0]])
        self.factory.assert_called_once_with()

    def test_model_error(self):
        response = client.requests.Response()
        response.url = f"{self.model.url}/Evaluate"
        response.status_code = 400
        response.raw = BytesIO(
            b'{"error": {"type": "InvalidInput", "message": "Expected 3 parameters"}}'
        )
        self.factory.return_value.post.return_value = response
        with self.assertRaisesRegex(
            RuntimeError, "InvalidInput: Expected 3 parameters"
        ):
            self.model([[1.1]])

    def test_http_error_without_model_error(self):
        response = client.requests.Response()
        response.url = f"{self.model.url}/Evaluate"
        response.status_code = 503
        response.raw = BytesIO(b"Service unavailable")
        self.factory.return_value.post.return_value = response
        with self.assertRaises(client.requests.HTTPError) as error:
            self.model([[1.1]])
        self.assertEqual(error.exception.response.status_code, 503)

    def test_invalid(self):
        for parameters in (None, [1.1]):
            with self.assertRaises(ValueError):
                self.model(parameters)
        self.model.supports_evaluate = lambda: False
        with self.assertRaisesRegex(RuntimeError, "not supported"):
            self.model([[1.1]])
        self.factory.assert_not_called()
