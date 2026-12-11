import importlib.util
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Barrier, local
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("umbridge")

spec = importlib.util.spec_from_file_location(
    "argonne_http",
    Path(__file__).resolve().parents[1]
    / "demos/talk_paper_demos/Argonne_Talk_2023_May/umbridge_util.py",
)
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class TestArgonneHTTP(unittest.TestCase):
    def setUp(self):
        client.PooledHTTPModel._sessions = local()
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
        response._content = (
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
        response._content = b"Service unavailable"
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
