"""HTTP connection reuse for the beam benchmark."""

import os
from threading import local

import requests
import umbridge


_METADATA_TIMEOUT = 2


def _read_result(response):
    try:
        result = response.json()
    except ValueError:
        response.raise_for_status()
        raise
    error = result.get("error") if isinstance(result, dict) else None
    if isinstance(error, dict) and "type" in error and "message" in error:
        raise RuntimeError(f"{error['type']}: {error['message']}")
    response.raise_for_status()
    return result


# The beam client only evaluates. The base model supplies the unsupported derivative methods.
class PooledHTTPModel(umbridge.Model):  # pylint: disable=abstract-method
    """Evaluate a beam model with bounded metadata requests and pooled sessions."""

    _sessions = local()

    def __init__(self, url, name):
        """Discover the model and its evaluation capability.

        Args:
            url (str): UM-Bridge server URL.
            name (str): Model name on the server.
        """
        super().__init__(name)
        self.url = url
        info = _read_result(requests.get(f"{url}/Info", timeout=_METADATA_TIMEOUT))
        if info["protocolVersion"] != 1.0:
            raise RuntimeError("Model has unsupported UM-Bridge protocol version")
        if name not in info["models"]:
            raise RuntimeError(f"Model {name!r} was not found in {info['models']}")
        support = self._request_metadata("ModelInfo")["support"]
        self._supports_evaluate = support.get("Evaluate", False)

    def _request_metadata(self, endpoint, **payload):
        response = requests.post(
            f"{self.url}/{endpoint}",
            json={"name": self.name, **payload},
            timeout=_METADATA_TIMEOUT,
        )
        return _read_result(response)

    def supports_evaluate(self):
        """Return whether the server reports support for evaluation."""
        return self._supports_evaluate

    def get_input_sizes(self, config=None):
        """Read the lengths of the model's input blocks.

        Args:
            config (dict or None): Model configuration.

        Returns:
            list[int]: Length of each input block.
        """
        return self._request_metadata(
            "InputSizes", config={} if config is None else config
        )["inputSizes"]

    def get_output_sizes(self, config=None):
        """Read the lengths of the model's output blocks.

        Args:
            config (dict or None): Model configuration.

        Returns:
            list[int]: Length of each output block.
        """
        return self._request_metadata(
            "OutputSizes", config={} if config is None else config
        )["outputSizes"]

    def __call__(self, parameters, config=None):
        """Evaluate the model without opening a connection for every sample.

        Args:
            parameters (list[list[float]]): Model input blocks.
            config (dict or None): Model configuration.

        Returns:
            list[list[float]]: Model output blocks.

        Raises:
            ValueError: The parameters are not a list of lists.
            RuntimeError: Evaluation is unsupported or the model reports an error.
            requests.HTTPError: The server returns an unsuccessful HTTP status
                without a model error.
        """
        if not self.supports_evaluate():
            raise RuntimeError("Evaluation not supported by model!")
        if not isinstance(parameters, list) or not all(
            isinstance(block, list) for block in parameters
        ):
            raise ValueError("Parameters must be a list of lists!")
        if not hasattr(self._sessions, "session"):
            self._sessions.session = requests.Session()
            # Some Docker Desktop setups delay responses on persistent connections.
            if os.environ.get("QMCPY_BEAM_CLOSE") == "1":
                self._sessions.session.headers["Connection"] = "close"
        response = self._sessions.session.post(
            f"{self.url}/Evaluate",
            json={
                "name": self.name,
                "input": parameters,
                "config": {} if config is None else config,
            },
            timeout=60,
        )
        return _read_result(response)["output"]
