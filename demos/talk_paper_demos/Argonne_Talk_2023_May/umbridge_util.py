"""Docker and HTTP helpers for UM-Bridge demos."""

import os
import re
import shutil
import subprocess
import time
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local

import requests
import umbridge


_METADATA_TIMEOUT = 2


class DockerServer:
    """Manage one notebook's container across cell reruns."""

    def __init__(self):
        self.docker = shutil.which("docker") or os.path.expanduser("~/.docker/bin/docker")
        self.container_id = None
        self._remove_on_stop = False

    def stop(self):
        """Stop the tracked container, or remove it after a failed launch."""
        if not self.container_id:
            return
        action = ["rm", "--force", "--volumes"] if self._remove_on_stop else ["stop"]
        try:
            subprocess.run(
                [self.docker, *action, self.container_id], check=True, stdout=subprocess.DEVNULL
            )
        except subprocess.CalledProcessError as stop_error:
            # A container started with --rm can disappear before cleanup.
            try:
                containers = subprocess.check_output(
                    [self.docker, "container", "ls", "--all", "--quiet", "--no-trunc",
                     "--filter", f"id={self.container_id}"],
                    text=True,
                )
            except (OSError, subprocess.SubprocessError) as list_error:
                raise stop_error from list_error
            if containers.strip():
                raise
            self.container_id = None
            self._remove_on_stop = False
            return
        self.container_id = None
        self._remove_on_stop = False
        print("UM-Bridge container stopped.")

    def _stop_after_failure(self, failure: BaseException) -> None:
        """Preserve the startup failure if stopping the container also fails."""
        try:
            self.stop()
        except Exception as stop_error:
            raise failure from stop_error

    def start(self, image: str, port: int) -> "PooledHTTPModel":
        """Replace the container and connect to its forward model on a free local port."""
        self.stop()
        try:
            with TemporaryDirectory(prefix="qmcpy-umbridge-") as directory:
                cidfile = Path(directory) / "container.cid"
                try:
                    self.container_id = subprocess.check_output(
                        [
                            self.docker,
                            "run",
                            "--rm",
                            "-d",
                            "--cidfile",
                            str(cidfile),
                            "-p",
                            f"127.0.0.1::{port}",
                            image,
                        ],
                        text=True,
                    ).strip()
                except BaseException as failure:
                    # Docker records the ID before starting the container. Stdout
                    # may be lost if the kernel interrupts the detached launch.
                    try:
                        container_id = cidfile.read_text(encoding="ascii").strip()
                        if re.fullmatch(r"[0-9a-f]{64}", container_id):
                            self.container_id = container_id
                            self._remove_on_stop = True
                    except FileNotFoundError:
                        # The launch can fail before Docker records an ID.
                        pass
                    except (OSError, UnicodeError) as cid_error:
                        raise failure from cid_error
                    raise
            address = subprocess.check_output(
                [self.docker, "port", self.container_id, f"{port}/tcp"], text=True
            ).strip()
            remaining = 60
            while True:
                try:
                    return PooledHTTPModel(f"http://{address}", "forward")
                except (requests.ConnectionError, requests.Timeout):
                    remaining -= 1
                    if not remaining:
                        raise
                    time.sleep(1)
        except BaseException as failure:  # Includes kernel interrupts.
            self._stop_after_failure(failure)
            raise

    def start_beam(self, index: int):
        """Return the full beam model and the deflection model at the given index."""
        model = self.start("linusseelinger/benchmark-muq-beam-propagation:latest", 4243)
        try:
            single = deepcopy(model)
            single.output_index = index
            return model, single
        except BaseException as failure:
            self._stop_after_failure(failure)
            raise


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


# The demos only evaluate. The base model supplies the unsupported derivative methods.
class PooledHTTPModel(umbridge.Model):  # pylint: disable=abstract-method
    """Evaluate a model with bounded metadata requests and pooled sessions."""

    _sessions = local()
    output_index = None  # Beam demos can select one deflection from the first block.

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
        if self.output_index is not None:
            return [1]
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
        output = _read_result(response)["output"]
        return output if self.output_index is None else [[output[0][self.output_index]]]
