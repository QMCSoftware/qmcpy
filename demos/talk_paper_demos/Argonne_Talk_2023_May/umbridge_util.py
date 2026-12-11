"""HTTP connection reuse for the beam benchmark."""

from threading import local

import requests
import umbridge


class PooledHTTPModel(umbridge.HTTPModel):
    """Reuse an HTTP session in each evaluation thread."""

    _sessions = local()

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
        response = self._sessions.session.post(
            f"{self.url}/Evaluate",
            json={
                "name": self.name,
                "input": parameters,
                "config": {} if config is None else config,
            },
            timeout=60,
        )
        try:
            result = response.json()
        except ValueError:
            response.raise_for_status()
            raise
        error = result.get("error") if isinstance(result, dict) else None
        if isinstance(error, dict) and "type" in error and "message" in error:
            raise RuntimeError(f"{error['type']}: {error['message']}")
        response.raise_for_status()
        return result["output"]
