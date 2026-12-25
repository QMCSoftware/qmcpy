from typing import Tuple, Union
from ..util import MethodImplementationError, _univ_repr, ParameterError
from ..discrete_distribution.abstract_discrete_distribution import (
    AbstractDiscreteDistribution,
)
import numpy as np
from scipy import sparse


def _clip_unit_interval(u):
    """Clip unit-interval values away from endpoints for stable quantiles."""
    eps = np.finfo(float).eps
    return np.clip(u, eps, 1.0 - eps)


class AbstractTrueMeasure(object):
    """Abstract base class for QMCPy true measures.

    A true measure composes a transform (`self.transform`) on top of a
    sampler (an `AbstractDiscreteDistribution`, or another
    `AbstractTrueMeasure` for recursive composition), mapping unit-cube
    samples to samples from the target measure. Concrete measures (e.g.
    `Gaussian`, `Uniform`) set `self.domain`, `self.range`, and implement the
    transform/weight/moment logic this base class exposes.
    """

    domain: np.ndarray

    def __init__(self) -> None:
        prefix = "A concrete implementation of TrueMeasure must have "
        if not hasattr(self, "domain"):
            raise ParameterError(
                prefix
                + "self.domain, (d, 2) ndarray of domain lower bounds (first col) and upper bounds (second col)"
            )
        if not hasattr(self, "range"):
            raise ParameterError(
                prefix
                + "self.range, (d, 2) ndarray of range lower bounds (first col) and upper bounds (second col)"
            )
        if not hasattr(self, "parameters"):
            self.parameters = []

    @staticmethod
    def _read_only_array(value):
        """Return an owned, read only array containing ``value``."""
        array = np.array(value, copy=True)
        array.setflags(write=False)
        return array

    @staticmethod
    def _range_in_domain(transform_range, domain):
        """Return whether a transform range is contained within a domain."""
        try:
            transform_range = np.asarray(transform_range)
            domain = np.asarray(domain)
        except (TypeError, ValueError):
            return False

        if (
            transform_range.ndim != 2
            or domain.ndim != 2
            or transform_range.shape[1] != 2
            or domain.shape[1] != 2
            or transform_range.shape[0] == 0
            or domain.shape[0] == 0
        ):
            return False

        if not (
            np.issubdtype(transform_range.dtype, np.number)
            and np.issubdtype(domain.dtype, np.number)
            and np.isrealobj(transform_range)
            and np.isrealobj(domain)
            and transform_range.dtype != np.bool_
            and domain.dtype != np.bool_
        ):
            return False

        if np.isnan(transform_range).any() or np.isnan(domain).any():
            return False

        if np.any(transform_range[:, 0] > transform_range[:, 1]) or np.any(
            domain[:, 0] > domain[:, 1]
        ):
            return False

        try:
            transform_range, domain = np.broadcast_arrays(transform_range, domain)
        except ValueError:
            return False

        lower_bounds_valid = np.all(domain[:, 0] <= transform_range[:, 0])
        upper_bounds_valid = np.all(transform_range[:, 1] <= domain[:, 1])
        return bool(lower_bounds_valid and upper_bounds_valid)

    @staticmethod
    def _broadcast_box(bounds, dimension):
        """Broadcast interval/box bounds to shape ``(dimension, 2)``."""
        try:
            bounds = np.asarray(bounds, dtype=float)
            return np.array(np.broadcast_to(bounds, (dimension, 2)), copy=True)
        except (TypeError, ValueError):
            return None

    @property
    def effective_range(self):
        """Exact box reached by the full recursive transform, when certified.

        ``None`` means that an exact axis-aligned box is not available.  The
        local/standalone ``range`` metadata is intentionally unchanged.
        """
        input_range = (
            self.domain
            if self.transform is self
            else self.transform.effective_range
        )
        if input_range is None or not self._range_in_domain(
            input_range, self.domain
        ):
            return None
        result = self._map_effective_range(input_range)
        if result is None:
            return None
        result = np.asarray(result)
        if (
            not self._range_in_domain(result, result)
            or self._broadcast_box(result, self.d) is None
        ):
            return None
        return self._read_only_array(result)

    def _map_effective_range(self, input_range):
        """Map a certified input box to an exact output box, if supported."""
        return None

    def _set_moments(self, mean, variance, standard_deviation, covariance):
        self._mean = self._read_only_array(mean)
        self._variance = self._read_only_array(variance)
        self._standard_deviation = self._read_only_array(standard_deviation)
        if sparse.issparse(covariance):
            covariance.data.setflags(write=False)
            self._covariance = covariance
        else:
            self._covariance = self._read_only_array(covariance)

    @staticmethod
    def _read_only_view(value):
        """Return a view which cannot be made writeable while its base is
        read only.
        """
        view = value.view()
        view.setflags(write=False)
        return view

    def _scalar_if_univariate(self, value):
        """For univariate (``d == 1``) measures, return a Python ``float``
        scalar (via :func:`numpy.squeeze`); otherwise return a read only array
        view.
        """
        if getattr(self, "d", None) == 1:
            return float(np.squeeze(value))
        return self._read_only_view(value)

    # store mean, variance, standard deviation, and covariance as read only array.
    # For univariate measures the mean, variance, and standard deviation are
    # returned as Python float scalars rather than length-1 arrays.

    @property
    def mean(self):
        """Union[float, np.ndarray]: The measure's mean, set via `_set_moments`.
        A Python `float` for univariate (`d == 1`) measures, otherwise a
        read-only array.
        """
        return self._scalar_if_univariate(self._mean)

    @property
    def variance(self):
        """Union[float, np.ndarray]: The measure's variance, set via
        `_set_moments`. A Python `float` for univariate (`d == 1`) measures,
        otherwise a read-only array.
        """
        return self._scalar_if_univariate(self._variance)

    @property
    def standard_deviation(self):
        """Union[float, np.ndarray]: The measure's standard deviation, set
        via `_set_moments`. A Python `float` for univariate (`d == 1`)
        measures, otherwise a read-only array.
        """
        return self._scalar_if_univariate(self._standard_deviation)

    @property
    def covariance(self):
        """Union[np.ndarray, scipy.sparse.spmatrix]: The measure's
        covariance, set via `_set_moments`. Read-only; sparse covariances
        are returned as-is, dense ones as a read-only view.
        """
        covariance = self._covariance
        if sparse.issparse(covariance):
            return covariance
        return self._read_only_view(covariance)

    def _parse_sampler(self, sampler):
        self.sub_compatibility_error = False
        self._sub_compatibility_error_reason = None
        if isinstance(sampler, AbstractDiscreteDistribution):
            self.transform = self  # this is the initial transformation, \Psi_0
            self.d = sampler.d  # take the dimension from the discrete distribution
            self.discrete_distrib = sampler
            if sampler.mimics == "StdUniform":
                if not (self.domain == np.tile([0, 1], (self.d, 1))).all():
                    raise ParameterError(
                        "The True measure's transform should have unit-cube domain."
                    )
            else:
                raise ParameterError(
                    "The %s true measure does not support discrete distributions that mimic a %s."
                    % (type(self).__name__, sampler.mimics)
                )
        elif isinstance(sampler, AbstractTrueMeasure):
            if getattr(sampler, "_is_importance_sampling", False):
                raise ParameterError(
                    "ImportanceSampling cannot be used as a sampler for another TrueMeasure."
                )
            self.transform = sampler  # this is a composed transform, \Psi_j for j>0
            self.parameters += ["transform"]
            self.d = (
                sampler.d
            )  # take the dimension from the sub-sampler (composed transform)
            self.discrete_distrib = self.transform.discrete_distrib
            if self.transform.sub_compatibility_error:
                if self.transform._sub_compatibility_error_reason == "unknown":
                    raise ParameterError(
                        "The nested sub-transform effective range cannot be established for this composition."
                    )
                raise ParameterError(
                    "The nested sub-transform effective range must be contained within its transform domain."
                )
            transform_effective_range = self.transform.effective_range
            if transform_effective_range is None:
                self.sub_compatibility_error = True
                self._sub_compatibility_error_reason = "unknown"
            elif not self._range_in_domain(
                transform_effective_range, self.domain
            ):
                self.sub_compatibility_error = True
                self._sub_compatibility_error_reason = "outside"
        else:
            raise ParameterError(
                "sampler input should either be a AbstractDiscreteDistribution or AbstractTrueMeasure"
            )

    def __call__(self, n: Union[None, int] = None, n_min: Union[None, int] = None, n_max: Union[None, int] = None, return_weights: bool = False, warn: bool = True) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        r"""
        - If just `n` is supplied, generate samples from the sequence at indices 0,...,`n`-1.
        - If `n_min` and `n_max` are supplied, generate samples from the sequence at indices `n_min`,...,`n_max`-1.
        - If `n` and `n_min` are supplied, then generate samples from the sequence at indices `n`,...,`n_min`-1.

        Args:
            n (Union[None, int]): Number of points to generate.
            n_min (Union[None, int]): Starting index of sequence.
            n_max (Union[None, int]): Final index of sequence.
            return_weights (bool): If `True`, return `weights` as well
            warn (bool): If `False`, disable warnings when generating samples.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]: Samples from the
                sequence when `return_weights=False`, otherwise the pair
                `(samples, jacobian_weights)`.

                - If `replications` is `None` the samples are of size (`n_max`-`n_min`) $\times$ `dimension`
                - If `replications` is a positive int, they are of size `replications` $\times$ (`n_max`-`n_min`) $\times$ `dimension`
                - The jacobian weights, when returned, drop the trailing `dimension` axis
        """
        return self.gen_samples(
            n=n, n_min=n_min, n_max=n_max, return_weights=return_weights, warn=warn
        )

    def gen_samples(
        self, n=None, n_min=None, n_max=None, return_weights=False, warn=True
    ):
        r"""Generate samples from the measure. Called by `__call__`; see its
        docstring for the full `Args:`/`Returns:` description.
        """
        x = self.discrete_distrib(n=n, n_min=n_min, n_max=n_max, warn=warn)
        if not (isinstance(return_weights, bool)):
            raise AssertionError
        return self._jacobian_transform_r(x=x, return_weights=return_weights)

    def _jacobian_transform_r(self, x, return_weights):
        r"""Recursive Jacobian transform."""
        jac = None
        if self.sub_compatibility_error:
            if self._sub_compatibility_error_reason == "unknown":
                raise ParameterError(
                    "The sub-transform effective range cannot be established for this composition."
                )
            raise ParameterError(
                "The sub-transform effective range must be contained within the transform domain."
            )
        if self.transform == self:  # is \Psi_0
            if return_weights:
                t = self._transform(x)
                jac = 1 / self._weight(t)
            else:
                t = self._transform(x)
        else:  # is transform \Psi_j for j>0
            if return_weights:
                t_sub, jac_sub = self.transform._jacobian_transform_r(
                    x=x, return_weights=return_weights
                )
                t = self._transform(t_sub)
                jac = jac_sub / self._weight(t)  # |\Psi1/\lambda(\psi(x))
            else:
                t_sub = self.transform._jacobian_transform_r(
                    x=x, return_weights=return_weights
                )
                t = self._transform(t_sub)
        t = self._post_process(t)
        if return_weights:
            return t, jac
        else:
            return t

    def _transform(self, x):
        r"""Transformation from the standard uniform to the true measure
        distribution.
        """
        raise MethodImplementationError(
            self,
            "_transform. Use ImportanceSampling(target=..., proposal=...) for importance sampling.",
        )

    def _post_process(self, x: np.ndarray) -> np.ndarray:
        r"""Post process method for samples after drawing samples.
        """
        return x

    def _weight(self, x: np.ndarray) -> np.ndarray:
        r"""Non-negative weight function. This is often a PDF, but is not
        required to be e.g., Lebesgue weight is always 1, but is not a PDF.

        Args:
            x (np.ndarray): n x d  matrix of samples

        Returns:
            np.ndarray: length n vector of weights at locations of x
        """
        raise MethodImplementationError(
            self, "weight. Try a different true measure with a _weight method."
        )

    def spawn(self, s: int = 1, dimensions: Union[None, np.ndarray] = None) -> list:
        r"""Spawn new instances of the current true measure but with new seeds
        and dimensions. Used by multi-level QMC algorithms which require
        different seeds and dimensions on each level.

        Notes:
            Use `replications` instead of using `spawn` when possible, e.g.,
            when spawning copies which all have the same dimension.

        Args:
            s (int): Number of copies to spawn
            dimensions (Union[None, np.ndarray]): Length `s` array of dimensions for each
                copy. Defaults to the current dimension.

        Returns:
            list: True measure with new seeds and dimensions.
        """
        sampler = self.discrete_distrib if self.transform == self else self.transform
        sampler_spawns = sampler.spawn(s=s, dimensions=dimensions)
        spawned_true_measures = [None] * len(sampler_spawns)
        for i in range(s):
            spawned_true_measures[i] = self._spawn(
                sampler_spawns[i], sampler_spawns[i].d
            )
        return spawned_true_measures

    def _spawn(self, sampler, dimension):
        raise MethodImplementationError(self, "_spawn")

    def __repr__(self):
        return _univ_repr(self, "AbstractTrueMeasure", self.parameters)
