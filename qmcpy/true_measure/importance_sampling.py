from typing import Union

import numpy as np

from .abstract_true_measure import AbstractTrueMeasure
from .geometric_brownian_motion import GeometricBrownianMotion
from .lebesgue import Lebesgue
from ..util import DimensionError, ParameterError


class ImportanceSampling(AbstractTrueMeasure):
    r"""
    Explicit importance sampling with a target measure and proposal measure.

    The ``target`` defines the weight in the desired integral, while the
    ``proposal`` generates the samples. The target support must be contained
    in the proposal's certified ``effective_range``.

    ``ImportanceSampling`` is terminal: it cannot be used as the sampler for
    an ordinary ``TrueMeasure``, or nested as the target or proposal of another
    ``ImportanceSampling`` object. Calling ``gen_samples(return_weights=True)``
    returns proposal samples and their importance weights, not merely proposal
    Jacobian weights. GBM importance weights require finite, positive proposal
    prices and numerically nonsingular log-price covariances.

    For standalone built-in GBMs with unit-uniform inputs, the density ratio
    is evaluated in log space. The final weight must still be representable
    as a finite positive float64 value. Positive subnormal weights are
    supported. If any weight rounds to zero or is nonfinite, the entire call
    raises `ParameterError`. For other measures, a zero target density can
    legitimately give a zero weight.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import DigitalNetB2, ImportanceSampling, Uniform
        >>> proposal = Uniform(DigitalNetB2(1,seed=7))
        >>> target = Uniform(
        ...     proposal.discrete_distrib,
        ...     lower_bound=0.25,
        ...     upper_bound=0.75,
        ... )
        >>> importance_sampling = ImportanceSampling(
        ...     target=target,
        ...     proposal=proposal,
        ... )
        >>> samples, weights = importance_sampling.gen_samples(
        ...     4,
        ...     return_weights=True,
        ... )
        >>> samples
        array([[0.36792768],
               [0.80988935],
               [0.10181667],
               [0.54475037]])
        >>> weights
        array([2., 0., 0., 2.])
        >>> samples.shape, weights.shape
        ((4, 1), (4,))
        >>> bool(np.isfinite(samples).all() and np.isfinite(weights).all())
        True

        These are proposal samples; importance weights are zero outside the
        target interval. With independent replications:

        >>> proposal_rep = Uniform(DigitalNetB2(1, seed=7, replications=2))
        >>> target_rep = Uniform(
        ...     proposal_rep.discrete_distrib, lower_bound=0.25, upper_bound=0.75,
        ... )
        >>> importance_sampling_rep = ImportanceSampling(target_rep, proposal_rep)
        >>> samples_rep, weights_rep = importance_sampling_rep.gen_samples(
        ...     4, return_weights=True,
        ... )
        >>> samples_rep
        array([[[0.72162356],
                [0.16345554],
                [0.98676255],
                [0.42956655]],
        <BLANKLINE>
               [[0.914955  ],
                [0.42964856],
                [0.55876342],
                [0.03436384]]])
        >>> weights_rep
        array([[2., 0., 0., 2.],
               [0., 2., 2., 0.]])
    """

    _is_importance_sampling = True

    def __init__(self, target: AbstractTrueMeasure, proposal: AbstractTrueMeasure) -> None:
        r"""Initialize importance sampling from a target measure and a proposal measure.

        Args:
            target (AbstractTrueMeasure): Measure whose weight defines the target integral.
            proposal (AbstractTrueMeasure): Measure used to generate samples.

        Raises:
            ParameterError: If `target` or `proposal` is not an `AbstractTrueMeasure`, if either is itself an `ImportanceSampling` object, if an exact support cannot be certified, or if the target support is not contained within the proposal support.
            DimensionError: If `target` and `proposal` have different dimensions.
        """
        if not isinstance(target, AbstractTrueMeasure):
            raise ParameterError("target must be an AbstractTrueMeasure instance")
        if not isinstance(proposal, AbstractTrueMeasure):
            raise ParameterError("proposal must be an AbstractTrueMeasure instance")
        if getattr(target, "_is_importance_sampling", False):
            raise ParameterError(
                "ImportanceSampling cannot be the target of another ImportanceSampling."
            )
        if getattr(proposal, "_is_importance_sampling", False):
            raise ParameterError(
                "ImportanceSampling cannot be the proposal of another ImportanceSampling."
            )
        if target.d != proposal.d:
            raise DimensionError("target and proposal must have matching dimensions")
        proposal_effective_range = proposal.effective_range
        if proposal_effective_range is None:
            raise ParameterError(
                "proposal effective range must be exactly certified for importance sampling"
            )
        if isinstance(target, Lebesgue):
            target_support = target.effective_range
        elif target.transform is not target:
            raise ParameterError(
                "ordinary composed targets are not supported for importance sampling"
            )
        else:
            target_support = target.effective_range
        if target_support is None:
            raise ParameterError(
                "target support must be exactly certified for importance sampling"
            )
        if not self._range_in_domain(
            target_support, proposal_effective_range
        ):
            raise ParameterError(
                "target support must be contained within proposal effective range for importance sampling"
            )

        self.parameters = ["target", "proposal"]
        self.target = target
        self.proposal = proposal
        self.d = proposal.d
        self.discrete_distrib = proposal.discrete_distrib
        self.transform = self
        self.sub_compatibility_error = False
        self._sub_compatibility_error_reason = None
        self.domain = proposal.domain
        self.range = proposal.range
        super(ImportanceSampling, self).__init__()

    def _importance_sampling_transform_r(self, x):
        """Return proposal samples and their importance weights."""
        if x.ndim < 1 or x.shape[-1] != self.d:
            raise DimensionError(
                "importance-sampling inputs must have shape (*batch_shape, d)"
            )
        batch_shape = x.shape[:-1]
        if (
            type(self.target) is GeometricBrownianMotion
            and type(self.proposal) is GeometricBrownianMotion
            and self.target.transform is self.target
            and self.proposal.transform is self.proposal
            and self.discrete_distrib.mimics == "StdUniform"
        ):
            # For a standalone proposal with unit-uniform inputs, the
            # Jacobian is the reciprocal of its density. Form the ratio in
            # log space without materializing either factor.
            price_error = "GBM importance sampling requires finite, positive proposal prices"
            try:
                proposal_samples = self.proposal._jacobian_transform_r(
                    x, return_weights=False
                )
            except FloatingPointError as error:
                raise ParameterError(price_error) from error
            if proposal_samples.shape != x.shape:
                raise AssertionError
            if not (np.isfinite(proposal_samples) & (proposal_samples > 0)).all():
                raise ParameterError(price_error)
            density_error = "GBM importance sampling requires finite log densities at proposal prices"
            try:
                log_target = self.target._log_weight(proposal_samples)
                log_proposal = self.proposal._log_weight(proposal_samples)
            except FloatingPointError as error:
                raise ParameterError(density_error) from error
            if log_target.shape != batch_shape or log_proposal.shape != batch_shape:
                raise AssertionError
            if not (np.isfinite(log_target) & np.isfinite(log_proposal)).all():
                raise ParameterError(density_error)
            weight_error = (
                "GBM importance weight is outside the positive float64 range. "
                "Try a proposal with better overlap with the target."
            )
            # Inspect the actual result so positive subnormal weights survive
            # under strict NumPy settings.
            with np.errstate(over="ignore", under="ignore"):
                log_ratio = log_target - log_proposal
                if not np.isfinite(log_ratio).all():
                    raise ParameterError(weight_error)
                importance_weights = np.exp(log_ratio)
            if importance_weights.shape != batch_shape:
                raise AssertionError
            if not (np.isfinite(importance_weights) & (importance_weights > 0)).all():
                raise ParameterError(weight_error)
            return proposal_samples, importance_weights

        pdf = self.discrete_distrib.pdf(x)
        if not (pdf.shape == batch_shape):
            raise AssertionError
        proposal_samples, proposal_jacobians = (
            self.proposal._jacobian_transform_r(
                x,
                return_weights=True,
            )
        )
        if not (proposal_samples.shape == x.shape):
            raise AssertionError
        if not (proposal_jacobians.shape == batch_shape):
            raise AssertionError
        target_weights = self.target._weight(proposal_samples)
        if not (target_weights.shape == batch_shape):
            raise AssertionError
        importance_weights = target_weights * proposal_jacobians / pdf
        if not (importance_weights.shape == batch_shape):
            raise AssertionError
        return proposal_samples, importance_weights

    def _jacobian_transform_r(self, x, return_weights):
        return self.proposal._jacobian_transform_r(
            x=x,
            return_weights=return_weights,
        )

    def gen_samples(
        self,
        n: Union[None, int] = None,
        n_min: Union[None, int] = None,
        n_max: Union[None, int] = None,
        return_weights: bool = False,
        warn: bool = True,
    ):
        r"""
        Generate proposal samples, optionally with importance weights.

        Args:
            n (Union[None, int]): Number of points to generate.
            n_min (Union[None, int]): Starting index of the sequence.
            n_max (Union[None, int]): Final index of the sequence.
            return_weights (bool): If `True`, return the importance weights with the proposal samples. Defaults to `False`.
            warn (bool): If `False`, disable warnings when generating samples.

        Returns:
            samples (np.ndarray): Samples generated through the proposal measure.
            importance_weights (np.ndarray): Returned only when `return_weights=True`.

        Raises:
            ParameterError: If GBM weights are requested and proposal prices or
                log densities are not representable, a log-price covariance
                is numerically singular, or any final GBM importance weight
                is nonfinite or rounds to zero. One unrepresentable value
                fails the entire weighted call.
        """
        x = self.discrete_distrib(n=n, n_min=n_min, n_max=n_max, warn=warn)
        if not (isinstance(return_weights, bool)):
            raise AssertionError
        if return_weights:
            return self._importance_sampling_transform_r(x)
        return self.proposal._jacobian_transform_r(
            x=x,
            return_weights=False,
        )

    def spawn(self, s: int = 1, dimensions: Union[None, np.ndarray] = None) -> list:
        r"""Spawn new `ImportanceSampling` instances with new seeds and dimensions.

        Args:
            s (int): Number of copies to spawn.
            dimensions (Union[None, np.ndarray]): Length `s` array of dimensions for each
                copy. Defaults to the current dimension.

        Returns:
            list: `ImportanceSampling` instances with new seeds and dimensions.
        """
        proposal_spawns = self.proposal.spawn(s=s, dimensions=dimensions)
        target_spawns = self.target.spawn(s=s, dimensions=dimensions)
        return [
            ImportanceSampling(
                target=target_spawn,
                proposal=proposal_spawn,
            )
            for target_spawn, proposal_spawn in zip(
                target_spawns,
                proposal_spawns,
            )
        ]
