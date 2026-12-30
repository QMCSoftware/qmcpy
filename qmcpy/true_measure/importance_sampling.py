from decimal import Context, Decimal, localcontext
from functools import lru_cache
from typing import Union
from warnings import warn

import numpy as np

from .abstract_true_measure import AbstractTrueMeasure
from .density import Density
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

    For standalone built-in GBMs with unit-uniform inputs, the log density
    ratio uses the centered Brownian fluctuations that generated the proposal
    path, before rounding to asset prices. The price Jacobians cancel. For a
    change of drift alone, only the terminal fluctuation is needed. Otherwise
    the ratio uses independent Gaussian log-price increments on each grid.
    The final weight must still be representable as a finite positive
    float64 value. Positive subnormal weights are supported. If any weight
    rounds to zero or is nonfinite, the entire call raises `ParameterError`.
    For other measures, a zero target density can legitimately give a zero weight.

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

    def __init__(self, target: AbstractTrueMeasure, proposal: AbstractTrueMeasure,
                 normalize=False) -> None:
        r"""Initialize importance sampling from a target measure and a proposal measure.

        Args:
            target (AbstractTrueMeasure): Measure whose weight defines the target integral.
            proposal (AbstractTrueMeasure): Measure used to generate samples.
            normalize (bool): if True and the `target` is `Density` with normalized=False,
                self normalizing importance weights will be used for integration.
                Defaults to False. A user may opt to use "vector integration" to implement
                his own normalization without self normalization. See the documentations
                for `AbstractIntegrand` and `CustomFun`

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
            # this warns that there are x for which p(x) > 0 but q(x) == 0.
            # This means that the integral over domain(q) may give a biased result
            warn(
                 "Proposal range does not contain the target domain. Importance sampling "+
                 "may give biased results or have high variance.",
                UserWarning
            )

        self.normalize = normalize and isinstance(target, Density) and not target.normalized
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

    @staticmethod
    @lru_cache(maxsize=16)
    def _gbm_increment_differences(proposal, target):
        """Difference Gaussian increment parameters before rounding to float64."""
        # Cache only immutable parameter tuples, never laws or sample paths.
        # A binary64 product is a multiple of 2**-2148 below 2**2048 in
        # magnitude. 2800 decimal digits cover even the full span of these
        # products, their sums and halving. No high-precision sample loop.
        with localcontext(Context(prec=2800)) as ctx:
            mu_p, v_p, start_p, times_p = proposal
            mu_t, v_t, start_t, times_t = target
            mu_p, mu_t = Decimal(mu_p), Decimal(mu_t)
            v_p, v_t = Decimal(v_p), Decimal(v_t)
            delta_var, shift, residual = np.empty((3, len(times_p)))
            prev_p = prev_t = Decimal(0)
            for i, (tp, tt) in enumerate(zip(times_p, times_t)):
                end_p, end_t = Decimal(float(tp)), Decimal(float(tt))
                dp, dt = end_p - prev_p, end_t - prev_t
                dv = v_p * dp - v_t * dt
                delta_var[i] = float(dv)
                mean = mu_p * dp - mu_t * dt - dv / 2
                if i == 0 and start_p != start_t:
                    # A change in log start can also cancel the drift shift.
                    with localcontext(ctx) as log_ctx:
                        log_ctx.prec = 80
                        log_start = (Decimal(start_p) / Decimal(start_t)).ln()
                    mean += log_start
                shift[i] = float(mean)
                # The rounded shift may cancel the sampled increment exactly.
                residual[i] = float(mean - Decimal(float(shift[i])))
                prev_p, prev_t = end_p, end_t
        return delta_var, shift, residual

    def _gbm_log_ratio(self, fluctuations):
        """Log target/proposal density ratio for one batch of latent GBM paths."""
        p, t = self.proposal, self.target
        # Preserve the density rank checks even for identical laws. Both
        # factorizations are cached, and neither density is evaluated.
        for law in (p, t):
            _ = law.log_mvn_scipy

        same_grid = p._has_same_monitoring_grid(t)
        drift_change = float(p.drift) - float(t.drift)
        # Compare stored scalar values without NumPy promoting a Python
        # float to the other operand's lower precision.
        start_p, start_t = float(p.initial_value), float(t.initial_value)
        diff_p, diff_t = float(p.diffusion), float(t.diffusion)
        # If subtraction overflowed, difference the integrated drifts
        # below. Their difference can be small on a short horizon.
        if np.isfinite(drift_change) and same_grid and start_p == start_t and diff_p == diff_t:
            sigma = np.sqrt(diff_p)
            theta = drift_change / sigma
            brownian_terminal = fluctuations[..., -1] / sigma
            return -theta * (brownian_terminal + 0.5 * theta * p.time_vec[-1])

        # The first log-price increment includes the initial log price.
        # Difference the parameters before combining them with the noise.
        dt_p = np.diff(p.time_vec, prepend=0.0)
        dt_t = dt_p if same_grid else np.diff(t.time_vec, prepend=0.0)
        var_p = diff_p * dt_p
        var_t = diff_t * dt_t
        times_p = tuple(p.time_vec)
        times_t = times_p if same_grid else tuple(t.time_vec)
        delta_var, shift, residual = self._gbm_increment_differences(
            (float(p.drift), diff_p, start_p, times_p),
            (float(t.drift), diff_t, start_t, times_t),
        )

        increments = np.diff(fluctuations, axis=-1, prepend=0.0)
        std_p, std_t = np.sqrt(var_p), np.sqrt(var_t)
        tiny = np.minimum(var_p, var_t) < np.finfo(float).tiny
        if tiny.any():
            # A rounded subnormal product can lose most of its precision.
            std_p[tiny] = np.sqrt(diff_p) * np.sqrt(dt_p[tiny])
            std_t[tiny] = np.sqrt(diff_t) * np.sqrt(dt_t[tiny])
        z_p = increments / std_p
        # TwoDiff recovers the low part of each sampled endpoint
        # difference. A nearly cancelling mean shift can expose it.
        right = fluctuations[..., 1:]
        left = fluctuations[..., :-1]
        difference = increments[..., 1:]
        virtual_left = right - difference
        roundoff = (right - (difference + virtual_left)) + (virtual_left - left)
        centered = increments + shift
        centered[..., 0] += residual[0]
        centered[..., 1:] += residual[1:] + roundoff
        z_t = centered / std_t
        # Factor the difference of squares. For nearby variances, retain
        # even a one-ULP diffusion change when both square roots round alike.
        log_var_ratio = np.empty_like(var_p)
        log_var_ratio[~tiny] = np.log(var_p[~tiny]) - np.log(var_t[~tiny])
        if tiny.any():
            # Use mantissas to avoid overflow or underflow in the ratio.
            mp, ep = np.frexp(std_p[tiny])
            mt, et = np.frexp(std_t[tiny])
            log_var_ratio[tiny] = 2 * (np.log(mp / mt) + (ep - et) * np.log(2.0))
        close = (np.abs(log_var_ratio) < 0.5) & ~tiny
        log_var_ratio[close] = np.log1p(delta_var[close] / var_t[close])
        delta_z = z_t - z_p
        delta_z[..., close] = (
            z_p[..., close] * np.expm1(0.5 * log_var_ratio[close])
            + shift[close] / std_t[close]
        )
        return 0.5 * np.sum(log_var_ratio - delta_z * (z_t + z_p), axis=-1)

    def _gbm_importance_sampling_transform_r(self, x):
        assert isinstance(self.proposal, GeometricBrownianMotion)
        batch_shape = x.shape[:-1]
        price_error = "GBM importance sampling requires finite, positive proposal prices"
        try:
            # A subnormal price may still be positive after rounding.
            with np.errstate(under="ignore", over="raise", invalid="raise"):
                proposal_samples, fluctuations = self.proposal._transform_with_fluctuations(x)
        except FloatingPointError as error:
            raise ParameterError(price_error) from error
        if proposal_samples.shape != x.shape or fluctuations.shape != x.shape:
            raise AssertionError
        if not (np.isfinite(proposal_samples) & (proposal_samples > 0)).all():
            raise ParameterError(price_error)
        if not np.isfinite(fluctuations).all():
            raise ParameterError("GBM importance sampling requires finite Brownian fluctuations")
        weight_error = (
            "GBM importance weight is outside the positive float64 range. "
            "Try a proposal with better overlap with the target."
        )
        # Inspect the actual result so positive subnormal weights survive
        # under strict NumPy settings.
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                log_ratio = self._gbm_log_ratio(fluctuations)
                if not np.isfinite(log_ratio).all():
                    raise ParameterError(weight_error)
                importance_weights = np.exp(log_ratio)
        except FloatingPointError as error:
            raise ParameterError(weight_error) from error
        if importance_weights.shape != batch_shape:
            raise AssertionError
        if not (np.isfinite(importance_weights) & (importance_weights > 0)).all():
            raise ParameterError(weight_error)
        return proposal_samples, importance_weights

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
         return self._gbm_importance_sampling_transform_r(x)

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
        if self.normalize:
            importance_weights = importance_weights / np.sum(importance_weights)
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
            ParameterError: If GBM weights are requested and proposal prices,
                Brownian fluctuations or log ratios are unrepresentable,
                a log-price covariance is numerically singular, or any final
                GBM importance weight is nonfinite or rounds to zero. One
                unrepresentable value fails the entire weighted call.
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
