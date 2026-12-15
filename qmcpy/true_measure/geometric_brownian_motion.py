from .brownian_motion import BrownianMotion
from .abstract_true_measure import AbstractTrueMeasure
from ..discrete_distribution import DigitalNetB2
from ..discrete_distribution.abstract_discrete_distribution import (
    AbstractDiscreteDistribution,
)
from ..util import ParameterError
from typing import Union, Tuple
from numpy import (
    exp,
    minimum,
    array,
    log,
    ndarray,
)
import numpy as np
from scipy.stats import multivariate_normal


class GeometricBrownianMotion(BrownianMotion):
    r"""A Geometric Brownian Motion (GBM) with initial value $S_0$, drift
    $\gamma$, and diffusion $\sigma^2$ is

    $$\mathrm{GBM}(t) = S_0 \exp[(\gamma - \sigma^2/2) t + \sigma
    \mathrm{BM}(t)]$$

    where BM is standard Brownian motion with zero drift and unit diffusion.

    Examples:
        >>> gbm = GeometricBrownianMotion(DigitalNetB2(4,seed=7), t_final=2, drift=0.1, diffusion=0.2)
        >>> gbm.gen_samples(2)
        array([[0.92343761, 1.42069027, 1.30851806, 0.99133819],
               [0.7185916 , 0.42028013, 0.42080335, 0.4696196 ]])
        >>> gbm
        GeometricBrownianMotion (AbstractTrueMeasure)
            time_vec        [0.5 1.  1.5 2. ]
            drift           0.100
            diffusion       0.200
            mean_gbm        [1.051 1.105 1.162 1.221]
            covariance_gbm  [[0.116 0.122 0.128 0.135]
                             [0.122 0.27  0.284 0.299]
                             [0.128 0.284 0.472 0.496]
                             [0.135 0.299 0.496 0.734]]
            decomp_type     PCA

        With independent replications:

        >>> import numpy as np
        >>> gbm_rep = GeometricBrownianMotion(
        ...     DigitalNetB2(4, seed=7, replications=2),
        ...     t_final=2, drift=0.1, diffusion=0.2,
        ... )
        >>> samples = gbm_rep.gen_samples(2)
        >>> np.round(samples, 7)
        array([[[0.838504 , 0.9545957, 0.5976363, 0.8312648],
                [2.2537872, 2.1510529, 2.1562198, 1.0852202]],
        <BLANKLINE>
               [[1.114793 , 1.2802987, 1.4345325, 1.6948846],
                [0.8508346, 0.5581897, 0.6470017, 0.3524434]]])
    """

    def __init__(
        self,
        sampler: Union[AbstractDiscreteDistribution, AbstractTrueMeasure],
        t_final: float = 1,
        initial_value: float = 1,
        drift: float = 0,
        diffusion: float = 1,
        decomp_type: str = "PCA",
        lazy_load: bool = True,
        lazy_decomp: bool = True,
        *,
        monitoring_times: Union[None, ndarray, list] = None,
    ) -> None:
        r"""Initialize a GeometricBrownianMotion true measure.

        Args:
            sampler (Union[AbstractDiscreteDistribution, AbstractTrueMeasure]): A discrete distribution
                or true measure.
            t_final (float): End time for the geometric Brownian motion,
                non-negative.
            initial_value (float): Positive initial value of the process,
                $S_0$.
            drift (float): Drift coefficient $\gamma$.
            diffusion (float): Positive diffusion coefficient $\sigma^2$, where
                $\sigma$ is volatility.
            decomp_type (str): Method of decomposition, either "PCA",
                "Cholesky", or "BrownianBridge".
            lazy_load (bool): If True, defer GBM-specific computations until
                needed.
            lazy_decomp (bool): If True, defer expensive matrix decomposition
                until needed.
            monitoring_times (Union[None, ndarray, list]): Keyword-only. Optional
                custom sampling times for `decomp_type='BrownianBridge'`;
                see `BrownianMotion`. Passing this with `'PCA'` or `'Cholesky'`
                raises `ParameterError`; those constructions always use
                `linspace(t_final/d, t_final, d)`.
        """
        super().__init__(
            sampler,
            t_final=t_final,
            drift=0,
            diffusion=diffusion,
            decomp_type=decomp_type,
            monitoring_times=monitoring_times,
            lazy_decomp=lazy_decomp,
        )
        self.parameters = [
            "time_vec",
            "drift",
            "diffusion",
            "mean_gbm",
            "covariance_gbm",
            "decomp_type",
        ]
        self.initial_value = initial_value
        self.drift = drift
        self.diffusion = diffusion
        self.lazy_load = lazy_load
        self.lazy_decomp = lazy_decomp

        # Cache for lazy-loaded properties
        self._mean_gbm_cache = None
        self._covariance_gbm_cache = None
        self._log_mvn_scipy_cache = None

        # Large step optimization - use fast path for large problems
        self.large_step_threshold = 1000
        self.use_large_step_optimization = (
            len(self.time_vec) > self.large_step_threshold
        )

        # Validate input early (fast operation)
        self._validate_input()

        if not lazy_load:
            # Compute everything immediately for backwards compatibility
            self.mean_gbm = self._compute_gbm_mean()
            self.covariance_gbm = self._compute_gbm_covariance()
            self._setup_lognormal_distribution(defer_rank_error=True)

    @property
    def mean_gbm(self):
        """Lazy-loaded GBM mean vector."""
        if self._mean_gbm_cache is None:
            self._mean_gbm_cache = self._compute_gbm_mean()
        return self._mean_gbm_cache

    @mean_gbm.setter
    def mean_gbm(self, value):
        """Allow explicit setting of mean_gbm."""
        self._mean_gbm_cache = value

    @property
    def covariance_gbm(self):
        """Lazy-loaded GBM covariance matrix."""
        if self._covariance_gbm_cache is None:
            self._covariance_gbm_cache = self._compute_gbm_covariance()
        return self._covariance_gbm_cache

    @covariance_gbm.setter
    def covariance_gbm(self, value):
        """Allow explicit setting of covariance_gbm."""
        self._covariance_gbm_cache = value

    @property
    def log_mvn_scipy(self):
        """Return the cached Gaussian distribution of log prices.

        Raises:
            ParameterError: If a positive, distinct monitoring grid has a
                numerically singular covariance. Path sampling does not
                require this density factorization.
        """
        if self._log_mvn_scipy_cache is None:
            self._setup_lognormal_distribution()
        return self._log_mvn_scipy_cache

    def _compute_gbm_mean(self):
        return self.initial_value * exp(self.drift * self.time_vec)

    def _compute_gbm_covariance(self):
        """Fast covariance computation using vectorized operations."""
        S0_sq = self.initial_value**2
        mu = self.drift
        t = array(self.time_vec)
        t_sum = t[:, None] + t[None, :]  # Shape: (n, n)
        t_min = minimum.outer(t, t)  # Shape: (n, n)
        return S0_sq * exp(mu * t_sum) * (exp(self.diffusion * t_min) - 1)

    def _transform(self, x):
        return self._transform_with_fluctuations(x)[0]

    def _transform_with_fluctuations(self, x):
        """Return prices and the same centered, diffusion-scaled Brownian path."""
        fluctuations = super()._transform(x)
        exponent = (self.drift - 0.5 * self.diffusion) * self.time_vec + fluctuations
        if self.initial_value == 1:
            return exp(exponent), fluctuations
        try:
            with np.errstate(over="raise", under="raise"):
                multiplier = exp(exponent)
        except FloatingPointError:
            # The exponential can overflow or lose precision before scaling.
            return exp(log(self.initial_value) + exponent), fluctuations
        return self.initial_value * multiplier, fluctuations

    def _has_same_monitoring_grid(self, other):
        """Recognize equivalent default dyadic grids despite rounding differences."""
        return np.array_equal(self.time_vec, other.time_vec) or (
            self.d == other.d
            and self.t == other.t
            and self.monitoring_times is None
            and other.monitoring_times is None
            and (self.d & (self.d - 1)) == 0
            and "BROWNIANBRIDGE" in (self.decomp_type, other.decomp_type)
        )

    def _map_effective_range(self, input_range):
        """Certify the positive-orthant envelope of a standalone GBM."""
        if type(self) is not GeometricBrownianMotion or self.transform is not self:
            return None
        bounds = self._broadcast_box(input_range, self.d)
        if bounds is None or not np.array_equal(
            bounds, self._broadcast_box(self.domain, self.d)
        ):
            return None
        if (
            not np.isfinite([self.initial_value, self.drift, self.diffusion]).all()
            or self.initial_value <= 0
            or self.diffusion <= 0
            or not np.isfinite(self.time_vec).all()
            or not self._has_nondegenerate_grid()
        ):
            return None
        # Distinct positive times make min(t_i, t_j) positive definite.
        # Zero and infinity are the closed-envelope bounds, not attained prices.
        return np.tile([0.0, np.inf], (self.d, 1))

    def _spawn(self, sampler, dimension):
        monitoring_times = None
        if self.decomp_type == "BROWNIANBRIDGE" and dimension == self.d:
            monitoring_times = self.monitoring_times
        return GeometricBrownianMotion(
            sampler,
            t_final=self.t,
            initial_value=self.initial_value,
            drift=self.drift,
            diffusion=self.diffusion,
            decomp_type=self.decomp_type,
            monitoring_times=monitoring_times,
            lazy_load=getattr(self, "lazy_load", True),  # Default to optimized mode
            lazy_decomp=getattr(self, "lazy_decomp", True),
        )

    def _validate_input(self):
        """Validates the input parameters of the GeometricBrownianMotion
        class.

        Raises:
            ValueError: If the end time `t_final' is negative.
            ValueError: If the diffusion coefficient is less than or equal to
                zero.
            ValueError: If the initial value is less than or equal to zero.
            ParameterError: If the decomposition type is not 'PCA', 'Cholesky',
                or 'BrownianBridge'.
        """
        if self.t < 0:
            raise ValueError(
                f"End time 't_final' must be non-negative. It should not be {self.t}."
            )
        if self.diffusion <= 0:
            raise ValueError(
                f"Diffusion coefficient must be positive. It should not be {self.diffusion}."
            )
        if self.initial_value <= 0:
            raise ValueError(
                f"Initial value must be positive. It should not be {self.initial_value}."
            )
        if self.decomp_type.upper() not in ["PCA", "CHOLESKY", "BROWNIANBRIDGE"]:
            raise ParameterError(
                f"Decomposition type must be 'PCA', 'Cholesky', or 'BrownianBridge'. It should not be {self.decomp_type}."
            )

    def _validate_samples(self, samples, strict=False):
        """Validate that generated GBM samples meet mathematical
        requirements.
        """
        min_val = samples.min()
        max_val = samples.max()
        num_negative = (samples <= 0).sum()
        total_samples = samples.size

        validation_results = {
            "is_valid": num_negative == 0,
            "min_value": min_val,
            "max_value": max_val,
            "num_negative": num_negative,
            "total_samples": total_samples,
            "fraction_negative": (
                num_negative / total_samples if total_samples > 0 else 0
            ),
        }

        if num_negative > 0:
            error_msg = (
                f"GeometricBrownianMotion validation FAILED: "
                f"{num_negative}/{total_samples} ({100*validation_results['fraction_negative']:.2f}%) "
                f"samples are non-positive (min: {min_val:.6f}). "
                f"This violates the mathematical definition of GBM where S(t) = S0 * exp(...) > 0."
            )

            if strict:
                raise ValueError(error_msg)
            else:
                import warnings

                warnings.warn(error_msg)

        return validation_results

    def _has_nondegenerate_grid(self):
        return self.time_vec[0] > 0 and (np.diff(self.time_vec) > 0).all()

    def _setup_lognormal_distribution(self, *, defer_rank_error=False):
        """Prepare the Gaussian log-price density when it is representable."""
        # Mean of log(S(t)/S0): (drift - 0.5*diffusion) * t
        log_mean = (self.drift - 0.5 * self.diffusion) * self.time_vec

        # Covariance of log returns: diffusion * min(t_i, t_j)
        time_matrix = minimum.outer(self.time_vec, self.time_vec)
        log_cov = self.diffusion * time_matrix

        # A strictly increasing positive grid defines a full-dimensional law.
        # Do not silently replace its density with SciPy's pseudo-density if
        # the covariance loses rank numerically. Preserve truly singular grids.
        try:
            self._log_mvn_scipy_cache = multivariate_normal(
                mean=log_mean, cov=log_cov, allow_singular=not self._has_nondegenerate_grid()
            )
        except np.linalg.LinAlgError as error:
            if not defer_rank_error:
                raise ParameterError(
                    "GBM log-price covariance is numerically singular"
                ) from error
            # Eager setup must not prevent sampling. Leave the cache empty
            # so an explicit density request reports the rank failure.

    def _weight(self, x: ndarray):
        """Compute PDF of multivariate log-normal distribution. For
        log-normal: f(x) = (1/∏x_i) * φ(log(x/S0)) where φ is multivariate
        normal PDF.

        Args:
            x (ndarray): GBM price paths of shape (*batch_shape, d).

        Returns:
            ndarray: PDF values of shape batch_shape. Paths with any nonpositive
                coordinate have density zero.
        """
        return np.exp(self._log_weight(x))

    def _log_weight(self, x: ndarray) -> ndarray:
        """Return the natural log of the density used by `_weight`.

        Preserve the input batch shape. Nonpositive paths have log density
        minus infinity. Evaluate directly before the density can underflow.
        """
        x = np.asarray(x)
        batch_shape = x.shape[:-1]
        flat_x = x.reshape(-1, self.d)
        log_weights = np.full(flat_x.shape[0], -np.inf)
        positive = (flat_x > 0).all(axis=-1)
        if positive.any():
            prices = flat_x[positive]
            log_prices = log(prices)
            # Keep relative precision near S0 and use the difference of logs
            # only where dividing by S0 would lose range or precision.
            with np.errstate(over="ignore", under="ignore"):
                relative_prices = prices / self.initial_value
            normal = (relative_prices >= np.finfo(np.float64).tiny) & np.isfinite(relative_prices)
            if normal.all():
                log_returns = log(relative_prices)
            else:
                log_returns = log_prices - log(self.initial_value)
                log_returns[normal] = log(relative_prices[normal])
            # SciPy can underflow its covariance tolerance at small scales.
            with np.errstate(under="ignore"):
                log_weights[positive] = (
                    self.log_mvn_scipy.logpdf(log_returns) - log_prices.sum(axis=-1)
                )
        return log_weights.reshape(batch_shape)

    def _jacobian_transform_r(self, x, return_weights):
        """Evaluate the built-in standalone GBM Jacobian from its log density."""
        if (
            not return_weights
            or type(self) is not GeometricBrownianMotion
            or self.transform is not self
            or not self._has_nondegenerate_grid()
        ):
            return super()._jacobian_transform_r(x, return_weights)

        price_error = "GBM Jacobian requires finite, positive prices"
        try:
            # A price multiplication can underflow to a positive subnormal.
            with np.errstate(under="ignore"):
                prices = super()._jacobian_transform_r(x, return_weights=False)
        except FloatingPointError as error:
            raise ParameterError(price_error) from error
        if not (np.isfinite(prices) & (prices > 0)).all():
            raise ParameterError(price_error)

        density_error = "GBM Jacobian requires finite log densities at the generated prices"
        try:
            log_jacobian = -self._log_weight(prices)
        except FloatingPointError as error:
            raise ParameterError(density_error) from error
        if not np.isfinite(log_jacobian).all():
            raise ParameterError(density_error)

        jacobian_error = "GBM Jacobian is outside the positive float64 range"
        # Keep subnormal values. Report overflow and underflow to zero explicitly.
        try:
            with np.errstate(over="raise", under="ignore"):
                jacobian = np.exp(log_jacobian)
        except FloatingPointError as error:
            raise ParameterError(jacobian_error) from error
        if (jacobian == 0).any():
            raise ParameterError(jacobian_error)
        return prices, jacobian

    def gen_samples(
        self, n: Union[None, int] = None, n_min: Union[None, int] = None, n_max: Union[None, int] = None, return_weights: bool = False, warn: bool = True
    ) -> Union[ndarray, Tuple[ndarray, ndarray]]:
        """Generate GBM price paths and optionally their transformation Jacobians.

        For standalone built-in GBM on a nondegenerate monitoring grid, the
        Jacobian is the inverse price density. Exponentiating the negative log
        density avoids rounding a small density before taking its reciprocal.
        The resulting Jacobian must still be representable in float64.
        Importance sampling instead uses a ratio of target to proposal densities.

        Args:
            n (Union[None, int]): number of samples to generate
            n_min (Union[None, int]): minimum index of sequence
            n_max (Union[None, int]): maximum index of sequence
            return_weights (bool): whether to return Jacobian weights
            warn (bool): whether to warn about sample generation

        Returns:
            Union[ndarray, Tuple[ndarray, ndarray]]: GBM samples, optionally with weights if return_weights=True

        Raises:
            ParameterError: If weights are requested for standalone built-in
                GBM on a nondegenerate grid and the covariance is numerically
                singular, any price or log density is unrepresentable, or any
                Jacobian overflows or rounds to zero. The weighted call raises
                for the entire batch in these cases. A numerically singular
                covariance also prevents density evaluation for composed GBM.
        """
        return super().gen_samples(n=n, n_min=n_min, n_max=n_max, return_weights=return_weights, warn=warn)
