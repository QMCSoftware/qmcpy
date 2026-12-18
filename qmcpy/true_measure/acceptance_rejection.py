from typing import Callable, List, Union, Optional
from .abstract_true_measure import AbstractTrueMeasure
from ..discrete_distribution.abstract_discrete_distribution import (
    AbstractDiscreteDistribution,
)
from ..util import MethodImplementationError, ParameterError
# TODO: Import this correctly
from qmcpy.util.symbolic import max_norm
import numpy as np
import warnings
import math


def _next_pow2(n):
    """Smallest power of 2 >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


class AcceptanceRejection(AbstractTrueMeasure):
    r"""Deterministic Acceptance-Rejection (DAR) sampler on the unit cube.

    Implements Algorithm 2 from Zhu & Dick (2014). A (t,m,s)-net in dimension
    $s = d+1$ is used as the driver, where the first d coordinates form the
    candidate point and the last coordinate is the acceptance threshold. This
    gives a star discrepancy bound of $O(N^{-1/s})$ on the accepted samples,
    compared to $O(N^{-1/2})$ for standard random acceptance-rejection.

    The sampler dimension must be d+1 where d is the target dimension. The
    number of driver points is always a power of 2 (required for the
    (t,m,s)-net property of Theorem 1).

    Independent sampler replications are not currently supported.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import DigitalNetB2
        >>> from qmcpy import AcceptanceRejection
        >>> def psi(x): return 2 * x[:, 0]   # target density on [0,1]
        >>> sampler = DigitalNetB2(dimension=2, seed=7)
        >>> measure = AcceptanceRejection(sampler, psi, upper_bound=2., density_integral=1.)
        >>> samples = measure.gen_samples(n=8)
        >>> samples
        array([[0.98676255],
               [0.56816656],
               [0.83330484],
               [0.26646599],
               [0.64218506],
               [0.87606951],
               [0.44193255],
               [0.78724815]])
        >>> samples.shape
        (8, 1)
        >>> measure
        AcceptanceRejection (AbstractTrueMeasure)
            target_dim      1
            upper_bound     2^(1)
            density_integral 1
            acceptance_rate 2^(-1)

        Continued sampling: two batches equal one single call.

        >>> m1 = AcceptanceRejection(DigitalNetB2(dimension=2, seed=7), psi, upper_bound=2., density_integral=1.)
        >>> b1 = m1.gen_samples(n_min=0, n_max=8)
        >>> b2 = m1.gen_samples(n_min=8, n_max=16)
        >>> m2 = AcceptanceRejection(DigitalNetB2(dimension=2, seed=7), psi, upper_bound=2., density_integral=1.)
        >>> all_at_once = m2.gen_samples(n_min=0, n_max=16)
        >>> np.allclose(np.concatenate([b1, b2]), all_at_once)
        True

        Calling with n_min > 0 without a prior call raises an error.

        >>> m3 = AcceptanceRejection(DigitalNetB2(dimension=2, seed=7), psi, upper_bound=2., density_integral=1.)
        >>> m3.gen_samples(n_min=8, n_max=16)
        Traceback (most recent call last):
            ...
        qmcpy.util.exceptions_warnings.ParameterError: n_min > 0 but no prior call was made. Call gen_samples with n_min=0 first.
    """

    def __init__(self, sampler: AbstractDiscreteDistribution, target_density: Callable, upper_bound: Optional[float] = None, density_integral: Optional[float] = None, max_retries: int = 4) -> None:
        r"""Initialize an AcceptanceRejection true measure.

        Args:
            sampler (AbstractDiscreteDistribution): A QMCPy discrete
                distribution of dimension s = target_dim + 1. Must mimic
                StdUniform. The last coordinate is used as the acceptance
                threshold.
            target_density (Callable): Unnormalised target density
                $\psi(x)$ where x has shape (N, d). Must return shape (N,)
                and be non-negative on $[0,1]^d$.
            upper_bound (float): $L = \sup_{x \in [0,1]^d} \psi(x)$. Every
                evaluation of $\psi$ must be $\le L$.  Defaults to symbolic
                detection.
            density_integral (float): $C = \int_{[0,1]^d} \psi(x) \, dx$.
                The acceptance rate is $C/L$.  Defaults to symbolic detection.
            max_retries (int): Number of times gen_samples will double the
                driver size if not enough points are accepted. Default 4.
        """
        self.parameters = ['target_dim', 'upper_bound', 'density_integral', 'acceptance_rate']
        self.domain = np.array([[0, 1]])
        self._parse_sampler(sampler)
        # self.d is now the driver dimension s = target_dim + 1
        if self.d < 2:
            raise ParameterError(
                "sampler dimension must be >= 2 (driver dim s = target_dim + 1)."
            )
        self.target_dim = self.d - 1
        self.target_density = target_density
        symbolic_work = None
        if upper_bound is None:
            symbolic_work = max_norm(self.target_density, self.target_dim)
            self.upper_bound = float(symbolic_work[0][1])
        else:
            self.upper_bound = float(upper_bound)
        if density_integral is None:
            if symbolic_work is None:
                symbolic_work = max_norm(self.target_density, self.target_dim)
            self.density_integral = float(symbolic_work[1])
        else:
            self.density_integral = float(density_integral)
        if self.upper_bound <= 0:
            raise ParameterError("upper_bound must be strictly positive.")
        if self.density_integral <= 0:
            raise ParameterError("density_integral must be strictly positive.")
        if self.density_integral > self.upper_bound:
            warnings.warn(
                "density_integral C > upper_bound L. "
                "Check that C is the integral of psi and L is the supremum.",
                UserWarning
            )
        self.acceptance_rate = self.density_integral / self.upper_bound
        self.max_retries = int(max_retries)
        self.range = np.tile([0, 1], (self.target_dim, 1))
        self._driver_offset = None
        super(AcceptanceRejection, self).__init__()

    def gen_samples(self, n: Union[None, int] = None, n_min: Union[None, int] = None, n_max: Union[None, int] = None, return_weights: bool = False, warn: bool = True) -> np.ndarray:
        """Generate accepted samples from the target density.

        Unlike other TrueMeasures, this method cannot be decomposed into a
        fixed 1-to-1 _transform because acceptance-rejection produces a
        variable number of outputs from a fixed driver batch. gen_samples is
        therefore overridden directly.

        Supports continued sampling: calling with n_min=0 starts fresh, and
        subsequent calls with n_min>0 continue from the same driver sequence
        position.

        Args:
            n (Union[None, int]): Number of accepted samples to return. Treated as n_min=0,
                n_max=n (always resets the driver sequence).
            n_min (Union[None, int]): Starting accepted-sample index. Use 0 to reset and
                start fresh. Use a positive value to continue from the previous
                call.
            n_max (Union[None, int]): Ending accepted-sample index (exclusive). Number of
                samples returned is n_max - n_min.
            return_weights (bool): If True, also return importance weights
                psi(x)/C for each accepted sample.
            warn (bool): If True, warn when fewer than n samples are returned
                after all retries.

        Returns:
            np.ndarray: Accepted samples of shape (n, target_dim). When
                return_weights=True, a tuple (samples, weights) is returned
                instead, where weights has shape (n,) and holds the importance
                weights psi(x)/C.
        """
        if n_max is not None:
            if n_min is None:
                n_min = 0
            n = n_max - n_min
        if n is None:
            raise ParameterError("Supply either n or both n_min and n_max to AcceptanceRejection.gen_samples.")
        if n_min is None:
            n_min = 0

        if n_min == 0:
            self._driver_offset = 0
        else:
            if self._driver_offset is None:
                raise ParameterError(
                    "n_min > 0 but no prior call was made. Call gen_samples with n_min=0 first."
                )

        # choose smallest m such that 2^m >= ceil(n / acceptance_rate)
        M_min = int(math.ceil(n / max(self.acceptance_rate, 1e-12)))
        m = max(int(math.ceil(math.log2(max(M_min, 1)))), 1)
        M = 2 ** m  # minimum driver batch size

        accepted_batches = []
        n_collected = 0

        for _ in range(1 + self.max_retries):
            # align n_max to next power of 2 so both endpoints satisfy DigitalNetB2 constraints
            n_max_driver = _next_pow2(self._driver_offset + M)
            Q = self.discrete_distrib(n_min=self._driver_offset, n_max=n_max_driver, warn=False)
            self._driver_offset = n_max_driver
            x = Q[:, :self.target_dim]              # (M, target_dim) candidates
            u = Q[:, -1]                            # (M,) thresholds
            psi_vals = self.target_density(x)       # (M,)
            mask = psi_vals >= self.upper_bound * u
            accepted_batches.append(x[mask])
            n_collected += mask.sum()
            if n_collected >= n:
                break

        samples = np.concatenate(accepted_batches, axis=0)[:n]

        if warn and len(samples) < n:
            warnings.warn(
                f"AcceptanceRejection: only {len(samples)}/{n} samples accepted. "
                "Increase max_retries or check upper_bound >= sup(psi).",
                RuntimeWarning
            )

        if return_weights:
            weights = self.target_density(samples) / self.density_integral
            return samples, weights
        return samples

    def _transform(self, x):
        # A-R is variable-output and cannot be expressed as a 1-to-1
        # transform. Use gen_samples directly.
        raise MethodImplementationError(self, '_transform')

    def _weight(self, x):
        return self.target_density(x) / self.density_integral

    def _spawn(self, sampler, dimension):
        return AcceptanceRejection(
            sampler,
            self.target_density,
            upper_bound=self.upper_bound,
            density_integral=self.density_integral,
            max_retries=self.max_retries,
        )


class AcceptanceRejectionReal(AbstractTrueMeasure):
    r"""Deterministic Acceptance-Rejection (DAR) sampler on real space $\mathbb{R}^d$.

    Implements Algorithm 3 from Zhu & Dick (2014). Extends Algorithm 2 to
    densities on $\mathbb{R}^d$ by mapping the unit-cube driver through
    marginal quantile functions (inverse Rosenblatt transform, Lemma 4)
    before applying the acceptance test.

    The driver point $(u_1, \ldots, u_d, u_{d+1})$ is transformed as:

    $$z_j = F_j^{-1}(u_j) \quad \text{for } j = 1, \ldots, d,$$

    $$u = u_{d+1} \quad \text{(threshold coordinate, unchanged)}.$$

    Acceptance condition: $\psi(z) \ge L \, H(z) \, u$

    where $H$ is the auxiliary bound function satisfying $\psi(z) \le L \, H(z)$
    for all $z \in \mathbb{R}^d$. This gives the same discrepancy bound
    $O(N^{-1/s})$ as Algorithm 2.

    Notes:
        inv_cdfs applies each quantile function independently per dimension.
        This is exact when H factors as a product of independent marginals
        (e.g. a product of univariate distributions).

        Independent sampler replications are not currently supported.

    Examples:
        >>> import numpy as np
        >>> from scipy.stats import norm
        >>> from qmcpy import DigitalNetB2
        >>> from qmcpy import AcceptanceRejectionReal
        >>> def psi(z): return norm.pdf(z[:, 0], loc=0, scale=1)
        >>> def H(z):   return norm.pdf(z[:, 0], loc=0, scale=2)
        >>> sampler = DigitalNetB2(dimension=2, seed=7)
        >>> measure = AcceptanceRejectionReal(
        ...     sampler, psi,
        ...     inv_cdfs=[lambda u: norm.ppf(u, loc=0, scale=2)],
        ...     H_func=H, upper_bound=2., density_integral=1.)
        >>> samples = measure.gen_samples(n=8)
        >>> np.round(samples, 7)
        array([[-0.3549556],
               [ 0.3434166],
               [-1.2470731],
               [ 0.728611 ],
               [-0.2921426],
               [ 0.2683251],
               [ 1.0791879],
               [-0.6006637]])
        >>> samples.shape
        (8, 1)
        >>> measure
        AcceptanceRejectionReal (AbstractTrueMeasure)
            target_dim      1
            upper_bound     2^(1)
            density_integral 1
            acceptance_rate 2^(-1)

        Continued sampling: batches resume the driver sequence without
        restarting.

        >>> inv_cdfs = [lambda u: norm.ppf(u, loc=0, scale=2)]
        >>> m1 = AcceptanceRejectionReal(DigitalNetB2(dimension=2, seed=7), psi, inv_cdfs=inv_cdfs, H_func=H, upper_bound=2., density_integral=1.)
        >>> b1 = m1.gen_samples(n_min=0, n_max=8)
        >>> b2 = m1.gen_samples(n_min=8, n_max=16)
        >>> b1.shape, b2.shape
        ((8, 1), (8, 1))

        Calling with n_min > 0 without a prior call raises an error.

        >>> m3 = AcceptanceRejectionReal(DigitalNetB2(dimension=2, seed=7), psi, inv_cdfs=inv_cdfs, H_func=H, upper_bound=2., density_integral=1.)
        >>> m3.gen_samples(n_min=8, n_max=16)
        Traceback (most recent call last):
            ...
        qmcpy.util.exceptions_warnings.ParameterError: n_min > 0 but no prior call was made. Call gen_samples with n_min=0 first.
    """

    def __init__(self, sampler: AbstractDiscreteDistribution, target_density: Callable, inv_cdfs: List[Callable], H_func: Callable,
                 upper_bound: Optional[float] = None, density_integral: Optional[float] = None, max_retries: int = 4) -> None:
        r"""Initialize an AcceptanceRejectionReal true measure.

        Args:
            sampler (AbstractDiscreteDistribution): A QMCPy discrete
                distribution of dimension s = target_dim + 1. Must mimic
                StdUniform.
            target_density (Callable): Unnormalised target density
                $\psi(z)$ where z has shape (N, d). Must return shape (N,).
                Must satisfy $\psi(z) \le L \, H(z)$ for all z.
            inv_cdfs (List[Callable]): List of d quantile functions
                $[F_1^{-1}, \ldots, F_d^{-1}]$, one per dimension. Each maps
                a 1-D array of uniforms in $[0,1]$ to $\mathbb{R}$.
            H_func (Callable): Auxiliary bound function $H(z)$ where z has
                shape (N, d). Must return shape (N,) and satisfy
                $\psi(z) \le L \, H(z)$ for all $z \in \mathbb{R}^d$.
            upper_bound (float): L satisfying $\psi(z) \le L \, H(z)$ for all z.
                Defaults to symbolic detection
            density_integral (float): $C = \int_{\mathbb{R}^d} \psi(z) \, dz$.
                The acceptance rate is $C/L$.  Defaults to symbolic detection.
            max_retries (int): Number of times gen_samples will double the
                driver size if not enough points are accepted. Default 4.
        """
        self.parameters = ['target_dim', 'upper_bound', 'density_integral', 'acceptance_rate']
        self.domain = np.array([[0, 1]])
        self._parse_sampler(sampler)
        # self.d is now the driver dimension s = target_dim + 1
        if self.d < 2:
            raise ParameterError(
                "sampler dimension must be >= 2 (driver dim s = target_dim + 1)."
            )
        self.target_dim = self.d - 1
        if len(inv_cdfs) != self.target_dim:
            raise ParameterError(
                f"inv_cdfs must have one entry per target dimension. "
                f"Got {len(inv_cdfs)}, expected {self.target_dim}."
            )
        self.target_density = target_density
        self.inv_cdfs = inv_cdfs
        self.H_func = H_func
        symbolic_work = None
        if upper_bound is None:
            symbolic_work = max_norm(self.target_density, self.target_dim)
            self.upper_bound = float(symbolic_work[0][1])
        else:
            self.upper_bound = float(upper_bound)
        if density_integral is None:
            if symbolic_work is None:
                symbolic_work = max_norm(self.target_density, self.target_dim)
            self.density_integral = float(symbolic_work[1])
        else:
            self.density_integral = float(density_integral)
        if self.upper_bound <= 0:
            raise ParameterError("upper_bound must be strictly positive.")
        if self.density_integral <= 0:
            raise ParameterError("density_integral must be strictly positive.")
        self.acceptance_rate = self.density_integral / self.upper_bound
        self.max_retries = int(max_retries)
        self.range = np.tile([-np.inf, np.inf], (self.target_dim, 1))
        self._driver_offset = None
        super(AcceptanceRejectionReal, self).__init__()

    def gen_samples(self, n: Union[None, int] = None, n_min: Union[None, int] = None, n_max: Union[None, int] = None, return_weights: bool = False, warn: bool = True) -> np.ndarray:
        r"""Generate accepted samples from the target density on $\mathbb{R}^d$.

        Unlike other TrueMeasures, this method cannot be decomposed into a
        fixed 1-to-1 _transform because acceptance-rejection produces a
        variable number of outputs from a fixed driver batch. gen_samples is
        therefore overridden directly.

        Supports continued sampling: calling with n_min=0 starts fresh, and
        subsequent calls with n_min>0 continue from the same driver sequence
        position.

        Args:
            n (Union[None, int]): Number of accepted samples to return. Treated as n_min=0,
                n_max=n (always resets the driver sequence).
            n_min (Union[None, int]): Starting accepted-sample index. Use 0 to reset and
                start fresh. Use a positive value to continue from the previous
                call.
            n_max (Union[None, int]): Ending accepted-sample index (exclusive). Number of
                samples returned is n_max - n_min.
            return_weights (bool): If True, also return importance weights
                psi(z)/C for each accepted sample.
            warn (bool): If True, warn when fewer than n samples are returned
                after all retries.

        Returns:
            np.ndarray: Accepted samples of shape (n, target_dim). When
                return_weights=True, a tuple (samples, weights) is returned
                instead, where weights has shape (n,) and holds the importance
                weights psi(z)/C.
        """
        if n_max is not None:
            if n_min is None:
                n_min = 0
            n = n_max - n_min
        if n is None:
            raise ParameterError("Supply either n or both n_min and n_max to AcceptanceRejectionReal.gen_samples.")
        if n_min is None:
            n_min = 0

        if n_min == 0:
            self._driver_offset = 0
        else:
            if self._driver_offset is None:
                raise ParameterError(
                    "n_min > 0 but no prior call was made. Call gen_samples with n_min=0 first."
                )

        M_min = int(math.ceil(n / max(self.acceptance_rate, 1e-12)))
        m = max(int(math.ceil(math.log2(max(M_min, 1)))), 1)
        M = 2 ** m  # minimum driver batch size

        accepted_batches = []
        n_collected = 0

        for _ in range(1 + self.max_retries):
            # align n_max to next power of 2 so both endpoints satisfy DigitalNetB2 constraints
            n_max_driver = _next_pow2(self._driver_offset + M)
            Q = self.discrete_distrib(n_min=self._driver_offset, n_max=n_max_driver, warn=False)
            self._driver_offset = n_max_driver
            U = Q[:, :self.target_dim]                  # (M, target_dim) uniform coords
            u = Q[:, -1]                                # (M,) threshold

            # transform each dimension through its quantile function
            eps = 1e-8
            U = np.clip(U, eps, 1 - eps)
            Z = np.column_stack([
                self.inv_cdfs[j](U[:, j]) for j in range(self.target_dim)
            ])                                          # (M, target_dim) real-valued

            H_vals   = self.H_func(Z)                  # (M,)
            psi_vals = self.target_density(Z)           # (M,)
            mask     = psi_vals >= self.upper_bound * H_vals * u
            accepted_batches.append(Z[mask])
            n_collected += mask.sum()
            if n_collected >= n:
                break

        samples = np.concatenate(accepted_batches, axis=0)[:n]

        if warn and len(samples) < n:
            warnings.warn(
                f"AcceptanceRejectionReal: only {len(samples)}/{n} samples accepted. "
                "Increase max_retries or check psi(z) <= upper_bound * H(z) everywhere.",
                RuntimeWarning
            )

        if return_weights:
            weights = self.target_density(samples) / self.density_integral
            return samples, weights
        return samples

    def _transform(self, x):
        # A-R is variable-output and cannot be expressed as a 1-to-1
        # transform. Use gen_samples directly.
        raise MethodImplementationError(self, '_transform')

    def _weight(self, x):
        return self.target_density(x) / self.density_integral

    def _spawn(self, sampler, dimension):
        return AcceptanceRejectionReal(
            sampler,
            self.target_density,
            inv_cdfs=self.inv_cdfs,
            H_func=self.H_func,
            upper_bound=self.upper_bound,
            density_integral=self.density_integral,
            max_retries=self.max_retries,
        )
