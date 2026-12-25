from typing import Union
import warnings
from ..util import MethodImplementationError, _univ_repr, ParameterError
from ..true_measure.abstract_true_measure import AbstractTrueMeasure
from ..true_measure.importance_sampling import ImportanceSampling
from ..true_measure.mixture import Mixture
from ..discrete_distribution.abstract_discrete_distribution import (
    AbstractDiscreteDistribution,
)
import numpy as np
import os
from multiprocessing import get_context
from multiprocessing.pool import ThreadPool
from itertools import repeat

def _comb_flags_depracate(is_converged: Union[None, np.ndarray], **kwargs: np.ndarray) -> np.ndarray:
    """
    Raise depracation warning for old code using comb_flags and return value passed by user.
    This is a no-op if `is_converged` was used and raises `TypeError` if both were passed in.
    """
    allowed_kwargs = ["comb_flags"]
    bad_kwargs = [k for k in kwargs.keys() if k not in allowed_kwargs]
    if bad_kwargs:
        raise ParameterError(f"dependency: parameters {bad_kwargs} not supported")
    if "comb_flags" in kwargs:
        warnings.warn(
            "'comb_flags' is deprecated; use 'is_converged' instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        if is_converged is not None:
            raise TypeError("Cannot specify both 'comb_flags' and 'is_converged'")
        else:
            is_converged = kwargs.pop("comb_flags")
    if is_converged is None:
        raise TypeError("convergence flags missing, provide `is_converged` parameter to `dependency` method.")
    return is_converged

class AbstractIntegrand(object):
    """Base class for integrands.

    An integrand pairs a function $g$ with the true measure its argument is
    distributed by, and exposes $f$, the composition that a stopping criterion
    samples. Subclasses implement ``g``.
    """

    def __init__(self, dimension_indv: tuple, dimension_comb: tuple, parallel: int, threadpool: bool = False) -> None:
        r"""Initialize an AbstractIntegrand integrand.

        Args:
            dimension_indv (tuple): Individual solution shape.
            dimension_comb (tuple): Combined solution shape.
            parallel (int): Parallelization flag.

                - When `parallel = 0` or `parallel = 1` then function evaluation is done in serial fashion.
                - `parallel > 1` specifies the number of processes used by `multiprocessing.Pool` or `multiprocessing.pool.ThreadPool`.

                Setting `parallel=True` is equivalent to `parallel =
                os.cpu_count()`.
            threadpool (bool): When `parallel > 1`:

                - Setting `threadpool = True` will use `multiprocessing.pool.ThreadPool`.
                - Setting `threadpool = False` will use `setting multiprocessing.Pool`.
        """
        prefix = "A concrete implementation of AbstractIntegrand must have "
        self.d = self.true_measure.d
        self.d_indv = (
            (dimension_indv,)
            if isinstance(dimension_indv, int)
            else tuple(dimension_indv)
        )
        self.d_comb = (
            (dimension_comb,)
            if isinstance(dimension_comb, int)
            else tuple(dimension_comb)
        )
        cpus = os.cpu_count()
        self.parallel = cpus if parallel is True else int(parallel)
        self.parallel = 0 if self.parallel == 1 else self.parallel
        self.threadpool = threadpool
        if not (
            hasattr(self, "sampler")
            and isinstance(
                self.sampler, (AbstractTrueMeasure, AbstractDiscreteDistribution)
            )
        ):
            raise ParameterError(
                prefix
                + "self.sampler, a AbstractTrueMeasure or AbstractDiscreteDistribution instance"
            )
        if not (
            hasattr(self, "true_measure")
            and isinstance(self.true_measure, AbstractTrueMeasure)
        ):
            raise ParameterError(
                prefix + "self.true_measure, a AbstractTrueMeasure instance"
            )
        if not hasattr(self, "parameters"):
            self.parameters = []
        if not hasattr(self, "multilevel"):
            self.multilevel = False
        if not (isinstance(self.multilevel, bool)):
            raise AssertionError
        if not hasattr(self, "max_level"):
            self.max_level = np.inf
        if not hasattr(self, "discrete_distrib"):
            self.discrete_distrib = self.true_measure.discrete_distrib
        self.EPS = np.finfo(float).eps

    def __call__(self, n: Union[None, int] = None, n_min: Union[None, int] = None, n_max: Union[None, int] = None, warn: bool = True) -> np.ndarray:
        r"""
        - If just `n` is supplied, generate samples from the sequence at indices 0,...,`n`-1.
        - If `n_min` and `n_max` are supplied, generate samples from the sequence at indices `n_min`,...,`n_max`-1.
        - If `n` and `n_min` are supplied, then generate samples from the sequence at indices `n`,...,`n_min`-1.

        Args:
            n (Union[None, int]): Number of points to generate.
            n_min (Union[None, int]): Starting index of sequence.
            n_max (Union[None, int]): Final index of sequence.
            warn (bool): If `False`, disable warnings when generating samples.

        Returns:
            np.ndarray: Samples from the sequence.

                - If `replications` is `None` then this will be of size (`n_max`-`n_min`) $\times$ `dimension`
                - If `replications` is a positive int, then `t` will be of size `replications` $\times$ (`n_max`-`n_min`) $\times$ `dimension`
        """
        return self.gen_samples(n=n, n_min=n_min, n_max=n_max, warn=warn)

    def gen_samples(
        self, n: Union[None, int] = None, n_min: Union[None, int] = None, n_max: Union[None, int] = None, return_weights: bool = False, warn: bool = True
    ) -> np.ndarray:
        """Generate discrete distribution samples and evaluate the integrand at them.

        Args:
            n (Union[None, int]): Number of points, taken from index ``0`` to ``n``.
            n_min (Union[None, int]): Starting index of the sequence.
            n_max (Union[None, int]): Final index of the sequence.
            return_weights (bool): Accepted for API consistency; unused here.
            warn (bool): If ``False``, disable warnings while generating samples.

        Returns:
            np.ndarray: Integrand values at the generated points.
        """
        x = self.discrete_distrib(n=n, n_min=n_min, n_max=n_max, warn=warn)
        y = self.f(x)
        return y

    def g(self, t: np.ndarray, *args: tuple, **kwargs: dict) -> np.ndarray:
        r"""*Abstract method* implementing the integrand as a function of the
        true measure.

        Args:
            t (np.ndarray): Inputs with shape `(*batch_shape, d)`.
            *args (tuple): positional arguments to `g`.
            **kwargs (dict): keyword arguments to `g`.

                Some algorithms will additionally try to pass in a
                `compute_flags` keyword argument. This `np.ndarray` are flags
                indicating which outputs require evaluation. For example, if
                the vector function has 3 outputs and `compute_flags = [False,
                True, False]`, then the function is only required to evaluate
                the second output and may leave the remaining outputs as
                `np.nan` values, i.e., the outputs corresponding to
                `compute_flags` which are `False` will not be used in the
                computation.

        Returns:
            np.ndarray: function evaluations with shape `(*batch_shape, *dimension_indv)`
                where `dimension_indv` is the shape of the function outputs.
        """
        raise MethodImplementationError(self, "g")

    def f(self, x: np.ndarray, *args: tuple, **kwargs: dict) -> np.ndarray:
        r"""Function to evaluate the transformed integrand as a function of
        the discrete distribution. Automatically applies the transformation
        determined by the true measure.

        Args:
            x (np.ndarray): Inputs with shape `(*batch_shape, d)`.
            *args (tuple): positional arguments to `g`.
            **kwargs (dict): keyword arguments to `g`.

                Some algorithms will additionally try to pass in a
                `compute_flags` keyword argument. This `np.ndarray` are flags
                indicating which outputs require evaluation. For example, if
                the vector function has 3 outputs and `compute_flags = [False,
                True, False]`, then the function is only required to evaluate
                the second output and may leave the remaining outputs as
                `np.nan` values, i.e., the outputs corresponding to
                `compute_flags` which are `False` will not be used in the
                computation.

                The keyword argument `periodization_transform`, a string,
                specifies a periodization transform. Options are:

                - `False`: No periodizing transform, $\psi(x) = x$.
                - `'BAKER'`: Baker transform $\psi(x) = 1-2\lvert x-1/2 \rvert$.
                - `'C0'`: $C^0$ transform $\psi(x) = 3x^2-2x^3$.
                - `'C1'`: $C^1$ transform $\psi(x) = x^3(10-15x+6x^2)$.
                - `'C1SIN'`: Sidi $C^1$ transform $\psi(x) = x-\sin(2 \pi x)/(2 \pi)$.
                - `'C2SIN'`: Sidi $C^2$ transform $\psi(x) = (8-9 \cos(\pi x)+\cos(3 \pi x))/16$.
                - `'C3SIN'`: Sidi $C^3$ transform $\psi(x) = (12\pi x-8\sin(2 \pi x) + \sin(4 \pi x))/(12 \pi)$.

        Returns:
            np.ndarray: function evaluations with shape `(*batch_shape, *dimension_indv)`
                where `dimension_indv` is the shape of the function outputs.
        """
        if "periodization_transform" in kwargs:
            periodization_transform = kwargs["periodization_transform"]
            del kwargs["periodization_transform"]
        else:
            periodization_transform = "None"
        periodization_transform = str(periodization_transform).upper()
        batch_shape = tuple(x.shape[:-1])
        d_indv_ndim = len(self.d_indv)
        if periodization_transform == "NONE":
            periodization_transform = "FALSE"
        if (
            self.discrete_distrib.mimics != "StdUniform"
            and periodization_transform != "NONE"
        ):
            raise ParameterError(
                """
                Applying a periodization transform currently requires a discrete distribution 
                that mimics a standard uniform measure."""
            )
        if periodization_transform == "FALSE":
            xp = x
            wp = np.ones(batch_shape, dtype=float)
        elif periodization_transform == "BAKER":
            xp = 1 - 2 * abs(x - 1 / 2)
            wp = np.ones(batch_shape, dtype=float)
        elif periodization_transform == "C0":
            xp = 3 * x**2 - 2 * x**3
            wp = np.prod(6 * x * (1 - x), -1)
        elif periodization_transform == "C1":
            xp = x**3 * (10 - 15 * x + 6 * x**2)
            wp = np.prod(30 * x**2 * (1 - x) ** 2, -1)
        elif periodization_transform == "C1SIN":
            xp = x - np.sin(2 * np.pi * x) / (2 * np.pi)
            wp = np.prod(2 * np.sin(np.pi * x) ** 2, -1)
        elif periodization_transform == "C2SIN":
            xp = (8 - 9 * np.cos(np.pi * x) + np.cos(3 * np.pi * x)) / 16
            wp = np.prod(
                (9 * np.sin(np.pi * x) * np.pi - np.sin(3 * np.pi * x) * 3 * np.pi)
                / 16,
                -1,
            )
        elif periodization_transform == "C3SIN":
            xp = (
                12 * np.pi * x - 8 * np.sin(2 * np.pi * x) + np.sin(4 * np.pi * x)
            ) / (12 * np.pi)
            wp = np.prod(
                (
                    12 * np.pi
                    - 8 * np.cos(2 * np.pi * x) * 2 * np.pi
                    + np.sin(4 * np.pi * x) * 4 * np.pi
                )
                / (12 * np.pi),
                -1,
            )
        else:
            raise ParameterError(
                "The %s periodization transform is not implemented"
                % periodization_transform
            )
        if periodization_transform in ["C1", "C1SIN", "C2SIN", "C3SIN"]:
            xp[xp <= 0] = self.EPS
            xp[xp >= 1] = 1 - self.EPS
        if not (wp.shape == batch_shape):
            raise AssertionError
        if not (xp.shape == x.shape):
            raise AssertionError
        # function evaluation with chain rule
        i = (None,) * d_indv_ndim + (...,)

        transformed_shape = batch_shape + (self.true_measure.d,)
        _is_IS = isinstance(self.true_measure, ImportanceSampling) or \
            (isinstance(self.true_measure, Mixture) and \
             self.true_measure.multiple_importance_sampling)
        if _is_IS:
            xtf, importance_weights = (
                self.true_measure._importance_sampling_transform_r(xp)
            )
            if not (xtf.shape == transformed_shape):
                raise AssertionError
            if not (importance_weights.shape == batch_shape):
                raise AssertionError
            gvals = self._g(xtf, *args, **kwargs)
            if not (gvals.shape == (self.d_indv + batch_shape)):
                raise AssertionError
            y = self._multiply_importance_weights(gvals, importance_weights[i])
        else:
            xtf = self.true_measure._jacobian_transform_r(
                xp, return_weights=False
            )
            if not (xtf.shape == transformed_shape):
                raise AssertionError
            y = self._g(xtf, *args, **kwargs)
        if not (y.shape == (self.d_indv + batch_shape)):
            raise AssertionError
        # account for periodization weight
        y = y * wp[i]
        if not (y.shape == (self.d_indv + batch_shape)):
            raise AssertionError
        return y

    def _multiply_importance_weights(self, values, weights):
        """Apply importance weights to values with NumPy broadcasting."""
        return values * weights

    def _g(self, t, *args, **kwargs):
        if self.parallel:
            pool = (
                get_context(method="fork").Pool(processes=self.parallel)
                if self.threadpool == False
                else ThreadPool(processes=self.parallel)
            )
            t_flat = t.reshape((-1, t.shape[-1]))
            y_flat = pool.starmap(self._g2, zip(t_flat, repeat((args, kwargs))))
            pool.close()
            y = np.stack(y_flat, axis=-1).reshape((self.d_indv + t.shape[:-1]))
        else:
            y = self._g2(t, comb_args=(args, kwargs))
        expected_y_shape = self.d_indv + t.shape[:-1]
        if not (y.shape == expected_y_shape):
            raise AssertionError("expected y.shape to be %s but got %s" % (
                str(expected_y_shape),
                str(y.shape),
            ))
        return y

    def _g2(self, t, comb_args=((), {})):
        args = comb_args[0]
        kwargs = comb_args[1]
        try:
            y = self.g(t, *args, **kwargs)
        except TypeError as e:
            if "got an unexpected keyword argument 'compute_flags'" in str(e):
                del kwargs["compute_flags"]
                y = self.g(t, *args, **kwargs)
            else:
                raise e
        return y

    def bound_fun(self, bound_low: np.ndarray, bound_high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute the bounds on the combined function based on bounds for
        the individual functions.

        Defaults to the identity where we essentially do not combine
        integrands, but instead integrate each function individually.

        Args:
            bound_low (np.ndarray): Lower bounds on individual estimates with
                shape `integrand.d_indv`.
            bound_high (np.ndarray): Upper bounds on individual estimates with
                shape `integrand.d_indv`.

        Returns:
            tuple[np.ndarray, np.ndarray]: Lower and upper bounds on the
                combined estimates, respectively, each with shape `integrand.d_comb`.
        """
        if self.d_indv != self.d_comb:
            raise ParameterError(
                """
                Set bound_fun explicitly. 
                The default bound_fun is the identity map. 
                Since the individual solution dimensions d_indv = %s does not equal the combined solution dimensions d_comb = %s, 
                QMCPy cannot infer a reasonable bound function."""
                % (str(self.d_indv), str(self.d_comb))
            )
        return bound_low, bound_high

    def dependency(self, is_converged: Union[np.ndarray, None] =None, **kwargs: np.ndarray) -> np.ndarray:
        """Takes a vector of indicators of whether of not the error bound is
        satisfied for combined integrands and returns flags for individual
        integrands.

        For example, if we are taking the ratio of 2 individual integrands,
        then getting `comb_flags=True` means the ratio has been
        approximated to within the tolerance, so the dependency function should
        return `indv_flags=[True,True]` indicating that both the numerator and
        denominator integrands have converged.

        The default behavior is to keep calculating all integrals until all
        combined integrands have converged.

        qmcpy-2.5: `comb_flags` parameter is replaced by `is_converged` with the same functionality, but clearer meaning.
                   Existing code using `comb_flags` as a keyword will raise `DeprecationWarning` to warn of future depracation of
                   such usage.

        Args:
            is_converged (Union[np.ndarray, None]): Flags of shape `integrand.d_comb`
                indicating whether the combined outputs are converged.
            **kwargs (np.ndarray):

        Returns:
            np.ndarray: Flags of shape `integrand.d_indv` indicating True where the individual
                integrands are converged.
        """
        is_converged = _comb_flags_depracate(is_converged, **kwargs)
        return (
            is_converged
            if self.d_indv == self.d_comb
            else np.tile(is_converged.all(), self.d_indv)
        )

    def spawn(self, levels: np.ndarray) -> list:
        r"""Spawn new instances of the current integrand at different levels
        with new seeds. Used by multi-level QMC algorithms which require
        integrands at multiple levels.

        Notes:
            Use `replications` instead of using `spawn` when possible, e.g.,
            when spawning copies which all have the same level.

        Args:
            levels (np.ndarray): Levels at which to spawn new integrands.

        Returns:
            list: Integrands with new true measures and discrete distributions.
        """
        levels = np.array([levels]) if np.isscalar(levels) else np.array(levels)
        if (levels > self.max_level).any():
            raise ParameterError("requested spawn level exceeds max level")
        n_levels = len(levels)
        new_dims = np.array([self.dimension_at_level(level) for level in levels])
        tm_spawns = self.sampler.spawn(s=n_levels, dimensions=new_dims)
        spawned_integrand = [None] * n_levels
        for l, level in enumerate(levels):
            spawned_integrand[l] = self._spawn(level, tm_spawns[l])
        return spawned_integrand

    def dimension_at_level(self, level: int) -> int:
        """*Abstract method* which returns the dimension of the generator
        required for a given level.

        Notes:
            Only used for multilevel problems.

        Args:
            level (int): Level at which to return the dimension.

        Returns:
            int: Dimension at the given input level.
        """
        return self.d

    def _spawn(self, level, tm_spawn):
        raise MethodImplementationError(self, "_spawn")

    def __repr__(self):
        return _univ_repr(self, "AbstractIntegrand", self.parameters)
