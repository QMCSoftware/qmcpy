from typing import Union
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.special import logsumexp

from .abstract_true_measure import AbstractTrueMeasure
from .importance_sampling import ImportanceSampling
from .product_measure import ProductMeasure
from ..discrete_distribution.abstract_discrete_distribution import (
    AbstractDiscreteDistribution,
)
from ..util import DimensionError, ParameterError

#### multiple importance sampling weight heuristics
class MISHeuristic(ABC):
    """
    Abstract Base class (ABC) for multiple importance sampling heuristics.
    Implementations are available for `BalanceHeuristic`, `PowerHeuristic` and
    `CutoffHeuristic`.

    An MISHeuristic has a public method `get_log_modifiers` returning the results of
    the heuristic, which are multiplied with the importance weights to get the overall
    weights. The computation is in the log scale to improve numerical stability.

    To implement a new MISHeuristic, implement the abstract method `_get_log_modifiers`. 
    Also see the method `MISHeuristic._modifier_vector_from_matrix` which helps to
    simplify the computation, and current implementations for reference.
    """
    @abstractmethod
    def _get_log_modifiers(self, weights: np.ndarray, selections: np.ndarray, logpdfs: np.ndarray) -> np.ndarray:
        pass

    @staticmethod
    def _assert_inputs(weights, selections, logpdfs):
        if not isinstance(weights, np.ndarray) or not weights.ndim == 1:
            raise ParameterError("MISHeuristic.get_log_modifiers: weights must be 1D ndarray")
        if not isinstance(selections, np.ndarray) or not selections.ndim == 1:
            raise ParameterError("MISHeuristic.get_log_modifiers: selections must be 1D ndarray")
        if not isinstance(logpdfs, np.ndarray) or not logpdfs.ndim == 2:
            raise ParameterError("MISHeuristic.get_log_modifiers: logpdfs must be 2D ndarray")
        if weights.shape[0] != logpdfs.shape[0]:
            raise ParameterError("MISHeuristic.get_log_modifiers: weights axis 0 must "+
                                 "match logpdfs axis 0 (number of proposals)")
        if selections.shape[0] != logpdfs.shape[1]:
            raise ParameterError("MISHeuristic.get_log_modifiers: selections axis 0 must "+
                                 "match logpdfs axis 1 (number of samples)")

    @staticmethod
    def _modifier_vector_from_matrix(log_modifiers, selections):
        out = np.empty(selections.shape, dtype=log_modifiers.dtype)
        for i in range(log_modifiers.shape[0]):
            out[selections==i] = log_modifiers[i, selections==i]
        return out

    def get_log_modifiers(self, weights: np.ndarray, selections: np.ndarray, logpdfs: np.ndarray) -> np.ndarray:
        """
        Compute multiple importance sampling heuristic weights (partition of unity).
        The overall importance sampling weights are `w_IS*w_MIS` where `w_IS` is the
        regular importance weights computed by `TrueMeasure._weight`, and `W_MIS` are
        the heuristic modifiers taking into account the presence of other proposals to
        when weighting each sample.

        References:
         ``Monte Carlo theory, methods and examples'', Owen, B. Art, https://artowen.su.domains/mc/ (2026)
         Veach, Eric. Robust Monte Carlo methods for light transport simulation. Vol. 1610. PhD thesis: Stanford University, 1997.

        Args:
            weights (np.ndarray): shape (N_proposals,), percentage of samples drawn from each proposal
            selections (np.ndarray): shape (N_samples,), indicates which proposal produced each sample
            logpdfs (np.ndarray): shape (N_proposals, N_samples), log-pdf of each sample when evaluated
                under each proposal

        Returns:
        np.ndarray: shape (N_samples,) importance weight log modifier for each sample 
        """
        self._assert_inputs(weights, selections, logpdfs)
        return self._get_log_modifiers(weights, selections, logpdfs)

@dataclass
class BalanceHeuristic(MISHeuristic):
    """
    Implementation of balance heuristic for multiple importance sampling.
    """
    def _get_log_modifiers(self, weights, selections, logpdfs) -> np.ndarray:
        log_denominators = logsumexp(np.log(weights[:,None]) + logpdfs, axis=0, keepdims=True) # [proposal, samples]
        log_modifiers = np.log(weights[:,None]) + logpdfs - log_denominators # [proposal, samples]
        return self._modifier_vector_from_matrix(log_modifiers, selections)

@dataclass
class PowerHeuristic(MISHeuristic):
    """
    Implementation of power heuristic for multiple importance sampling.

    `beta` is the power by which weights are raised.
    """
    beta: float

    def __post_init__(self):
        if not isinstance(self.beta, float):
            raise ParameterError("PowerHeuristic.beta must be float")
        if self.beta < 0:
            raise ParameterError("PowerHeuristic.beta must be positive.")

    def _get_log_modifiers(self, weights, selections, logpdfs) -> np.ndarray:
        log_denominators = logsumexp(self.beta * (np.log(weights[:,None]) + logpdfs), axis=0, keepdims=True, return_sign=False) # [1, samples]
        log_modifiers = self.beta * (np.log(weights[:,None]) + logpdfs) - log_denominators # [proposal, samples]
        return self._modifier_vector_from_matrix(log_modifiers, selections)

@dataclass
class CutoffHeuristic(MISHeuristic):
    """
    Implementation of balance heuristic for multiple importance sampling.

    `alpha` (default 1) controls the cutoff, where `alpha==1` corresponds to MaxHeuristic.
    """
    alpha: float=1 # default maximum heuristic

    def __post_init__(self):
        if not isinstance(self.alpha, float):
            raise ParameterError("CutoffHeuristic.alpha must be float")
        if self.alpha > 1 or self.alpha < 0:
            raise ParameterError("CutoffHeuristic.alpha must be 0 <= alpha <= 1")

    def _get_log_modifiers(self, weights, selections, logpdfs) -> np.ndarray:
        bare_log_weights = np.log(weights[:,None]) + logpdfs # [proposal, samples]
        _weights = np.logical_and.reduce(np.exp(bare_log_weights[:,None,:]) >= self.alpha * np.exp(bare_log_weights[None,:,:]), axis=1).astype(logpdfs.dtype)
        denominators = np.sum(_weights, axis=0, keepdims=True) # [1, samples]
        modifiers = np.log(_weights / denominators) # [proposal, samples]
        return self._modifier_vector_from_matrix(modifiers, selections)

#### main mixture TrueMeasure class
class Mixture(AbstractTrueMeasure):
    r"""Mixture of true measures with fixed component probabilities.

    A sample ``u`` has one more coordinate than the mixture output. The first
    coordinate selects a component according to ``probabilities``; the
    remaining coordinates are transformed by that component. Cumulative
    intervals are left-closed and right-open, except that the final interval
    also includes ``u[0] == 1``.

    The samplers attached to the component true measures are not sampled.
    Components must be direct, dimension-preserving true measures, including
    products of direct marginals. Composed importance-sampling components and
    nested mixtures are not supported.

    Integrands use the component output dimension, while stopping criteria
    retain all ``d+1`` driver coordinates. The component-selection thresholds
    can introduce discontinuities in the transformed integrand when crossing
    from one mixture component to another, which may affect the observed QMC
    convergence behavior depending on the component transforms and integrand.
    The usual assumptions of each stopping criterion still apply.

    When the necessary component statistics are available, mixture moments are
    exposed through ``mean``, ``variance``, ``standard_deviation``, and
    ``covariance``. Component ``range`` values are used to enforce zero mixture
    weight outside bounded component supports.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import DigitalNetB2, Gaussian, Mixture
        >>> components = [
        ...     Gaussian(DigitalNetB2(1, seed=11), mean=-2),
        ...     Gaussian(DigitalNetB2(1, seed=13), mean=2),
        ... ]
        >>> mixture = Mixture(DigitalNetB2(2, seed=7), components, [0.3, 0.7])
        >>> samples = mixture(4)
        >>> np.round(samples, 7)
        array([[ 3.3719147],
               [-2.177269 ],
               [ 0.1797942],
               [ 2.1478348]])
        >>> samples.shape
        (4, 1)

        With independent replications:

        >>> mixture_rep = Mixture(
        ...     DigitalNetB2(2, seed=7, replications=2),
        ...     components,
        ...     [0.3, 0.7],
        ... )
        >>> samples_rep = mixture_rep(4)
        >>> np.round(samples_rep, 7)
        array([[[ 2.5115553],
                [-2.8059987],
                [ 1.5220528],
                [-1.0023599]],
        <BLANKLINE>
               [[-2.6385387],
                [ 2.5948485],
                [ 3.5613575],
                [ 0.3029155]]])
        >>> samples_rep.shape
        (2, 4, 1)
    """

    def __init__(
        self,
        sampler: AbstractDiscreteDistribution,
        components: Union[list, tuple],
        probabilities: ArrayLike,
        return_indicators: bool=False,
        heuristic: Union[None, MISHeuristic]=None
    ) -> None:
        """Initialize a mixture from component measures and probabilities.

        Args:
            sampler (AbstractDiscreteDistribution): Standard-uniform sampler
                whose dimension is one greater than the component dimension.
            components (Union[list, tuple]): True measures
                with a common output dimension. Each must preserve dimension
                and have no composed importance-sampling transforms.
            probabilities (ArrayLike): Positive component probabilities that
                sum to one.
            return_indicators (bool): If True, return latent component
                indicator as 0'th dimension of samples, so sample dimension
                is d+1. Default False.
            heuristic (Union[None, type[MISHeuristic]]): Multiple importance sampling
                heuristic, one of BalanceHeuristic, PowerHeuristic, MaxHeuristic
                default to None, where BalanceHeuristic will be used.
        """
        if not isinstance(components, (list, tuple)) or len(components) == 0:
            raise ParameterError("Mixture requires a nonempty list of components.")
        if not all(
            isinstance(component, AbstractTrueMeasure) for component in components
        ):
            raise ParameterError(
                "Each Mixture component must be an AbstractTrueMeasure instance."
            )
        if not isinstance(sampler, AbstractDiscreteDistribution):
            raise ParameterError(
                "Mixture sampler must be an AbstractDiscreteDistribution."
            )

        self.return_indicators = return_indicators
        try:
            probabilities = np.asarray(probabilities, dtype=float)
        except (TypeError, ValueError) as error:
            raise ParameterError("Mixture probabilities must be numeric.") from error
        if probabilities.ndim != 1 or len(probabilities) != len(components):
            raise ParameterError(
                "Mixture requires exactly one probability per component."
            )
        if not np.all(np.isfinite(probabilities)) or not np.all(probabilities > 0):
            raise ParameterError("Mixture probabilities must be positive and finite.")
        if not np.isclose(probabilities.sum(), 1.0, rtol=1e-12, atol=1e-12):
            raise ParameterError("Mixture probabilities must sum to 1.")

        component_dimension = components[0].d
        if any(component.d != component_dimension for component in components[1:]):
            raise DimensionError(
                "All Mixture components must have the same output dimension."
            )
        if any(
            component.discrete_distrib.d != component.d
            or getattr(component, "target_dim", component.d) != component.d
            for component in components
        ):
            raise DimensionError(
                "Mixture components must preserve their sampler dimension; "
                "nested mixtures are not supported."
            )
        if not all(self._is_direct_component(component) for component in components):
            raise ParameterError(
                "Mixture requires direct components; ProductMeasure composed of importance-sampling "
                "transforms are not supported."
            )
        if sampler.d != component_dimension + 1:
            raise DimensionError(
                "Mixture sampler dimension must equal the component dimension plus "
                f"one ({sampler.d} != {component_dimension + 1})."
            )

        self.parameters = ["components", "probabilities"]
        self.components = list(components)
        self.probabilities = self._read_only_array(probabilities)
        self._cumulative_probabilities = np.cumsum(self.probabilities)
        self._cumulative_probabilities[-1] = 1.0

        self.domain = np.array([[0.0, 1.0]])
        self._parse_sampler(sampler)
        self.d = component_dimension if not self.return_indicators else component_dimension + 1
        self.range = self._mixture_range()
        super(Mixture, self).__init__()

        self._mean_cache = None
        self._variance_cache = None
        self._standard_deviation_cache = None
        self._covariance_cache = None
        if all(hasattr(component, "mean") for component in self.components):
            self.parameters.append("mean")
        if all(
            hasattr(component, "mean") and hasattr(component, "covariance")
            for component in self.components
        ):
            self.parameters.extend(["variance", "standard_deviation", "covariance"])
        IS_indicators = [isinstance(component, ImportanceSampling)
                         for component in self.components]
        if any(IS_indicators) and not all(IS_indicators):
            raise ParameterError("Either all or none of the components must be importance "+
                                 "sampling measures, but found a mixture of which")
        self.multiple_importance_sampling = all(IS_indicators)
        self.heuristic = BalanceHeuristic() if heuristic is None else heuristic

    @staticmethod
    def _is_direct_component(component):
        # do not support importance sampling inside ProductMeasure
        return not isinstance(component, ProductMeasure) or all(
            not isinstance(marginal, ImportanceSampling) for marginal in component.marginals
        )

    @staticmethod
    def _expanded_range(component):
        bounds = np.asarray(component.range)
        if bounds.shape == (1, 2):
            return np.tile(bounds, (component.d, 1))
        if bounds.shape == (component.d, 2):
            return bounds
        raise DimensionError(
            "Mixture component range must have shape (1, 2) or "
            f"({component.d}, 2)."
        )

    def _mixture_range(self):
        ranges = np.stack(
            [self._expanded_range(component) for component in self.components]
        )
        mix_range = np.column_stack(
            [ranges[..., 0].min(axis=0), ranges[..., 1].max(axis=0)]
        )
        mix_range = mix_range if not self.return_indicators else np.concat([mix_range,np.array([0, len(self.components)-1]).reshape(1,2)], axis=0)
        return mix_range

    def _component_vector(self, component, component_index, statistic):
        try:
            value = getattr(component, statistic)
        except AttributeError as error:
            raise AttributeError(
                f"Mixture component {component_index} "
                f"({type(component).__name__}) does not provide {statistic}."
            ) from error
        value = np.atleast_1d(np.asarray(value, dtype=float))
        if value.shape != (self.d,):
            raise DimensionError(
                f"Mixture component {component_index} "
                f"({type(component).__name__}) {statistic} must have shape "
                f"({self.d},), got {value.shape}."
            )
        return value

    @property
    def mean(self):
        """Return the cached probability-weighted mean of the components.

        Returns:
            float or np.ndarray: Scalar when ``d == 1``; otherwise a read-only
                array of shape ``(d,)``.

        Raises:
            AttributeError: If a component does not provide a mean.
            DimensionError: If a component mean has an incompatible shape.
        """
        if self._mean_cache is None:
            component_means = np.stack(
                [
                    self._component_vector(component, index, "mean")
                    for index, component in enumerate(self.components)
                ]
            )
            mean = np.sum(self.probabilities[:, None] * component_means, axis=0)
            mean = self._read_only_array(mean)
            self._mean_cache = self._scalar_if_univariate(mean)
        return self._mean_cache

    @property
    def covariance(self):
        """Return the cached covariance, including variation between components.

        The total covariance is the probability-weighted sum of component
        covariances and outer products of component mean deviations from the
        mixture mean.

        Returns:
            np.ndarray: Read-only dense matrix of shape ``(d, d)``, including
                ``(1, 1)`` for a univariate mixture.

        Raises:
            AttributeError: If a component lacks a mean or covariance.
            DimensionError: If a component moment has an incompatible shape.
        """
        if self._covariance_cache is None:
            mixture_mean = np.atleast_1d(np.asarray(self.mean))
            _d = self.d if not self.return_indicators else self.d-1
            covariance = np.zeros((_d, _d), dtype=float)
            for index, (probability, component) in enumerate(
                zip(self.probabilities, self.components)
            ):
                component_mean = self._component_vector(component, index, "mean")
                try:
                    component_covariance = component.covariance
                except AttributeError as error:
                    raise AttributeError(
                        f"Mixture component {index} "
                        f"({type(component).__name__}) does not provide covariance."
                    ) from error
                if sparse.issparse(component_covariance):
                    component_covariance = component_covariance.toarray()
                component_covariance = np.atleast_2d(
                    np.asarray(component_covariance, dtype=float)
                )
                expected_shape = (_d, _d)
                if component_covariance.shape != expected_shape:
                    raise DimensionError(
                        f"Mixture component {index} "
                        f"({type(component).__name__}) covariance must have shape "
                        f"{expected_shape}, got {component_covariance.shape}."
                    )
                difference = component_mean - mixture_mean
                covariance += probability * (
                    component_covariance + np.outer(difference, difference)
                )
            self._covariance_cache = self._read_only_array(covariance)
        return self._covariance_cache

    @property
    def variance(self):
        """Return the cached marginal variances from the covariance diagonal.

        Returns:
            float or np.ndarray: Scalar when ``d == 1``; otherwise a read-only
                array of shape ``(d,)``.

        Raises:
            AttributeError: If a component lacks a mean or covariance.
            DimensionError: If a component moment has an incompatible shape.
        """
        if self._variance_cache is None:
            variance = self._read_only_array(np.diag(self.covariance))
            self._variance_cache = self._scalar_if_univariate(variance)
        return self._variance_cache

    @property
    def standard_deviation(self):
        """Return the cached square roots of the marginal variances.

        Returns:
            float or np.ndarray: Scalar when ``d == 1``; otherwise a read-only
                array of shape ``(d,)``.

        Raises:
            AttributeError: If a component lacks a mean or covariance.
            DimensionError: If a component moment has an incompatible shape.
        """
        if self._standard_deviation_cache is None:
            standard_deviation = self._read_only_array(
                np.sqrt(np.atleast_1d(self.variance))
            )
            self._standard_deviation_cache = self._scalar_if_univariate(
                standard_deviation
            )
        return self._standard_deviation_cache

    def _transform(self, x):
        pass_indicators = self.multiple_importance_sampling or self.return_indicators
        x = np.asarray(x, dtype=float)
        sampler_dimension = self.d + 1 if not self.return_indicators else self.d # components dimension + 1 in both cases
        out_dim = sampler_dimension if pass_indicators else self.d
        if x.ndim == 0 or x.shape[-1] != sampler_dimension:
            received = None if x.ndim == 0 else x.shape[-1]
            raise DimensionError(
                f"Mixture expected last axis {sampler_dimension}, got {received}."
            )

        leading_shape = x.shape[:-1]
        flat_x = x.reshape(-1, sampler_dimension)
        selections = np.searchsorted(
            self._cumulative_probabilities, flat_x[:, 0], side="right"
        )
        selections = np.minimum(selections, len(self.components) - 1)
        transformed = np.empty((len(flat_x), out_dim), dtype=float)

        for component_index, component in enumerate(self.components):
            selected = selections == component_index
            if np.any(selected):
                out_slice = slice(0, None) if not pass_indicators else slice(1,None)
                transformed[selected,out_slice] = component._jacobian_transform_r(
                    flat_x[selected, 1:], return_weights=False
                )
        if pass_indicators:
            transformed[:,0] = selections

        return transformed.reshape(*leading_shape, out_dim)

    def _weight_MIS(self, x) -> np.ndarray:
        self.components: list[ImportanceSampling]
        flat_x = x.reshape(-1, self.discrete_distrib.d)
        logpdfs = np.zeros((len(self.components), len(flat_x)), dtype=float)
        target_log_weights = np.log(self.components[0].target._weight(flat_x[:, 1:]))
        for i, evaluating_component in enumerate(self.components):
            logpdfs[i,:] = np.log(evaluating_component.proposal._weight(
                flat_x[:, 1:]
            ))
        # "basic" importance weights
        log_weight = np.empty(flat_x.shape[0], dtype=flat_x.dtype)
        for i in range(len(self.components)):
            log_weight[flat_x[:,0] == i] = -logpdfs[i, flat_x[:,0] == i]
        log_weight += target_log_weights
        # modifiers due to MIS
        log_modifiers = self.heuristic.get_log_modifiers(self.probabilities, flat_x[:,0], logpdfs)
        log_weight = log_weight + log_modifiers
        return np.exp(log_weight)

    def _weight_mixture(self, x):
        flat_x = x.reshape(-1, self.d)
        weight = np.zeros(len(flat_x), dtype=float)
        for probability, component in zip(self.probabilities, self.components):
            component_range = self._expanded_range(component)
            in_support = np.all(
                (flat_x >= component_range[:, 0])
                & (flat_x <= component_range[:, 1]),
                axis=-1,
            )
            if np.any(in_support):
                weight[in_support] += probability * component._weight(
                    flat_x[in_support]
                )
        return weight.reshape(x.shape[:-1])

    def _weight(self, x):
        x = np.asarray(x, dtype=float)
        received = None if x.ndim == 0 else x.shape[-1]
        if self.multiple_importance_sampling:
            if x.ndim == 0 or x.shape[-1] != self.d+1:
                raise DimensionError(
                    f"Mixture expected last axis {self.d+1}, got {received}."
                )
            return self._weight_MIS(x)
        else:
            if x.ndim == 0 or x.shape[-1] != self.d:
                raise DimensionError(
                    f"Mixture expected last axis {self.d}, got {received}."
                )
            return self._weight_mixture(x)

    def _post_process(self, x: np.ndarray) -> np.ndarray:
        if self.multiple_importance_sampling and not self.return_indicators:
            # remove indicators used in MIS
            return x[...,1:]
        else:
            return x

    def _importance_sampling_transform_r(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Return proposal samples and their importance weights."""
        proposal_samples = self._transform(x)
        importance_weights = self._weight(proposal_samples)
        proposal_samples = self._post_process(proposal_samples)
        return proposal_samples, importance_weights

    def spawn(self, s=1, dimensions=None):
        """Spawn mixtures with new outer samplers and the same components.

        Mixture components have fixed output dimensions, so only the current
        output dimension is supported. The spawned outer samplers retain the
        required extra selector coordinate.
        """
        s = int(s)
        if s <= 0:
            raise ParameterError("Must spawn s>0 instances")
        if dimensions is None:
            output_dimensions = np.tile(self.d, s)
        elif isinstance(dimensions, (list, tuple, np.ndarray)):
            output_dimensions = np.array(dimensions, dtype=int)
        else:
            output_dimensions = np.tile(dimensions, s)
        if not (output_dimensions.ndim == 1 and len(output_dimensions) == s):
            raise ParameterError("dimensions must be a length s np.ndarray")
        if np.any(output_dimensions != self.d):
            raise DimensionError(
                "Mixture spawning currently preserves the component dimension."
            )

        sampler_spawns = self.discrete_distrib.spawn(
            s=s, dimensions=np.tile(self.d + 1, s)
        )
        return [self._spawn(sampler, sampler.d) for sampler in sampler_spawns]

    def _spawn(self, sampler, dimension):
        if dimension != self.d + 1:
            raise DimensionError(
                "Mixture spawning currently preserves the component dimension."
            )
        return Mixture(sampler, self.components, self.probabilities)
