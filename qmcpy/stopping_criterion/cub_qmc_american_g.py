from .abstract_stopping_criterion import AbstractStoppingCriterion
from .cub_qmc_net_g import CubQMCNetG
from .cub_qmc_lattice_g import CubQMCLatticeG
from .cub_mc_clt import CubMCCLT
from .cub_qmc_rep_student_t import CubQMCRepStudentT
from ..discrete_distribution import DigitalNetAnyBases, DigitalNetB2, Kronecker, Lattice
from ..discrete_distribution.abstract_discrete_distribution import (
    AbstractDiscreteDistribution,
    AbstractIIDDiscreteDistribution,
)
from ..integrand.abstract_integrand import AbstractIntegrand
from ..integrand.financial_option import _eurogbmprice
from ..true_measure.abstract_true_measure import AbstractTrueMeasure
from ..true_measure.lebesgue import Lebesgue
from ..true_measure.uniform import Uniform
from ..util import ParameterError, ParameterWarning, CubatureWarning
from copy import copy
from typing import Union, Tuple, Any
from time import time
import warnings
import numpy as np


class CubQMCAmericanG(AbstractStoppingCriterion):
    r"""
    American Put Option stopping criterion using Longstaff-Schwartz policy training
    and Quasi-Monte Carlo / Monte Carlo pricing integration.

    Note:
        The tolerances target the price of the fitted policy on the exercise grid.
        The default randomized QMC rule uses a nominal Student-t interval across
        replications. Adaptive stopping does not guarantee its nominal coverage.
        The interval excludes policy training and time discretization errors.
        Default digital-net pricing must randomize the origin (e.g., Sobol `LMS DS`).
        For IID pricing, `data.comb_flags` checks the estimate against both
        endpoints of the final interval. The allowed error at each endpoint is
        `max(abs_tol, rel_tol * abs(endpoint))`.
        For an unrestricted put with no early exercise decisions, an upper
        bound below the European price sets `data.comb_flags` to False. For a policy
        that can exercise early, this flags possible suboptimal exercise. A zero IID
        interval also sets `data.comb_flags` to False when the European price is positive.

    Examples:
        >>> from qmcpy import FinancialOption, IIDStdUniform, Lattice, Sobol, CubQMCAmericanG
        >>> opt = FinancialOption(Sobol(10, seed=7), option="AMERICAN", call_put="PUT")
        >>> sc = CubQMCAmericanG(opt, abs_tol=0.05, n_train=2**11)
        >>> solution, data = sc.integrate()
        >>> solution
        array(9.19720676)
        >>> data  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        Data (Data)
            solution        9.197
            comb_bound_low  9.172
            comb_bound_high 9.223
            comb_bound_diff 0.051
            comb_flags      1
            n_total         32768
            n               32768
            n_rep           2^(10)
            time_integrate  ...
        CubQMCAmericanG (AbstractStoppingCriterion)
            abs_tol         0.050
            rel_tol         0
            n_init          2^(10)
            n_limit         2^(30)
            n_train         2^(11)
        FinancialOption (AbstractIntegrand)
            option          AMERICAN
            call_put        PUT
            volatility      2^(-1)
            start_price     30
            strike_price    35
            interest_rate   0
            t_final         1
        GeometricBrownianMotion (AbstractTrueMeasure)
            time_vec        [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1. ]
            drift           0
            diffusion       2^(-2)
            mean_gbm        [30. 30. 30. 30. 30. 30. 30. 30. 30. 30.]
            covariance_gbm  [[ 22.784  22.784  22.784 ...  22.784  22.784  22.784]
                             [ 22.784  46.144  46.144 ...  46.144  46.144  46.144]
                             [ 22.784  46.144  70.096 ...  70.096  70.096  70.096]
                             ...
                             [ 22.784  46.144  70.096 ... 199.262 199.262 199.262]
                             [ 22.784  46.144  70.096 ... 199.262 227.09  227.09 ]
                             [ 22.784  46.144  70.096 ... 199.262 227.09  255.623]]
            decomp_type     PCA
        DigitalNetB2 (AbstractLDDiscreteDistribution)
            d               10
            replications    2^(5)
            randomize       LMS DS
            gen_mats_source joe_kuo.6.21201.txt
            order           RADICAL INVERSE
            t               63
            alpha           1
            n_limit         2^(32)
            entropy         7

        With explicit replications

        >>> opt_rep = FinancialOption(Lattice(10, seed=7, replications=16), option="AMERICAN", call_put="PUT")
        >>> sc_rep = CubQMCAmericanG(opt_rep, abs_tol=0.05, n_train=2**11)
        >>> solution_rep, data_rep = sc_rep.integrate()
        >>> solution_rep
        array(9.20030919)
        >>> data_rep  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        Data (Data)
            solution        9.200
            comb_bound_low  9.169
            comb_bound_high 9.232
            comb_bound_diff 0.063
            comb_flags      1
            n_total         16384
            n               16384
            n_rep           2^(10)
            time_integrate  ...
        CubQMCAmericanG (AbstractStoppingCriterion)
            abs_tol         0.050
            rel_tol         0
            n_init          2^(10)
            n_limit         2^(30)
            n_train         2^(11)
        FinancialOption (AbstractIntegrand)
            option          AMERICAN
            call_put        PUT
            volatility      2^(-1)
            start_price     30
            strike_price    35
            interest_rate   0
            t_final         1
        GeometricBrownianMotion (AbstractTrueMeasure)
            time_vec        [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1. ]
            drift           0
            diffusion       2^(-2)
            mean_gbm        [30. 30. 30. 30. 30. 30. 30. 30. 30. 30.]
            covariance_gbm  [[ 22.784  22.784  22.784 ...  22.784  22.784  22.784]
                             [ 22.784  46.144  46.144 ...  46.144  46.144  46.144]
                             [ 22.784  46.144  70.096 ...  70.096  70.096  70.096]
                             ...
                             [ 22.784  46.144  70.096 ... 199.262 199.262 199.262]
                             [ 22.784  46.144  70.096 ... 199.262 227.09  227.09 ]
                             [ 22.784  46.144  70.096 ... 199.262 227.09  255.623]]
            decomp_type     PCA
        Lattice (AbstractLDDiscreteDistribution)
            d               10
            replications    2^(4)
            randomize       SHIFT
            gen_vec_source  kuo.lattice-33002-1024-1048576.9125.txt
            order           RADICAL INVERSE
            n_limit         2^(20)
            entropy         7

        With IID sampling

        >>> opt_iid = FinancialOption(IIDStdUniform(10, seed=7), option="AMERICAN", call_put="PUT")
        >>> sc_iid = CubQMCAmericanG(opt_iid, abs_tol=0.1, n_train=2**11)
        >>> solution_iid, data_iid = sc_iid.integrate()
        >>> round(float(solution_iid), 6)
        9.240278
        >>> data_iid  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        Data (Data)
            solution        9.240
            bound_low       9.140
            bound_high      9.340
            bound_diff      0.200
            n_total         66311
            time_integrate  ...
        CubQMCAmericanG (AbstractStoppingCriterion)
            abs_tol         0.100
            rel_tol         0
            n_init          2^(10)
            n_limit         2^(30)
            n_train         2^(11)
        FinancialOption (AbstractIntegrand)
            option          AMERICAN
            call_put        PUT
            volatility      2^(-1)
            start_price     30
            strike_price    35
            interest_rate   0
            t_final         1
        GeometricBrownianMotion (AbstractTrueMeasure)
            time_vec        [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1. ]
            drift           0
            diffusion       2^(-2)
            mean_gbm        [30. 30. 30. 30. 30. 30. 30. 30. 30. 30.]
            covariance_gbm  [[ 22.784  22.784  22.784 ...  22.784  22.784  22.784]
                             [ 22.784  46.144  46.144 ...  46.144  46.144  46.144]
                             [ 22.784  46.144  70.096 ...  70.096  70.096  70.096]
                             ...
                             [ 22.784  46.144  70.096 ... 199.262 199.262 199.262]
                             [ 22.784  46.144  70.096 ... 199.262 227.09  227.09 ]
                             [ 22.784  46.144  70.096 ... 199.262 227.09  255.623]]
            decomp_type     PCA
        IIDStdUniform (AbstractIIDDiscreteDistribution)
            d               10
            replications    1
            entropy         7
    """

    def __init__(
        self,
        integrand: AbstractIntegrand,
        abs_tol: Union[None, float] = None,
        rel_tol: Union[None, float] = None,
        n_init: Union[None, int] = None,
        n_limit: Union[None, int] = None,
        n_train: int = 2**12,
        training_discrete_distrib: Union[None, AbstractDiscreteDistribution] = None,
        stopping_criterion: Union[None, type, AbstractStoppingCriterion] = None,
        **kwargs: dict
    ) -> None:
        r"""Initialize the CubQMCAmericanG stopping criterion.

        Args:
            integrand (AbstractIntegrand): FinancialOption instance with option="AMERICAN".
            abs_tol (Union[None, float]): Absolute pricing tolerance. Defaults to 0.01.
            rel_tol (Union[None, float]): Relative pricing tolerance. Defaults to 0.
            n_init (Union[None, int]): Initial pricing samples per replication. Defaults to `2**10`.
            n_limit (Union[None, int]): Total pricing sample limit. For QMC, use a
                power of two covering the first batch across all replications.
                Defaults to `2**30`.
            n_train (int): Training paths per training replication.
            training_discrete_distrib (Union[None, AbstractDiscreteDistribution]): Discrete distribution
                used to generate training paths for the LSM regression. If None, defaults to an
                independent spawn of integrand.discrete_distrib. A supplied sampler must
                use a stream independent of pricing.
            stopping_criterion (Union[None, type, AbstractStoppingCriterion]): Custom stopping criterion
                class or instance for pricing. An instance supplies its own settings.
            **kwargs (dict): Extra keyword arguments passed to the pricing stopping criterion.
        """
        self.abs_tol = 1e-2 if abs_tol is None else abs_tol
        self.rel_tol = 0.0 if rel_tol is None else rel_tol
        self.n_init = 2**10 if n_init is None else n_init
        self.n_limit = 2**30 if n_limit is None else n_limit
        if isinstance(n_train, bool) or not isinstance(n_train, (int, np.integer)) or n_train <= 0:
            raise ParameterError("n_train must be a positive integer")
        self.n_train = int(n_train)
        self.stopping_criterion_custom = stopping_criterion
        self.inner_kwargs = kwargs

        self.integrand = integrand
        self.true_measure = self.integrand.true_measure
        self.discrete_distrib = self.integrand.discrete_distrib

        if getattr(self.integrand, "option", None) != "AMERICAN":
            raise ParameterError(
                "CubQMCAmericanG requires a FinancialOption with option='AMERICAN'"
            )
        if stopping_criterion is None and isinstance(self.discrete_distrib, (DigitalNetB2, DigitalNetAnyBases)):
            if self.discrete_distrib.randomize in ("FALSE", "LMS"):
                raise ParameterError("Default digital-net pricing must randomize the origin, e.g. 'LMS DS'")
        if (
            stopping_criterion is None
            and isinstance(self.discrete_distrib, Kronecker)
            and (self.discrete_distrib.input_shift is not None or self.discrete_distrib.randomize == "FALSE")
        ):
            raise ParameterError("Default Kronecker pricing requires independent random shifts")

        self.training_discrete_distrib = training_discrete_distrib
        if self.training_discrete_distrib is not None:
            if training_discrete_distrib is self.discrete_distrib:
                raise ParameterError("Training and pricing require independent samplers")
            if not isinstance(self.training_discrete_distrib, AbstractDiscreteDistribution):
                raise ParameterError(
                    "training_discrete_distrib must be an instance of AbstractDiscreteDistribution"
                )
            if self.training_discrete_distrib.d != self.integrand.d:
                raise ParameterError(
                    f"training_discrete_distrib dimension ({self.training_discrete_distrib.d}) "
                    f"must match integrand dimension ({self.integrand.d})"
                )

        if stopping_criterion is not None:
            is_valid_sc_class = isinstance(stopping_criterion, type) and issubclass(
                stopping_criterion, AbstractStoppingCriterion
            )
            is_valid_sc_instance = isinstance(
                stopping_criterion, AbstractStoppingCriterion
            )
            if not (is_valid_sc_class or is_valid_sc_instance):
                raise ParameterError(
                    "stopping_criterion must be None, an AbstractStoppingCriterion "
                    "subclass, or an AbstractStoppingCriterion instance"
                )
            if is_valid_sc_instance:
                if stopping_criterion.integrand is not self.integrand:
                    raise ParameterError(
                        "stopping_criterion instance must use the same integrand; "
                        "pass a stopping criterion class to create a new instance"
                    )
                conflicting = []
                for param, value in (
                    ("abs_tol", abs_tol), ("rel_tol", rel_tol), ("n_init", n_init), ("n_limit", n_limit)
                ):
                    if hasattr(stopping_criterion, param):
                        sc_val = getattr(stopping_criterion, param)
                        setattr(self, param, sc_val)
                        if value is not None and sc_val != value:
                            conflicting.append(
                                f"{param} (CubQMCAmericanG: {value}, stopping_criterion: {sc_val})"
                            )
                if conflicting:
                    warnings.warn(
                        "Conflicting input values detected between CubQMCAmericanG and the provided "
                        f"stopping_criterion instance: {', '.join(conflicting)}. "
                        "The stopping_criterion instance values will be used.",
                        ParameterWarning,
                    )
            is_cone_criterion = (
                is_valid_sc_class
                and issubclass(stopping_criterion, (CubQMCNetG, CubQMCLatticeG))
            ) or isinstance(stopping_criterion, (CubQMCNetG, CubQMCLatticeG))
            if is_cone_criterion:
                warnings.warn(
                    "CubQMCNetG and CubQMCLatticeG assume integrand smoothness and may "
                    "underestimate integration error on discontinuous American option "
                    "payoffs; CubQMCRepStudentT with replications is recommended.",
                    CubatureWarning,
                )

        self.parameters = [
            "abs_tol",
            "rel_tol",
            "n_init",
            "n_limit",
            "n_train",
        ]
        if self.training_discrete_distrib is not None:
            self.parameters.append("training_discrete_distrib")

        super(CubQMCAmericanG, self).__init__(
            allowed_distribs=[AbstractDiscreteDistribution],
            allow_vectorized_integrals=False,
        )

    @staticmethod
    def _sampler_dimension(distrib: AbstractDiscreteDistribution):
        if hasattr(distrib, "dvec") and not np.array_equal(
            distrib.dvec, np.arange(distrib.d)
        ):
            return distrib.dvec
        return distrib.d

    def _make_replicated_sampler(
        self, distrib: AbstractDiscreteDistribution, replications: int = 32
    ) -> AbstractDiscreteDistribution:
        dim = self._sampler_dimension(distrib)
        if isinstance(distrib, DigitalNetB2):
            return DigitalNetB2(
                dimension=dim,
                replications=replications,
                seed=distrib._base_seed,
                randomize=distrib.randomize,
                generating_matrices=distrib.input_generating_matrices,
                order=distrib.order,
                t=distrib.input_t,
                alpha=distrib.alpha,
                msb=distrib.input_msb,
                _verbose=False,
            )
        if isinstance(distrib, Kronecker):
            return Kronecker(
                dimension=dim, replications=replications, seed=distrib._base_seed,
                randomize=distrib.randomize, generating_vector=distrib.input_generating_vector,
            )
        if isinstance(distrib, Lattice):
            return Lattice(
                dimension=dim,
                replications=replications,
                seed=distrib._base_seed,
                randomize=distrib.randomize,
                generating_vector=distrib.input_generating_vector,
                order=distrib.order,
                m_max=distrib.input_m_max,
            )
        if hasattr(distrib, "input_bases_generating_matrices"):
            return type(distrib)(
                dimension=dim,
                replications=replications,
                seed=distrib._base_seed,
                randomize=distrib.randomize,
                bases_generating_matrices=distrib.input_bases_generating_matrices,
                t=distrib.input_t,
                alpha=distrib.alpha,
                n_lim=distrib.n_limit,
                warn=distrib.warn,
            )
        return type(distrib)(
            dimension=dim,
            replications=replications,
            seed=distrib._base_seed,
        )

    @classmethod
    def _with_discrete_distrib(
        cls,
        sampler: Union[AbstractDiscreteDistribution, AbstractTrueMeasure],
        leaf_distrib: AbstractDiscreteDistribution,
    ) -> Union[AbstractDiscreteDistribution, AbstractTrueMeasure]:
        if isinstance(sampler, AbstractDiscreteDistribution):
            return leaf_distrib
        if hasattr(sampler, "proposal") and hasattr(sampler, "target"):
            return type(sampler)(
                target=cls._with_discrete_distrib(sampler.target, leaf_distrib),
                proposal=cls._with_discrete_distrib(sampler.proposal, leaf_distrib),
            )
        child = (
            leaf_distrib
            if sampler.transform is sampler
            else cls._with_discrete_distrib(sampler.transform, leaf_distrib)
        )
        return sampler._spawn(child, child.d)

    @classmethod
    def _is_unit_uniform_sampler(
        cls, sampler: Union[AbstractDiscreteDistribution, AbstractTrueMeasure]
    ) -> bool:
        if isinstance(sampler, AbstractDiscreteDistribution):
            return True
        if isinstance(sampler, (Uniform, Lebesgue)):
            eff = sampler.effective_range
            if eff is None:
                return False
            bounds = sampler._broadcast_box(eff, sampler.d)
            if bounds is None or not np.all(bounds == [0.0, 1.0]):
                return False
            if sampler.transform is sampler:
                return True
            return cls._is_unit_uniform_sampler(sampler.transform)
        return False

    def _select_inner_stopping_criterion(self):
        sc_kwargs = dict(
            abs_tol=self.abs_tol,
            rel_tol=self.rel_tol,
            n_init=self.n_init,
            n_limit=self.n_limit,
            **self.inner_kwargs,
        )
        if self.stopping_criterion_custom is not None:
            if isinstance(self.stopping_criterion_custom, type):
                return self.stopping_criterion_custom(self.integrand, **sc_kwargs)
            if self.stopping_criterion_custom.integrand is not self.integrand:
                raise ParameterError(
                    "stopping_criterion instance must use the same integrand; "
                    "pass a stopping criterion class to create a new instance"
                )
            return self.stopping_criterion_custom

        distrib = self.discrete_distrib
        if isinstance(distrib, AbstractIIDDiscreteDistribution):
            if not distrib.no_replications:
                if distrib.replications > 1:
                    warnings.warn(
                        "CubMCCLT uses one IID pricing stream and ignores the requested "
                        "replications.", ParameterWarning, stacklevel=2,
                    )
                unrep = type(distrib)(
                    dimension=self._sampler_dimension(distrib),
                    seed=distrib._base_seed,
                )
                pricing_sampler = self._with_discrete_distrib(
                    self.integrand.sampler, unrep
                )
                pricing_integrand = self.integrand._spawn(None, pricing_sampler)
                pricing_integrand.betas = self.integrand.betas
                return CubMCCLT(pricing_integrand, **sc_kwargs)
            return CubMCCLT(self.integrand, **sc_kwargs)
        if distrib.replications > 1:
            return CubQMCRepStudentT(self.integrand, **sc_kwargs)
        try:
            replicated_sampler = self._make_replicated_sampler(distrib, replications=32)
        except Exception as exc:
            raise ParameterError(
                "Could not construct 32 independent replications for default "
                "CubQMCRepStudentT pricing; pass a replicated distribution or an "
                "explicit stopping_criterion."
            ) from exc
        pricing_sampler = self._with_discrete_distrib(
            self.integrand.sampler, replicated_sampler
        )
        pricing_integrand = self.integrand._spawn(None, pricing_sampler)
        pricing_integrand.betas = self.integrand.betas
        return CubQMCRepStudentT(pricing_integrand, **sc_kwargs)

    def integrate(self, resume: Union[None, object] = None) -> Tuple[float, Any]:
        """
        Retrain the Longstaff-Schwartz exercise policy and integrate its payoff.

        Args:
            resume (Union[None, object]): Not supported by this stopping criterion.
                Defaults to None.

        Returns:
            Tuple[float, Any]: Estimated price and data. `data.integrand` retains this
                fit. `data.n_train` counts training paths per replication and
                `data.n_train_total` counts all fitted paths.
        """
        t_start = time()
        trace = self._make_trace_logger()
        if resume is not None:
            raise ParameterError("CubQMCAmericanG does not support resume.")

        # Step 1: LSM Policy Training Phase
        t_train_start = time()
        if self.training_discrete_distrib is not None:
            training_sampler = self.training_discrete_distrib
        elif isinstance(self.discrete_distrib, AbstractIIDDiscreteDistribution):
            training_sampler = type(self.discrete_distrib)(
                dimension=self.discrete_distrib.d,
                seed=self.discrete_distrib._base_seed.spawn(1)[0],
            )
        else:
            training_sampler = self.discrete_distrib.spawn(1)[0]

        training_gbm = self._with_discrete_distrib(self.true_measure, training_sampler)
        training_paths = training_gbm.gen_samples(self.n_train)
        self.integrand.train_american_policy(training_paths)
        time_train = time() - t_train_start

        # Step 2: Frozen-Policy Pricing Phase via selected inner stopping criterion
        inner_sc = self._select_inner_stopping_criterion()
        if isinstance(inner_sc, (CubQMCRepStudentT, CubQMCNetG, CubQMCLatticeG)):
            first_batch = inner_sc.n_init * inner_sc.discrete_distrib.replications
            if not first_batch <= inner_sc.n_limit <= self.n_limit:
                raise ParameterError("Use a power of two for n_limit covering all first-batch replications")
        solution, data = inner_sc.integrate()

        # Apply the time-zero exercise choice to both the price and its interval.
        now = max(self.integrand.strike_price - self.integrand.start_price, 0.0)
        if now > solution:
            solution = (
                np.full_like(solution, now)
                if isinstance(solution, np.ndarray)
                else float(now)
            )
            data.solution = solution
        if hasattr(data, "comb_bound_low") and data.comb_bound_low < now:
            low = data.comb_bound_low = np.maximum(data.comb_bound_low, now)
            high = data.comb_bound_high = np.maximum(data.comb_bound_high, now)
            data.comb_bound_diff = high - low
            if hasattr(inner_sc, "error_fun"):
                # Clipping can leave the estimate off center. Check both endpoints.
                tol = (inner_sc.abs_tol, inner_sc.rel_tol)
                data.comb_flags = np.asarray(
                    np.isfinite(high)
                    & (solution - low <= inner_sc.error_fun(low, *tol))
                    & (high - solution <= inner_sc.error_fun(high, *tol))
                )
        if hasattr(data, "bound_low") and data.bound_low < now:
            data.bound_low = np.maximum(data.bound_low, now)
            data.bound_high = np.maximum(data.bound_high, now)
            data.bound_diff = data.bound_high - data.bound_low
            data.bound_half_width = data.bound_diff / 2

        if isinstance(inner_sc, CubMCCLT) and not hasattr(data, "comb_flags"):
            bounds = np.array([data.bound_low, data.bound_high])
            data.comb_flags = np.asarray(
                np.all(np.isfinite(bounds))
                and np.all(
                    np.abs(solution - bounds)
                    <= np.maximum(inner_sc.abs_tol, inner_sc.rel_tol * np.abs(bounds))
                )
            )

        # With no exercise decisions, waiting to maturity is the European payoff.
        if (
            self._is_unit_uniform_sampler(self.integrand.sampler)
            and self.integrand.call_put == "PUT"
            and self.integrand.start_price > 0
            and self.integrand.strike_price > 0
            and self.integrand.volatility > 0
            and self.integrand.t_final > 0
        ):
            _, euro_put = _eurogbmprice(
                self.integrand.start_price,
                self.integrand.interest_rate,
                self.integrand.t_final,
                self.integrand.volatility,
                self.integrand.strike_price,
            )
            euro_put = float(euro_put)
            upper_bound = (
                data.comb_bound_high
                if hasattr(data, "comb_bound_high")
                else getattr(data, "bound_high", None)
            )
            below_euro = upper_bound is not None and float(np.max(upper_bound)) < euro_put
            if self.integrand.d > 1:
                data.european_put_bound = euro_put
                data.policy_below_european_bound = bool(below_euro)
            if below_euro and all(beta is None for beta in self.integrand.betas):
                data.comb_flags = np.asarray(False)
                warnings.warn(
                    "The pricing interval lies below the analytical European put value "
                    "for a policy that waits until maturity.", CubatureWarning,
                )
            elif below_euro and isinstance(inner_sc, CubMCCLT) and upper_bound == 0:
                data.comb_flags = np.asarray(False)
                warnings.warn(
                    "The IID pricing interval is zero for an unrestricted put with "
                    "positive payoff probability.", CubatureWarning,
                )
            elif below_euro:
                warnings.warn(
                    f"The fitted policy's upper bound ({float(np.max(upper_bound)):.6g}) "
                    f"is below the European put value ({euro_put:.6g}). Consider increasing n_train.",
                    ParameterWarning,
                )

        # Step 3: Attach training metadata and finalize
        if hasattr(data, "comb_flags"):
            data.flags_indv = self.integrand.dependency(data.comb_flags)
            data.compute_flags = ~data.flags_indv
        data.n_train = self.n_train
        data.n_train_total = self.n_train * training_sampler.replications
        data.time_train = time_train
        data.betas = self.integrand.betas
        data.stopping_crit = self

        self._set_elapsed_time(data, time() - t_start)
        trace.iteration(data)
        pricing_objects = (data.integrand, data.true_measure, data.discrete_distrib)
        self._finalize_integration_data(data, time() - t_start)
        data.integrand, data.true_measure, data.discrete_distrib = pricing_objects
        if data.integrand is self.integrand:
            # Retraining replaces betas. Bind the payoff to this fit's copy.
            data.integrand = copy(self.integrand)
            data.integrand.payoff = data.integrand.payoff_american_put
        trace.finalize()

        return solution, data

    def set_tolerance(
        self,
        abs_tol: Union[None, float] = None,
        rel_tol: Union[None, float] = None,
        rmse_tol: Union[None, float] = None,
    ) -> None:
        """
        Set error tolerances for the stopping criterion.

        Args:
            abs_tol (Union[None, float]): Absolute error tolerance.
                Defaults to None.
            rel_tol (Union[None, float]): Relative error tolerance.
                Defaults to None.
            rmse_tol (Union[None, float]): RMSE error tolerance (not supported).
                Defaults to None.
        """
        if rmse_tol is not None:
            raise ParameterError("rmse_tol not supported by this stopping criterion.")
        if abs_tol is not None:
            self.abs_tol = abs_tol
        if rel_tol is not None:
            self.rel_tol = rel_tol
        if isinstance(self.stopping_criterion_custom, AbstractStoppingCriterion):
            self.stopping_criterion_custom.set_tolerance(
                abs_tol=abs_tol, rel_tol=rel_tol
            )
