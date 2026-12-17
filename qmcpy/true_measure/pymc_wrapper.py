# SOME CODE IN THIS MODULE IS ADAPTED FROM PyMC:
###############################################
#   Copyright 2024 - present The PyMC Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
#   MIT License
#
#   Copyright (c) 2021-2022 aesara-devs
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
##################################################
from typing import cast, Sequence, Mapping, Union

from .abstract_true_measure import AbstractTrueMeasure, _clip_unit_interval
from ..util import DimensionError, ParameterError
from ..discrete_distribution.abstract_discrete_distribution import (
    AbstractDiscreteDistribution,
)
from ..discrete_distribution import DigitalNetB2

import numpy as np
import warnings
from copy import copy, deepcopy

import pymc
import pytensor
import pytensor.tensor as pt
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.basic import Variable, Constant
from pytensor.graph.rewriting.basic import GraphRewriter, NodeRewriter
from pytensor.graph.traversal import ancestors
from pytensor.tensor.variable import TensorVariable

from pymc.logprob.abstract import MeasurableOp, _icdf
from pymc.logprob.basic import _find_unallowed_rvs_in_graph
from pymc.logprob.utils import get_related_valued_nodes
from pymc.pytensorf import PointFunc, replace_vars_in_graphs, Function
from pymc.model.transform.conditioning import remove_value_transforms
from pymc import Model
from pymc.distributions.transforms import Ordered, ZeroSumTransform, ChainedTransform

if int(pymc.__version__.split('.')[0]) != 6:
    raise ImportError(
        f"PyMC {pymc.__version__} is unsupported; PyMCWrapper requires PyMC 6.",
        name="pymc",
    )

_unsupported_transforms = (Ordered, ZeroSumTransform)
def _raise_on_unsupported_transform(rv, transform):
    if isinstance(transform, ChainedTransform):
        [_raise_on_unsupported_transform(rv, _t) for _t in transform.transform_list]
    if any([isinstance(transform, _t) for _t in _unsupported_transforms]):
        raise ValueError(f"PyMCWrapper: model contains unsupported transform {transform.name} in the {rv.name} random variable.")
###### based on `observe` from pymc model/transform/conditioning

def hide( ## tongue in cheek, opposite of `observe`
    model: Model,
) -> Model:
    """Convert ALL observed RVs to free RVs.

    Args:
        model (Model): PyMC Model

    Returns:
        new_model (Model): PyMC model
            A distinct PyMC model with all variables free.

    Examples:

        >>> import pymc as pm
        >>> with pm.Model() as m:
        ...     x = pm.Normal("x")
        ...     y = pm.Normal("y", x)
        ...     z = pm.Normal("z", y, observed=1.0)

        >>> m_new = hide(m)
        >>> [rv.name for rv in m.observed_RVs]
        ['z']
        >>> [rv.name for rv in m_new.observed_RVs]
        []

    """
    model = copy(model)
    observed = model.observed_RVs
    model.rvs_to_values = {rv: v for rv, v in model.rvs_to_values.items() if rv not in observed}
    model.rvs_to_transforms = {rv: t for rv, t in model.rvs_to_transforms.items() if rv not in observed}
    model.observed_RVs = []
    return model

###### based on `conditional_logp` and `transformed_conditional_logp` from pymc logprob/basic.py
def conditional_icdf(
    rv_values: dict[Variable, Variable],
    warn_rvs: bool=True,
    ir_rewriter: Union[GraphRewriter, None] = None,
    extra_rewrites: Union[GraphRewriter ,NodeRewriter, None] = None,
    **kwargs: Mapping,
) -> dict[Variable, Variable]:
    r"""Create a map between variables and conditional icdfs

    The `rv_values` dictionary specifies a joint probability graph defined by
    pairs of random variables and respective measure-space input parameters

    For example, consider the following

    .. code-block:: python

        import pytensor.tensor as pt

        sigma2_rv = pt.random.invgamma(0.5, 0.5)
        Y_rv = pt.random.normal(0, pt.sqrt(sigma2_rv))

    This graph for ``Y_rv`` is equivalent to the following hierarchical model:

    .. math::

        $$\sigma^2 \sim& \operatorname{InvGamma}(0.5, 0.5) \\
        Y \sim& \operatorname{N}(0, \sigma^2)$$

    If we create a value variable for ``u_rv``, i.e. ``u_vv = pt.scalar("u")``,
    the graph of ``conditional_icdf({Y_rv: u_vv})`` is equivalent to the
    conditional icdf :math:`p^{-1}_{Y \mid \sigma^2}(u \mid s^2)`, with a stochastic
    ``sigma2_rv``.

    If we specify a value variable for ``sigma2_rv``, i.e.
    ``u2_vv = pt.scalar("u2")``, then ``conditional_icdf({Y_rv: u_vv, sigma2_rv: u2_vv})``
    yields the conditional icdf of the two variables.

    Args:
        rv_values (dict[Variable, Variable]):
            A ``dict`` of variables that maps stochastic elements
            (e.g. `RandomVariable`\s) to symbolic `Variable`\s representing conditional probability
            values in a joint icdf
        warn_rvs (bool): default True
            When ``True``, issue a warning when a `RandomVariable` is found in
            the logp graph and doesn't have a corresponding value variable specified in
            `rv_values`.
        ir_rewriter (Union[GraphRewriter, None]):
            Rewriter that produces the intermediate representation of Measurable Variables.
        extra_rewrites (Union[GraphRewriter ,NodeRewriter, None]):
            Extra rewrites to be applied (e.g. reparameterizations, transforms,
            etc.),
        **kwargs (Mapping): other compilation related arguments

    Returns:
        values_to_icdf (dict[Variable, Variable]):
            A ``dict`` that maps each value variable to the conditional icdf term derived
            from the respective `RandomVariable`.

    """
    fgraph: FunctionGraph = pymc.logprob.rewriting.construct_ir_fgraph(rv_values, ir_rewriter=ir_rewriter)

    if extra_rewrites is not None:
        extra_rewrites.rewrite(fgraph)

    # Walk the graph from its inputs to its outputs and construct the
    # icdf
    replacements = {}

    # To avoid cloning the value variables (or ancestors of value variables),
    # we map them to themselves in the `replacements` `dict`
    # (i.e. entries already existing in `replacements` aren't cloned)
    replacements.update(
        {v: v for v in ancestors(rv_values.values()) if not isinstance(v, Constant)}
    )

    # Walk the graph from its inputs to its outputs and construct the
    # icdf
    values_to_icdf = {}
    original_values = tuple(rv_values.values())

    for node in fgraph.toposort():
        if not isinstance(node.op, MeasurableOp):
            continue

        valued_nodes = get_related_valued_nodes(fgraph, node)

        if not valued_nodes:
            continue

        node_rvs = [valued_var.inputs[0] for valued_var in valued_nodes]
        node_values = [valued_var.inputs[1] for valued_var in valued_nodes]
        node_output_idxs = [
            fgraph.outputs.index(valued_var.outputs[0]) for valued_var in valued_nodes
        ]

        # Replace `RandomVariable`s in the inputs with value variables.
        # Also, store the results in the `replacements` map for the nodes that follow.
        for node_rv, node_value in zip(node_rvs, node_values):
            replacements[node_rv] = node_value

        remapped_vars = replace_vars_in_graphs(
            graphs=node_values + list(node.inputs),
            replacements=replacements,
        )
        node_values = remapped_vars[: len(node_values)]
        node_inputs = remapped_vars[len(node_values) :]

        node_icdfs = [_icdf(
            node.op,
            node_value,
            *node_inputs,
            **kwargs,
        ) for node_value in node_values]

        # add the result of the icdf (sample value) to the replacements
        # for later (dependent) nodes
        for node_rv, node_icdf in zip(node_rvs, node_icdfs):
            replacements[node_rv] = node_icdf

        for node_output_idx, node_value, node_icdf in zip(
            node_output_idxs, node_values, node_icdfs
        ):
            original_value = original_values[node_output_idx]

            if original_value.name:
                node_icdf.name = f"{original_value.name}_icdf"

            if original_value in values_to_icdf:
                raise ValueError(
                    f"More than one icdf term was assigned to the value var {original_value}"
                )

            values_to_icdf[original_value] = node_icdf

    missing_value_terms = set(original_values) - set(values_to_icdf)
    if missing_value_terms:
        raise RuntimeError(
            f"The icdf terms of the following value variables could not be derived: {missing_value_terms}"
        )

    # Ensure same order as input
    icdfs = pymc.logprob.rewriting.cleanup_ir(tuple(values_to_icdf[v] for v in original_values))

    if warn_rvs:
        rvs_in_icdf_expressions = _find_unallowed_rvs_in_graph(icdfs)
        if rvs_in_icdf_expressions:
            warnings.warn(
                f"Random variables detected in the icdf graph: {rvs_in_icdf_expressions}.\n"
                "This can happen when not all random variables have a corresponding value variable.",
                UserWarning,
            )

    return dict(zip(original_values, icdfs))

def transformed_conditional_icdf(
    rvs: Sequence[Variable],
    *,
    rvs_to_values: dict[Variable, Variable],
    rvs_to_transforms: dict[Variable, Variable],
    **kwargs,
) -> list[Variable]:
    """Thin wrapper around conditional_icdf, which applies transforms to samples.

    This helper will only return the subset of logprob terms corresponding to `rvs`.
    All rvs_to_values and rvs_to_transforms mappings are required.

    Args:
       rvs (Sequence[Variable]):
       rvs_to_values (dict[Variable, Variable]):
       rvs_to_transforms (dict[Variable, Variable]):
       **kwargs:

    Returns:
       icdf_terms_list (list[Variable]):
    """
    kwargs.setdefault("warn_rvs", False)
    temp_icdf_terms = conditional_icdf(
        rvs_to_values,
        **kwargs,
    )

    # The function returns the icdf for every single value term we provided to it.
    # This includes the extra values we plugged in above, so we filter those we
    # actually wanted in the same order they were given in.
    # Then, we apply transforms
    icdf_terms = {}
    for rv in rvs:
        value_var = rvs_to_values[rv]
        transform = rvs_to_transforms.get(rv, None)
        if transform is None:
            icdf_terms[value_var] = temp_icdf_terms[value_var]
        else:
            transform_inputs = replace_vars_in_graphs(
                graphs=list(rv.owner.inputs),
                replacements={
                    parent_rv: temp_icdf_terms[parent_value]
                    for parent_rv, parent_value in rvs_to_values.items()
                },
            )
            icdf_terms[value_var] = transform.forward(
                temp_icdf_terms[value_var], *transform_inputs
            )

    icdf_terms_list = list(icdf_terms.values())

    rvs_in_icdf_expressions = _find_unallowed_rvs_in_graph(icdf_terms_list)
    if rvs_in_icdf_expressions:
        raise ValueError(
            f"Random variables detected in the icdf graph: {rvs_in_icdf_expressions}.\n"
            "This can happen when mixing variables from different models, "
            "or when CustomDist logp or Interval transform functions reference nonlocal variables."
        )

    return icdf_terms_list

######## based on functions from pymc model/core.py
def icdf(
        model: Model,
        vars: Union[Variable, Sequence[Variable], None] = None,
    ) -> Union[Variable, list[Variable]]:
    """Elemwise log-probability of the model.

    On frozen models the returned graph is memoized (keyed on the arguments), so
    repeated calls return the same object and ``compile_fn`` can reuse a compiled
    function. Do not mutate it in place.

    Args:
        model (Model): pymc Model
        vars (Union[Variable, Sequence[Variable], None]): list of random variables, optional
            Compute the gradient with respect to those variables. If None, use all
            free and observed random variables in model.

    Returns:
        icdf (Union[Variable, list[Variable]]): icdf graph(s) 
    """
    varlist: list[TensorVariable]
    if vars is None:
        varlist = model.free_RVs + model.observed_RVs
    elif not isinstance(vars, list | tuple):
        varlist = [vars]
    else:
        varlist = cast(list[TensorVariable], vars)

    # We need to remember rv original order so that we can merge them together in the same order at the end
    rvs = []
    rv_order = []
    for i, var in enumerate(varlist):
        rv = model.values_to_rvs.get(var, var)
        if rv in model.basic_RVs:
            rvs.append(rv)
            rv_order.append(i)
        else:
            raise ValueError(
                f"Requested variable {var} not found among the model variables"
            )

    rv_icdfs: list[TensorVariable] = []
    if rvs:
        rv_icdfs = transformed_conditional_icdf(
            rvs=rvs,
            rvs_to_values=model.rvs_to_values,
            rvs_to_transforms=model.rvs_to_transforms,
        )

    icdf_factors = [None] * len(varlist)
    for icdf_order, _icdf in zip(rv_order, rv_icdfs):
        icdf_factors[icdf_order] = _icdf.flatten()

    return pt.concatenate(icdf_factors)

def compile_icdf(
        model: Model,
        vars: Union[Variable, Sequence[Variable], None] = None,
        point_fn: bool = False,
        **compile_kwargs: Mapping,
    ) -> Union[PointFunc, Function]:
    """Compiled log probability density function.

    The function expects as input a dictionary with the same structure as self.initial_point()

    Args:
        model (Model): pymc Model
        vars (Union[Variable, Sequence[Variable], None]): list of random variables or potential terms, optional
            Compute the gradient with respect to those variables. If None, use all
            free and observed random variables in model.
        point_fn (bool): controls return type PointFun or Function
        **compile_kwargs (Mapping): other compilation related options

    Returns:
        icdf (Union[PointFunc, Function]): compiled icdf function
    """
    compile_kwargs.setdefault("on_unused_input", "ignore")
    icdf_graph = icdf(model, vars=vars)
    # use `vectorize_graph` to convert the input shapes to (None,*old_shape) to automatically vectorize the calculations
    var_shapes = [x.type.shape for x in model.value_vars]
    replacements = {var: pt.TensorType(dtype="float64", shape=(None,*size))(var.name) for (var, size) in
                    zip(model.value_vars, var_shapes)}
    icdf_graph = pytensor.graph.vectorize_graph(icdf_graph, replacements)
    inputs = list(replacements.values())
    return model.compile_fn(
        inputs=inputs,
        outs=icdf_graph,
        point_fn=point_fn,
        **compile_kwargs,
    )

def compile_vectorized_logp(
        model: Model,
        vars: Union[Variable, Sequence[Variable], None] = None,
        jacobian: bool = False,
        sum: bool = True,
        **compile_kwargs: Mapping,
    ) -> Union[PointFunc, Function]:
        """Compiled log probability density function.

        Args:
            model (Model): PyMC Model
            vars (Union[Variable, Sequence[Variable], None]): list of random variables or potential terms, optional
                Compute the gradient with respect to those variables. If None, use all
                free and observed random variables, as well as potential terms in model.
            jacobian (bool):
                Whether to include jacobian terms in logprob graph. Defaults to True.
            sum (bool): 
                Whether to sum all logp terms or return elemwise logp for each variable.
                Defaults to True.
            **compile_kwargs (Mapping): compilation related options

        Returns:
            logp (Union[PointFunc, Function]): compiled vectorized logp function
        """
        compile_kwargs.setdefault("on_unused_input", "ignore")
        logp_graph = model.logp(vars=model.value_vars, jacobian=jacobian, sum=sum)
        # use `vectorize_graph` to convert the input shapes to (None,*old_shape) to automatically vectorize the calculations
        var_shapes = [x.type.shape for x in model.value_vars]
        replacements = {var: pt.TensorType(dtype="float64", shape=(None,*size))(var.name) for (var, size) in
                    zip(model.value_vars, var_shapes)}
        logp_graph = pytensor.graph.vectorize_graph(logp_graph, replacements)
        inputs = list(replacements.values())
        return model.compile_fn(
            inputs=inputs,
            outs=logp_graph,
            **compile_kwargs,
        )

############# wrapper

class PyMCWrapper(AbstractTrueMeasure):
    r"""True measure that wraps PyMC Model (i.e. distribution).

    PyMC is based on pytensor, which is a "symbolic" computation paradigm.
    A `Model` is a (collection of) pytensor "graphs" for each random variable, that are later compiled
    into c/c++/numba/jax functions called from python. Some scipy code is also used.

    PyMC focuses on MCMC methods and compiles the model to a `logpdf` function and its derivatives for use in MCMC.

    This class compiles:
     - a transform based on the icdf for the distributions,
     - a vectorized version of the PyMC logpdf
    and uses these for samples and weights of the TrueMeasure based on the PyMC model.

    By default, the samples and weights are provided in the "constrained" variable space, defined either explicitly
    or implicitly in the PyMC model (`default_transform` is used for each distribution if not specified).  
    if `unconstrained_samples=True` is used, samples and weights are obtained for the unconstrained space.

    Multivariate distributions are not supported currently due to missing icdf for these in PyTensor.
    The suggested approach to construct these is to transform a set of conditionaly independent
    distributions. See example below.

    Limitations:
     - The samples correspond strictly to the random variables, not to any transformation of them or any Deterministics in the model.
     - Multivariate distributions are not supported (see workaround below).
     - Only sampling from the prior distribution is supported. Posterior sampling takes extra steps shown in the demo notebook.
     - Discrete and some other distributions are currently not supported as their icdf is not currently defined by PyMC.

    Examples:
        A simple single distribution model and basic usage:

        >>> import pymc, qmcpy
        >>> import numpy as np
        >>> import pytensor.tensor as pt
        >>> from qmcpy import PyMCWrapper, DigitalNetB2
        >>> with pymc.Model() as model:
        ...    x = pymc.Normal("x", mu=0.0, sigma=1.0)

        >>> tm_normal = PyMCWrapper(DigitalNetB2(1, seed=7), model)
        >>> samples = tm_normal(4)
        >>> np.round(samples, 7)
        array([[-0.337347 ],
               [ 0.8774886],
               [-1.271268 ],
               [ 0.1124088]])

        With independent replications:

        >>> tm_rep = PyMCWrapper(DigitalNetB2(1, seed=7, replications=2), model)
        >>> samples = tm_rep(4)
        >>> np.round(samples, 7)
        array([[[ 0.5876714],
                [-0.9803547],
                [ 2.2191739],
                [-0.1774778]],
        <BLANKLINE>
               [[ 1.3719147],
                [-0.177269 ],
                [ 0.1478348],
                [-1.8202058]]])

        T distribution specified by the hierarchical InverseGamma-Normal construnction:

        >>> with pymc.Model() as model:
        ...     s = pymc.InverseGamma("sigma", alpha=10.0)
        ...     x = pymc.Normal("x", mu=0.0, sigma=pt.sqrt(s))
        >>> tm = PyMCWrapper(DigitalNetB2(2, seed=7), model)
        >>> x = tm(2)
        >>> np.round(x, 7)
        array([[ 0.1256344,  0.4862743],
               [ 0.0767114, -0.0490979]])
        >>> x.shape
        (2, 2)

        With replications:

        >>> tm = PyMCWrapper(DigitalNetB2(2, seed=7,replications=3), model)
        >>> x = tm(4)
        >>> x.shape
        (3, 4, 2)
        >>> np.round(x, 7)
        array([[[ 0.0836618, -0.2623627],
                [ 0.1207955,  0.144963 ],
                [ 0.1018947,  0.2665866],
                [ 0.1664003, -0.2195593]],
        <BLANKLINE>
               [[ 0.1290611, -0.0462615],
                [ 0.0977059,  0.0285278],
                [ 0.1331088,  0.2494873],
                [ 0.0682587, -0.1911961]],
        <BLANKLINE>
               [[ 0.1491155,  0.0053208],
                [ 0.0625432, -0.1061282],
                [ 0.1125356, -0.4990805],
                [ 0.0872658,  0.2179012]]])

        Unconstrained space sampling:
        >>> tm_unconstrained = PyMCWrapper(DigitalNetB2(2, seed=7,replications=3), model,
        ...                                unconstrained_samples=True)
        >>> x_unconstrained = tm_unconstrained(4)
        >>> x_unconstrained.shape
        (3, 4, 2)
        >>> np.allclose(np.exp(x_unconstrained[...,0]), x[...,0])
        True
        >>> np.allclose(x_unconstrained[...,1], x[...,1])
        True

        Multivariate normal not directly supported:

        >>> with pymc.Model() as model:
        ...     s = pymc.MvNormal("x", mu=np.zeros(2), cov=np.array([[1, 0.5], [0.5, 1]]))
        >>> # model created normaly, but:
        >>> try:
        ...     tm_joint = PyMCWrapper(DigitalNetB2(2, seed=7), model) # raises exception
        ... except NotImplementedError as err:
        ...     print(f"caught {str(err)[:70]}...")
        caught Inverse CDF method not implemented for MvNormalRV{name='multivariate_n...

        Multivariate normal as transformed i.i.d:

        >>> with pymc.Model() as model:
        ...    cov = np.array([[1, 0.5], [0.5, 1]])
        ...    mu = np.array([-0.2, 0.2])
        ...    x = pymc.Normal("x_diag", mu=0.0, sigma=np.ones_like(np.diag(cov)))
        ...    mv_x = pymc.Deterministic("x", x @ np.linalg.cholesky(cov).T + mu) # can be used in other distributions, but not directly sampled
        >>> tm_joint_iid = PyMCWrapper(DigitalNetB2(2, seed=7), model)
        >>> samples = tm_joint_iid(2)
        >>> # equivalent to sampling from mv_x
        >>> mv_normal_samples = samples @ np.linalg.cholesky(cov).T + mu
        >>> mv_normal_samples
        array([[ 0.3876714 ,  1.68194866],
               [-1.18035468, -0.44369678]])
    """

    def __init__(self, sampler: AbstractDiscreteDistribution, model: Model, unconstrained_samples: bool=False) -> None:
        r"""Wrap a PyMC Model as a QMCPy true measure.

        Args:
            sampler (AbstractDiscreteDistribution): Low discrepancy or iid
                sampler in dimension d, living on $[0,1)^d$.
            model (Model): A single PyMC model.
            unconstrained_samples (bool): (default `False`), if True, samples and weights are returned in unconstrained space.
        """
        if not isinstance(model, pymc.Model):
            raise ParameterError(
                "model parameter must be a pymc.Model object."
            )
        if not isinstance(sampler, AbstractDiscreteDistribution):
            if not (
                hasattr(sampler, "d")
                and hasattr(sampler, "gen_samples")
                and callable(sampler.gen_samples)
            ):
                raise ParameterError(
                    "PyMCWrapper requires sampler to be an AbstractDiscreteDistribution."
                )
        self.domain = np.tile([0, 1], (sampler.d, 1))
        for rv,transform in model.rvs_to_transforms.items():
            _raise_on_unsupported_transform(rv, transform)
        self._parse_sampler(sampler)
        self.unconstrained_samples = unconstrained_samples
        # remember original ordering of the model random variables because the transformations used here can reorder them
        self.rv_original_order = {ind: rv.name for ind, rv in zip(range(len(model.basic_RVs)), model.basic_RVs)}
        self.model = hide(model) # remove observed variables so that all variables are free RVs
        if not self.unconstrained_samples:
            self.model = remove_value_transforms(copy(self.model)) # transforms are used in MCMC to sample in unconstrained (transformed) space. for QMC we get rid of this
        # potentially new ordering of the model random variables
        self.rv_order = {rv.name: ind for ind, rv in zip(range(len(self.model.basic_RVs)), self.model.basic_RVs)}
        if len(self.model.potentials) > 0:
            warnings.warn("PyMCWrapper: dropping potential terms from model. Potentials are not used during QMC sampling.",
                          UserWarning)
        self.model.potentials = pymc.util.treelist() # make sure we are not getting potentials into the logpdf
        self.icdf = compile_icdf(self.model)
        self.logpdf = compile_vectorized_logp(self.model, point_fn=False, jacobian=self.unconstrained_samples)
        # determine shapes of random variables and prepare their indices in a flat vector
        name_to_shape = self.model.eval_rv_shapes()
        self.shapes = [name_to_shape[x.name] for x in self.model.value_vars]
        shaped_arrays = [np.atleast_1d(np.ones(shape)) for shape in self.shapes]
        lens_at_least_1d = [np.prod(arr.shape) for arr in shaped_arrays]
        self.array_shapes = [arr.shape for arr in shaped_arrays]
        self.dimension = sum(lens_at_least_1d)
        if self.dimension != sampler.d:
            raise DimensionError(
                f"sampler dimension {sampler.d} must match the model joint samples dimension {self.dimension}."
            )
        self.split_indices = np.cumsum(lens_at_least_1d)
        start = np.concat([np.array([0]), self.split_indices])
        end = np.roll(start, -1)
        start = start[:-1]
        end = end[:-1]
        slices = [np.arange(s,e) for s,e in zip(start, end)]
        reorder_list = [self.rv_order[self.rv_original_order[n]] for n in range(len(self.model.basic_RVs))]
        self.reorder_to_original_ind = np.concat([slices[i] for i in reorder_list])
        # invert self.reorder_to_original_ind
        self.inv_reorder_to_original_ind = np.empty_like(self.reorder_to_original_ind)
        self.inv_reorder_to_original_ind[self.reorder_to_original_ind] = np.arange(len(self.inv_reorder_to_original_ind))

        # There does not seem to be a reliable way to determine the range, so we set it to [-inf, inf]
        lo = -np.inf
        hi = np.inf
        self.range = np.stack([np.array([lo, hi]) for _ in range(sampler.d)], axis=0)

        super(PyMCWrapper, self).__init__()

    # ------------------------------------------------------------------
    # Core AbstractTrueMeasure interface
    # ------------------------------------------------------------------

    def _prepare_inputs(self, x, clip=False):
        x = np.asarray(x, dtype=float)
        if clip:
            x = _clip_unit_interval(x)
        batch_shape = x.shape[:-1]
        flat_batch = np.prod(batch_shape)
        if self.d > 1:
            inputs_list = np.split(x, self.split_indices, axis=-1)
        else:
            inputs_list = [x.ravel()]
        inputs_list = [_x.ravel() for _x in inputs_list]
        if np.prod(inputs_list[-1].shape) == 0 and x.size > 0:
            inputs_list = inputs_list[:-1]
        inputs_list = [np.reshape(_x, (flat_batch, *shape)) for _x, shape in zip(inputs_list, self.shapes)]
        return inputs_list, batch_shape

    def _transform(self, x):
        """Map unit cube samples to the physical space.
        """
        inputs_list, batch_shape = self._prepare_inputs(x, clip=True)
        samples = self.icdf(*inputs_list)
        samples = samples.reshape(*batch_shape, self.dimension)
        return samples[..., self.reorder_to_original_ind]

    def _weight(self, x):
        """
        Compute density weights, pdf(x)
        """
        x = x[..., self.inv_reorder_to_original_ind]
        inputs_list, batch_shape = self._prepare_inputs(x)
        return np.exp(self.logpdf(*inputs_list)).reshape(*batch_shape)

    def _spawn(self, sampler, dimension):
        """Create a child true measure that shares the same distribution
        configuration but uses a new sampler.

        We simply reuse the original ``model`` argument so the
        behavior matches the parent.
        """
        if dimension != self.dimension:
            raise DimensionError(
                f"sampler dimension {dimension} must match the model joint samples dimension {self.dimension}."
            )
        # TODO: check if we can reuse the compiled functions and only change sampler
        # this will involve adding a constructor
        # avoid rv reorderings, only change the sampler
        spawned = deepcopy(self)
        spawned._parse_sampler(sampler)
        return spawned
