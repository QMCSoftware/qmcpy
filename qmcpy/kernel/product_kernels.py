from __future__ import annotations

from typing import TYPE_CHECKING, Union

import numpy as np

from .abstract_kernel import AbstractKernel, AbstractKernelScaleLengthscales
from ..util import MethodImplementationError
from ..util.transforms import tf_exp, tf_exp_inv, tf_identity, tf_square, tf_square_inv

if TYPE_CHECKING:
    import torch


def _validate_scale(scale, torchify):
    # Parameter parsing calls the inverse transform before checking positivity.
    if torchify:
        import torch

        scales = torch.as_tensor(scale)
        real = not scales.is_complex()
    else:
        scales = np.asarray(scale)
        real = scales.dtype.kind in "iuf"
    if not real or not ((scales > 0) & (scales < np.inf)).all():
        raise AssertionError("scale must be positive and finite")


def _validate_points(x):
    real = x.dtype.kind in "iuf" if isinstance(x, np.ndarray) else not x.is_complex()
    if not real or not ((x >= 0) & (x <= 1)).all():
        raise ValueError("x must contain finite real points in the unit cube")


class _ProductKernel(AbstractKernelScaleLengthscales):
    r"""Shared unit-cube evaluation and integration for discrepancy products.

    Ordinary calls, including `stable=True`, return the full product.
    With `stable=True, return_components=True`, the result is the compact
    scale $C$ and the directly evaluated remainder $R=K-C$. The scale
    retains singleton point axes and broadcasts over the remainder.
    """

    AUTOGRADKERNEL = True
    _LENGTHSCALE_CONSTRAINT = "NON-NEGATIVE"

    def __init__(
        self,
        d: int,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        weights: Union[float, list, np.ndarray, torch.Tensor] = 1.0,
        shape_scale: Union[None, list] = None,
        shape_weights: Union[None, list] = None,
        *,
        torchify: bool = False,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        """Initialize a product kernel on the unit cube.

        Args:
            d (int): Number of coordinates.
            scale (Union[float, np.ndarray, torch.Tensor]): Positive scale, scalar or shape (..., 1).
            weights (Union[float, list, np.ndarray, torch.Tensor]): Nonnegative coordinate
                weights, scalar or shape (..., 1) or (..., d). Leading axes batch parameters.
            shape_scale (Union[None, list]): Broadcast shape for a scalar scale.
            shape_weights (Union[None, list]): Broadcast shape for scalar coordinate weights.
            torchify (bool): Use Torch tensors for kernel evaluations.
            device (Union[str, torch.device]): Torch device.
        """
        _validate_scale(scale, torchify)
        if not torchify and np.asarray(weights).dtype.kind not in "iuf":
            raise ValueError("coordinate weights must be real numbers")
        # Keep NumPy weights exact. Squaring trainable Torch parameters permits
        # zero and keeps the weights nonnegative without an epsilon offset.
        transforms = (tf_square_inv, tf_square) if torchify else (tf_identity, tf_identity)
        super().__init__(
            d=d, scale=scale, lengthscales=weights,
            shape_scale=shape_scale, shape_lengthscales=shape_weights,
            tfs_scale=(tf_exp_inv, tf_exp), tfs_lengthscales=transforms,
            torchify=torchify, device=device,
        )
        if not self.npt.isfinite(self.raw_lengthscales).all():
            raise ValueError("coordinate weights must be finite")

    def _call_validated(
        self, x0, x1, beta0, beta1, c, *, stable=False, return_components=False, **kwargs
    ):
        """Return ordinary components before autograd combines derivative terms."""
        if not isinstance(return_components, (bool, np.bool_)):
            raise TypeError("return_components must be a boolean")
        if not isinstance(stable, (bool, np.bool_)):
            raise TypeError("stable must be a boolean")
        if not return_components:
            # The full call already uses each kernel's preferred product formula.
            return super()._call_validated(x0, x1, beta0, beta1, c, **kwargs)
        if kwargs.get("_return_remainder", False):
            raise ValueError("return_components and _return_remainder are mutually exclusive")
        if not stable:
            raise ValueError("return_components requires stable=True")
        if len(c) != 1 or c[0] != 1 or (beta0 != 0).any() or (beta1 != 0).any():
            raise ValueError("return_components supports only ordinary kernel values")

        batch_params = self.get_batch_params(max(x0.ndim, x1.ndim) - 1)
        kwargs["_return_remainder"] = True
        remainder = self.compiled_parsed___call__(x0, x1, batch_params, **kwargs)
        # Keep the gradient of an explicit unit coefficient on both terms.
        coefficient = c.sum()
        return coefficient * batch_params["scale"][..., 0], coefficient * remainder

    def parsed___call__(self, *args, _return_remainder=False, **kwargs):
        """Evaluate the full kernel or its remainder on the prepared inputs."""
        scale, remainder = self._components(*args, **kwargs)
        return remainder if _return_remainder else scale + remainder

    def _components(self, x0, x1, batch_params):
        _validate_points(x0)
        _validate_points(x1)
        terms = self._kernel_term(x0, x1)
        scale = batch_params["scale"][..., 0]
        return scale, self._scaled_product_remainder(batch_params["lengthscales"] * terms, scale)

    def kernel_minus_constant(
        self, x0: Union[np.ndarray, torch.Tensor], x1: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        """Compute the scaled kernel remainder directly.

        Args:
            x0 (Union[np.ndarray, torch.Tensor]): First points, shape (..., d).
            x1 (Union[np.ndarray, torch.Tensor]): Second points, shape (..., d).

        Returns:
            Union[np.ndarray, torch.Tensor]: Remainder with broadcast batch and point axes.
        """
        return self(x0, x1, _return_remainder=True)

    def _single_remainder(self, x, batch_params):
        _validate_points(x)
        terms = self._single_terms(x, batch_params["lengthscales"])
        return self._scaled_product_remainder(terms, batch_params["scale"][..., 0])

    def parsed_single_integral_01d(self, x, batch_params):
        """Evaluate the full single integral on prepared unit-cube points."""
        return batch_params["scale"][..., 0] + self._single_remainder(x, batch_params)

    def single_integral_minus_constant_01d(
        self, x: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        """Integrate the remainder over the second argument.

        Args:
            x (Union[np.ndarray, torch.Tensor]): Unit-cube points of shape (..., d).

        Returns:
            Union[np.ndarray, torch.Tensor]: Single integral remainder at each point.
        """
        if not isinstance(x, self.nptarraytype) or x.ndim == 0 or x.shape[-1] != self.d:
            raise AssertionError("x must use the kernel backend and have shape (..., d)")
        return self._single_remainder(x, self.get_batch_params(x.ndim - 1))

    def _kernel_term(self, x, t):
        """Return the unweighted kernel increment for each coordinate."""
        raise MethodImplementationError(self, "_kernel_term")

    def _single_terms(self, x, weights):
        """Return each single integral factor minus one."""
        raise MethodImplementationError(self, "_single_terms")

    def _moment_terms(self, weights, diagonal):
        """Return each expected diagonal or double integral factor minus one."""
        raise MethodImplementationError(self, "_moment_terms")

    def _moment_remainder(self, *, diagonal, batch_params=None):
        if batch_params is None:
            batch_params = self.batch_params
        weights = batch_params["lengthscales"]
        weights = self.npt.broadcast_to(weights, (*weights.shape[:-1], self.d))
        return self._scaled_product_remainder(self._moment_terms(weights, diagonal), batch_params["scale"][..., 0])

    def double_integral_minus_constant_01d(self) -> Union[np.ndarray, torch.Tensor]:
        """Double-integrate the remainder over the unit cube.

        Returns:
            Union[np.ndarray, torch.Tensor]: Scaled remainder for each parameter batch.
        """
        return self._moment_remainder(diagonal=False)

    def double_integral_01d(self) -> Union[np.ndarray, torch.Tensor]:
        """Double-integrate the full product kernel over the unit cube.

        Returns:
            Union[np.ndarray, torch.Tensor]: Full double integral for each parameter batch.
        """
        return self.scale[..., 0] + self.double_integral_minus_constant_01d()

    def _expected_diagonal_remainder(self):
        """Integrate the diagonal of the remainder under the uniform target."""
        return self._moment_remainder(diagonal=True)

    def diagonal_integral_minus_constant_01d(self) -> Union[np.ndarray, torch.Tensor]:
        r"""Integrate $R(x,x)$ directly over the unit cube $[0,1]^d$.

        Returns:
            Union[np.ndarray, torch.Tensor]: Expected diagonal remainder $H_R$
                for each parameter batch.
        """
        return self._expected_diagonal_remainder()

    def diagonal_integral_01d(self) -> Union[np.ndarray, torch.Tensor]:
        r"""Integrate $K(x,x)$ over the unit cube $[0,1]^d$.

        Returns:
            Union[np.ndarray, torch.Tensor]: Expected diagonal $H_K$ for each
                parameter batch under the continuous uniform distribution.
        """
        return self.scale[..., 0] + self.diagonal_integral_minus_constant_01d()

    def integral_components_01d(self) -> tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
        r"""Return the scale and two remainder integrals without sample points.

        The suffix `_01d` means integration over the full unit cube $[0,1]^d$.
        For independent uniform $X,T$, the double integral is $I_R=E[R(X,T)]$
        and the diagonal integral is $H_R=E[R(X,X)]$.

        Returns:
            tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
                $(C,I_R,H_R)$. The scale broadcasts over the parameter batches
                of both remainders.

        Examples:
            >>> from qmcpy import KernelCentered
            >>> C, I_R, H_R = KernelCentered(2).integral_components_01d()
            >>> np.allclose([C, I_R, H_R], [1, 25/144, 9/16])
            True
            >>> np.isclose((H_R - I_R) / 1000, 7/18000).item()
            True
        """
        params = self.batch_params
        return (
            params["scale"][..., 0],
            self._moment_remainder(diagonal=False, batch_params=params),
            self._moment_remainder(diagonal=True, batch_params=params),
        )

    single_integral_unit_cube = AbstractKernelScaleLengthscales.single_integral_01d
    double_integral_unit_cube = double_integral_01d
    single_integral_minus_constant_unit_cube = single_integral_minus_constant_01d
    double_integral_minus_constant_unit_cube = double_integral_minus_constant_01d
    diagonal_integral_unit_cube = diagonal_integral_01d
    diagonal_integral_minus_constant_unit_cube = diagonal_integral_minus_constant_01d
    integral_components_unit_cube = integral_components_01d


class KernelCentered(_ProductKernel):
    r"""Centered discrepancy kernel on the unit cube.

    With $h(x)=|x-1/2|$, each coordinate contributes the factor

    $$k_j(x,t)=1+\frac{\gamma_j}{2}\big(h(x)+h(t)-|x-t|\big).$$

    The kernel is $C\prod_j k_j(x_j,t_j)$. Under the continuous uniform
    target, a coordinate's single integral is
    $1+\gamma_j h(x)(1-h(x))/2$, its double integral is $1+\gamma_j/12$,
    and its expected diagonal is $1+\gamma_j/4$. Multiply the corresponding
    factors and apply the scale $C$ once. A zero weight ignores that coordinate.

    Both arguments and single-integral points must be finite and in the
    unit cube. The scale uses a log/exp transform without an epsilon offset
    so positive scales smaller than machine epsilon are supported.

    Use `stable=True, return_components=True` to keep the scale and the
    centered product remainder separate, even when the full value rounds to $C$.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import KernelCentered, squared_discrepancy
        >>> kernel = KernelCentered(d=1, weights=1e-18)
        >>> x = np.array([[0.5]])
        >>> np.isclose(squared_discrepancy(x, kernel), 1e-18 / 12, atol=0).item()
        True
        >>> np.isclose(squared_discrepancy(x, kernel, normalization="one_iid"), 0.5).item()
        True
    """

    def _kernel_term(self, x, t):
        u, v = x - 0.5, t - 0.5
        # Half the triangle difference is zero across the center and the
        # smaller distance on the same side. Avoid subtracting close distances.
        return self.npt.where((u >= 0) == (v >= 0), self.npt.minimum(abs(u), abs(v)), 0.0)

    def _single_terms(self, x, weights):
        h = abs(x - 0.5)
        return weights * (h * (1 - h) / 2)

    def _moment_terms(self, weights, diagonal):
        return weights / (4 if diagonal else 12)


class KernelSymmetric(_ProductKernel):
    r"""Symmetric discrepancy kernel on the unit cube.

    The published unit-weight factor is $2(1-|x-t|)$ [1] (Sec. 5.3,
    pp. 318-319). QMCPy scales the difference from one, giving
    $1+g(1-2|x-t|)$ for coordinate weight $g\geq 0$.

    Under the continuous uniform target, the single integral factor is
    $1+2gx(1-x)$, the double integral factor is $1+g/3$ and the expected
    diagonal factor is $1+g$. Multiply the factors across coordinates
    and apply the scale once.

    With `stable=True, return_components=True` the result is $(C, R)$.
    Near opposite endpoints, use the full call for $K$ because adding
    $C$ and $R$ can round a small nonzero product to zero.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import KernelSymmetric, squared_discrepancy
        >>> x = np.array([[0.25], [0.75]])
        >>> np.isclose(squared_discrepancy(x, KernelSymmetric(d=1)), 1 / 12).item()
        True

    References:
        [1] F. J. Hickernell, "A generalized discrepancy and quadrature error bound,"
        *Mathematics of Computation*, vol. 67, no. 221, pp. 299-322, 1998.
        [doi:10.1090/S0025-5718-98-00894-1](https://doi.org/10.1090/S0025-5718-98-00894-1).
    """

    def _kernel_term(self, x, t):
        # Subtract in floating point, even for unsigned coordinates.
        return 2.0 * ((0.5 - self.npt.maximum(x, t)) + self.npt.minimum(x, t))

    def parsed___call__(self, *args, _return_remainder=False, **kwargs):
        """Evaluate the full product or its remainder on the prepared inputs."""
        return self._evaluate_kernel(*args, _return_remainder=_return_remainder, **kwargs)

    def _evaluate_kernel(self, x0, x1, batch_params, *, _return_remainder):
        _validate_points(x0)
        _validate_points(x1)
        scale = batch_params["scale"][..., 0]
        g = batch_params["lengthscales"]
        term = self._kernel_term(x0, x1)
        increments = g * term
        if _return_remainder:
            # With total decrease <= 1/2, every partial product P is at
            # least 1 - sum(max(-a_j, 0)) >= 1/2, so |P - 1| <= P.
            # Otherwise P - 1 can round to -1 before later factors amplify P.
            safe = increments.clip(max=0).sum(-1) >= -0.5
            if safe.all():
                return self._scaled_product_remainder(increments, scale)

        # Near opposite endpoints, 1 - |x-t| can round to zero. Sum the two
        # distances to the endpoints when 1 + term is smaller than |term|.
        near = term < -0.5
        del term
        gap = self.npt.minimum(x0, x1) + (1.0 - self.npt.maximum(x0, x1))
        factors = self.npt.where(near, (1.0 - g) + g * (2.0 * gap), 1.0 + increments)
        if not _return_remainder:
            return scale * factors.prod(-1)

        # For the other pairs, keep small increments in the recurrence.
        # At most d of size 1/(2d) satisfy the same bound. Multiply the
        # remaining factors directly as P, then use P(1+r)-1 = (P-1) + P*r.
        keep = safe[..., None] | (abs(increments) <= 0.5 / self.d)
        product = self.npt.where(keep, 1.0, factors).prod(-1)
        small = self.npt.where(keep, increments, 0.0)
        return scale * (product - 1) + self._scaled_product_remainder(small, scale * product)

    def _single_terms(self, x, weights):
        return weights * (2.0 * x * (1.0 - x))

    def _moment_terms(self, weights, diagonal):
        return weights if diagonal else weights / 3


class KernelWrapAround(_ProductKernel):
    r"""Wrap-around discrepancy kernel on the unit cube.

    For $r=|x-t|$, a coordinate contributes
    $1+g[1/2-r(1-r)]$. The factor is the same at distances $r$ and
    $1-r$, so the two ends of the interval meet.

    Under the continuous uniform target, both the single and double
    integral factors are $1+g/3$. The diagonal factor is $1+g/2$.
    Multiply the coordinate factors and apply the scale once.

    With `stable=True, return_components=True`, the constant is the
    kernel scale $C$, even though the uniform integral is also constant.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import KernelWrapAround, squared_discrepancy
        >>> kernel = KernelWrapAround(d=1)
        >>> np.isclose(squared_discrepancy([[0.5]], kernel), 1/6).item()
        True
    """

    def _kernel_term(self, x, t):
        u, v = x - 0.5, t - 0.5
        r = abs(u - v)
        return 1 / 2 - r * (1 - r)

    def _single_terms(self, x, weights):
        # Retain the point axes and the zero derivative with respect to x.
        return weights / 3 + 0.0 * x

    def _moment_terms(self, weights, diagonal):
        return weights / (2 if diagonal else 3)


class KernelMixture(_ProductKernel):
    r"""Mixture discrepancy kernel on the unit cube.

    Each factor uses both the distance between the points $r=|x-t|$
    and their distances from the midpoint $h(x)=|x-1/2|$.

    $$k(x,t)=1+g\left(\frac78-\frac{h(x)+h(t)}4-\frac{3r}4+\frac{r^2}2\right).$$

    Under the continuous uniform target, the single integral factor is
    $1+g[2/3-h(x)/4-h(x)^2/4]$. The double integral factor is $1+7g/12$
    and the expected diagonal factor is $1+3g/4$. Multiply the coordinate
    factors and apply the scale once.

    Use `stable=True, return_components=True` to obtain the scale $C$
    and the directly evaluated mixture remainder $R=K-C$.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import KernelMixture, squared_discrepancy
        >>> kernel = KernelMixture(d=1)
        >>> np.isclose(squared_discrepancy([[0.5]], kernel), 1/8).item()
        True
    """

    def _kernel_term(self, x, t):
        u, v = x - 0.5, t - 0.5
        r = abs(u - v)
        return 7 / 8 - (abs(u) + abs(v)) / 4 - r * (3 / 4 - r / 2)

    def _single_terms(self, x, weights):
        h = abs(x - 0.5)
        return weights * (2 / 3 - h * (1 + h) / 4)

    def _moment_terms(self, weights, diagonal):
        return weights * (3 / 4 if diagonal else 7 / 12)


def _star_single_factor(x):
    # Factor 1 - x**2 to retain accuracy near the upper endpoint.
    return (1.0 - x) * (1.0 + x) / 2


class KernelWeightedL2Star(_ProductKernel):
    r"""Weighted $L_2$-star product kernel on the unit cube.

    The coordinate factor is $1+g(1-\max(x,t))$ for weight $g\geq 0$.
    Under the continuous uniform target the single integral factor is
    $1+g(1-x^2)/2$, the double integral factor is $1+g/3$ and the expected
    diagonal factor is $1+g/2$. Multiply the factors and apply the scale once.

    The additive ones include lower-dimensional projections in the
    discrepancy. Use `KernelWarnock` for the classical full-dimensional
    $L_2$-star discrepancy.

    With `stable=True, return_components=True`, the remainder includes
    all nonempty coordinate subsets and the constant is the scale $C$.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import KernelWeightedL2Star, squared_discrepancy
        >>> kernel = KernelWeightedL2Star(d=2, weights=[1, 1])
        >>> np.isclose(squared_discrepancy([[0.5, 0.5]], kernel), 71 / 288).item()
        True
    """

    def _kernel_term(self, x, t):
        return 1.0 - self.npt.maximum(x, t)

    def _single_terms(self, x, weights):
        return weights * _star_single_factor(x)

    def _moment_terms(self, weights, diagonal):
        return weights / (2 if diagonal else 3)


class KernelUnanchored(_ProductKernel):
    r"""Legacy unanchored product kernel on the unit cube.

    Each factor is $1+g(\min(x,t)-xt)$ for weight $g\geq 0$. The term
    $\min(x,t)-xt$ is the Brownian bridge covariance. The class keeps the
    legacy name, which differs from the usual unanchored Sobolev convention.

    Under the continuous uniform target the single integral factor is
    $1+gx(1-x)/2$, the double integral factor is $1+g/12$ and the expected
    diagonal factor is $1+g/6$. Multiply the factors and apply the scale once.

    Use `stable=True, return_components=True` to obtain the scale $C$
    and the directly evaluated remainder $R=K-C$.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import KernelUnanchored, squared_discrepancy
        >>> kernel = KernelUnanchored(d=2)
        >>> np.isclose(squared_discrepancy([[0.5, 0.5]], kernel), 59 / 288).item()
        True
    """

    def _kernel_term(self, x, t):
        # Equivalent to min(x,t) - x*t without subtracting close values.
        return self.npt.minimum(x, t) * (1.0 - self.npt.maximum(x, t))

    def _single_terms(self, x, weights):
        return weights * (x * (1.0 - x) / 2)

    def _moment_terms(self, weights, diagonal):
        return weights / (6 if diagonal else 12)


class KernelWarnock(AbstractKernel):
    r"""Unweighted kernel for the classical $L_2$-star discrepancy.

    The kernel is $K(x,t)=C\prod_j(1-\max(x_j,t_j))$. Its single integral
    is $C\prod_j(1-x_j^2)/2^d$, its double integral is $C/3^d$, and its
    expected diagonal is $C/2^d$ under the continuous uniform target.
    The products are evaluated directly, including very small values.

    Examples:
        >>> import numpy as np
        >>> from qmcpy import KernelWarnock, squared_discrepancy
        >>> kernel = KernelWarnock(d=2)
        >>> np.isclose(squared_discrepancy([[0.5, 0.5]], kernel), 23 / 288).item()
        True
    """

    AUTOGRADKERNEL = True

    def __init__(
        self,
        d: int,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        *,
        shape_scale: Union[None, list] = None,
        torchify: bool = False,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        """Initialize the unweighted Warnock kernel.

        Args:
            d (int): Number of coordinates.
            scale (Union[float, np.ndarray, torch.Tensor]): Positive scale, scalar or shape (..., 1).
            shape_scale (Union[None, list]): Broadcast shape for a scalar scale.
            torchify (bool): Use Torch tensors for kernel evaluations.
            device (Union[str, torch.device]): Torch device.
        """
        _validate_scale(scale, torchify)
        super().__init__(d=d, torchify=torchify, device=device, compile_call=False, compile_call_kwargs={})
        self.raw_scale = self.parse_assign_param(
            pname="scale", param=scale, shape_param=[1] if shape_scale is None else shape_scale,
            requires_grad_param=True, tfs_param=(tf_exp_inv, tf_exp), endsize_ops=[1],
            constraints=["POSITIVE"],
        )
        self.batch_param_names.append("scale")

    @property
    def scale(self):
        """Union[np.ndarray, torch.Tensor]: Overall scale of the kernel."""
        return tf_exp(self.raw_scale)

    def _scaled_product(self, scale, factors):
        # Start with the scale so an unscaled product need not underflow first.
        result = scale[..., 0]
        for j in range(self.d):
            result = result * factors[..., j]
        return result

    def parsed___call__(self, *args, **kwargs):
        """Evaluate the full kernel on the prepared inputs."""
        return self._evaluate_kernel(*args, **kwargs)

    def _evaluate_kernel(self, x0, x1, batch_params):
        _validate_points(x0)
        _validate_points(x1)
        return self._scaled_product(batch_params["scale"], 1.0 - self.npt.maximum(x0, x1))

    def parsed_single_integral_01d(self, x, batch_params):
        """Evaluate the full single integral on prepared unit-cube points."""
        _validate_points(x)
        return self._scaled_product(batch_params["scale"], _star_single_factor(x))

    def _uniform_product(self, divisor):
        result = self.scale[..., 0]
        for _ in range(self.d):
            result = result / divisor
        return result

    def double_integral_01d(self) -> Union[np.ndarray, torch.Tensor]:
        """Integrate the kernel over both unit-cube arguments.

        Returns:
            Union[np.ndarray, torch.Tensor]: Full double integral for each scale.
        """
        return self._uniform_product(3)

    single_integral_unit_cube = AbstractKernel.single_integral_01d
    double_integral_unit_cube = double_integral_01d

    def _expected_diagonal(self):
        """Integrate the diagonal of the full kernel under the uniform target."""
        return self._uniform_product(2)
