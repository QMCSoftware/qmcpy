from __future__ import annotations

from typing import TYPE_CHECKING, Union

import numpy as np

from .abstract_kernel import AbstractKernel
from .common_kernels import KernelGaussian, KernelSquaredExponential
from .product_kernels import KernelWarnock, _ProductKernel
from .si_dsi_kernels import KernelShiftInvar

if TYPE_CHECKING:
    import torch


def _periodic_distance(x0, x1):
    """Return the shortest periodic distance for one column or block of pairs."""
    # Promote before subtraction since the polynomial uses the input dtype.
    # Torch inputs are already promoted by gram_matrix.
    if isinstance(x0, np.ndarray):
        delta = np.subtract(x0, x1, dtype=np.result_type(x0, x1, np.float64))
    else:
        delta = x0 - x1
    # B_{2a}(u) = B_{2a}(1-u). Staying in [0, 1/2] avoids cancellation near 1.
    return abs(delta - delta.round())


def gram_matrix(
    x: Union[np.ndarray, torch.Tensor],
    kernel: AbstractKernel,
    *,
    component: str = "full",
) -> Union[np.ndarray, torch.Tensor]:
    r"""Build a dense Gram matrix for one point set.

    For $K=C+R$, the full matrix satisfies $G_K=C\mathbf{1}\mathbf{1}^\top+G_R$.
    The remainder is evaluated directly so small entries survive even when
    the full kernel rounds to $C$. Both matrices may be singular. Construction
    requires no factorization and leaves the diagonal unchanged.

    For `KernelShiftInvar`, both directions use the same shortest periodic
    distance. Low-precision coordinates are promoted for the Bernoulli
    polynomial evaluation. Small differences between entries can still
    round to zero at the output precision.

    Args:
        x (Union[np.ndarray, torch.Tensor]): Finite real points of shape
            `(n, d)` on the kernel's backend, in the kernel's domain.
        kernel (AbstractKernel): A weighted product kernel, `KernelShiftInvar`,
            `KernelWarnock`, `KernelGaussian` or `KernelSquaredExponential`.
        component (str): `"full"` for ordinary kernel values or `"remainder"`
            for the nonconstant part of a weighted product or shift-invariant kernel.

    Returns:
        Union[np.ndarray, torch.Tensor]: Matrix of shape `(..., n, n)` with the
            kernel parameter batch axes first.

    Raises:
        TypeError: If the kernel or point array type is unsupported.
        ValueError: If the points or component are invalid for the kernel.

    Examples:
        >>> from qmcpy import KernelCentered, gram_matrix
        >>> x = np.array([[0.25], [0.5]])
        >>> gram_matrix(x, KernelCentered(1), component="remainder")
        array([[0.25, 0.  ],
               [0.  , 0.  ]])
    """
    supported = (_ProductKernel, KernelShiftInvar, KernelWarnock, KernelGaussian, KernelSquaredExponential)
    if not isinstance(kernel, supported):
        raise TypeError(f"unsupported kernel for gram_matrix: {type(kernel).__name__}")
    if not isinstance(component, str) or component not in ("full", "remainder"):
        raise ValueError("component must be 'full' or 'remainder'")
    if not isinstance(x, kernel.nptarraytype):
        raise TypeError("x must be an array or tensor on the kernel's backend")
    if x.ndim != 2 or x.shape[1] != kernel.d:
        raise ValueError(f"x must have shape (n, {kernel.d})")

    # Promote integer points before taking pairwise differences.
    if kernel.torchify:
        if x.is_complex() or x.dtype == kernel.npt.bool:
            raise TypeError("x must contain real coordinates")
        if not x.is_floating_point():
            x = x.to(dtype=kernel.npt.float64)
    elif x.dtype.kind in "iu":
        x = x.astype(float)
    elif x.dtype.kind != "f":
        raise TypeError("x must contain real coordinates")
    if not kernel.npt.isfinite(x).all():
        raise ValueError("x must contain finite coordinates")

    if component == "remainder" and isinstance(kernel, KernelWarnock):
        raise ValueError("KernelWarnock has a multiplicative scale and no additive constant to remove")
    if component == "remainder" and isinstance(kernel, (KernelGaussian, KernelSquaredExponential)):
        raise ValueError(
            f"Subtracting the scale of {type(kernel).__name__} gives an indefinite matrix "
            "for two distinct points. Use component='full'."
        )
    evaluate = kernel if component == "full" else kernel.kernel_minus_constant
    if not isinstance(kernel, KernelShiftInvar):
        return evaluate(x[:, None, :], x[None, :, :])

    if kernel.torchify:
        # Preserve the usual promotion of points, parameters and default coefficients.
        dtype = kernel.npt.get_default_dtype()
        for param in (x, kernel.alpha, kernel.scale, kernel.lengthscales):
            dtype = kernel.npt.promote_types(dtype, param.dtype)
        # MPS does not support float64.
        x = x.float() if x.device.type == "mps" else x.double()

    distance = _periodic_distance(x[:, None, :], x[None, :, :])
    matrix = evaluate(distance, kernel.npt.zeros_like(x[:1]))
    return matrix.to(dtype=dtype) if kernel.torchify else matrix
