from math import fsum, isclose, isfinite, isqrt
from numbers import Real
from typing import Optional, Sequence, Union

import numpy as np

from .common_kernels import KernelGaussian, KernelSquaredExponential
from .si_dsi_kernels import KernelShiftInvar


def _is_rank_one_lattice(x):
    """Recognize a complete translated lattice with a full coordinate projection."""
    n = len(x)
    # A common shift cancels. Allow only rounding in the unit-cube coordinates.
    offsets = np.subtract(x, x[0], dtype=np.result_type(x, np.float64))
    steps = np.rint(n * offsets)
    if np.any(np.abs(offsets - steps / n) > 2 * np.finfo(offsets.dtype).eps):
        return False

    # A coordinate containing step 1 can index the whole cyclic group. Every
    # complete dyadic rank-1 lattice has such a coordinate (an odd generator).
    residues = steps.astype(np.int64) % n
    unit = residues == 1
    if not unit.any():
        return False
    row, coordinate = np.unravel_index(unit.argmax(), unit.shape)
    indices = residues[:, coordinate]
    if not np.all(np.bincount(indices, minlength=n) == 1):
        return False

    # Each point must follow the same generator in *all* coordinates.
    generator = residues[row]
    return np.array_equal(residues, (indices[:, None] * generator) % n)


def _pair_block_size(x, kernel, weights, memory_budget_mib):
    """Estimate a square block side for the pairwise NumPy workspace."""
    scale, lengths = kernel.scale, kernel.lengthscales
    batches = np.broadcast(scale[..., 0], lengths[..., 0]).size
    itemsize = np.result_type(x, weights, scale, lengths, np.float64).itemsize

    # Allow four coordinate arrays (differences, components and arithmetic
    # temporaries) and four scalar arrays per pair for reduction and scaling.
    entries = 4 * kernel.d + 4
    if isinstance(kernel, KernelShiftInvar):
        # The Bernoulli polynomial forms powers and weighted powers for one
        # coordinate at a time, through degree 2 * alpha.
        entries += 2 * (2 * int(kernel.alpha.max()) + 1)
    bytes_per_pair = entries * itemsize * max(1, batches)

    # Reserve a quarter for overhead. The input arrays are already resident.
    available = 0.75 * float(memory_budget_mib) * 2**20
    if available < bytes_per_pair:
        raise MemoryError("memory_budget_mib is too small for one estimated point pair")
    if available >= len(x)**2 * bytes_per_pair:
        return len(x)
    return isqrt(int(available) // bytes_per_pair)


def squared_discrepancy(
    x: Union[np.ndarray, Sequence[Sequence[float]]],
    kernel: Union[KernelShiftInvar, KernelGaussian, KernelSquaredExponential],
    weights: Optional[Union[np.ndarray, Sequence[float]]] = None,
    *,
    normalization: str = "none",
    memory_budget_mib: float = 64.0,
) -> Union[np.floating, np.ndarray]:
    r"""Compute squared discrepancy against continuous unit-cube Uniform.

    With $\sum_i w_i=1$, the constant contribution $C(\sum_i w_i-1)^2$
    vanishes. The squared discrepancy is $w^\top Rw-2m_R^\top w+I_R$,
    where $C$ is the kernel scale, $R=K-C$, and $m_R$ and $I_R$ are the
    single and double integrals of $R$.
    Both integral remainders are zero for the periodic shift-invariant
    kernel. For this kernel and equal weights, a complete rank-1 lattice
    has identical column sums, so $D^2 = \sum_i R(x_i,x_0)/n$. A common
    shift and any point ordering are allowed. The check requires one
    coordinate visiting all $n$ grid positions and verifies the remaining
    coordinates against the same generator.

    For other point sets, sum $w_P^\top R_{P,Q} w_Q$ over all ordered
    pairs of blocks, including the diagonal. One block gives the dense
    calculation. Smaller blocks can change the rounding order.

    An empty point set has squared discrepancy $N_0$, the full
    double integral of $K$. The final sum can lose relative accuracy when
    its terms nearly cancel.

    Args:
        x (Union[np.ndarray, Sequence[Sequence[float]]]): One point set of
            shape ``(n, d)`` in $[0,1]^d$, including ``(0, d)`` for the empty set.
        kernel (Union[KernelShiftInvar, KernelGaussian, KernelSquaredExponential]):
            NumPy-backed kernel with dimension ``d``. Kernel parameter batches
            are supported.
        weights (Optional[Union[np.ndarray, Sequence[float]]]): Finite real
            quadrature weights of shape ``(n,)``. These weight sample points.
            Coordinate weights $\gamma_j$ belong to the kernel and weight
            dimensions. Defaults to $1/n$ on a nonempty set. Supplied weights
            for a nonempty set must sum to one within eight float64 epsilons
            and are used as supplied.
        normalization (str): ``"none"`` returns $D^2$, ``"empty"`` divides by $N_0$,
            and ``"one_iid"`` divides by the expected squared discrepancy of one
            uniform point. The latter denominator is $R(0,0)$ for the periodic
            kernel and $-I_R$ for Gaussian and squared-exponential kernels.
        memory_budget_mib (float): Positive, finite working-memory estimate
            in MiB for pairwise blocks. Defaults to 64. Block sizing accounts
            for dimension, promoted dtype, parameter batches and temporary
            arrays, reserving 25% for overhead. The estimate excludes resident
            inputs, lattice detection and the one-column calculation. Total
            process memory can exceed this value.

    Returns:
        Union[np.floating, np.ndarray]: Squared discrepancy as a NumPy scalar
            or an array with the broadcast kernel parameter batch shape.

    Raises:
        TypeError: If the kernel class or backend is unsupported.
        ValueError: If points, quadrature weights, normalization or the memory
            budget are invalid, or a denominator is nonfinite or nonpositive.
        MemoryError: If the budget cannot accommodate one estimated point pair.

    Examples:
        >>> from qmcpy import KernelShiftInvar, Lattice, squared_discrepancy
        >>> points = Lattice(1, seed=7)(4)
        >>> kernel = KernelShiftInvar(d=1, alpha=1, weights=0.125)
        >>> np.isclose(squared_discrepancy(points, kernel, normalization="one_iid"), 1 / 16).item()
        True
        >>> sample = np.random.default_rng(7).random((32, 1))
        >>> blocked = squared_discrepancy(sample, kernel, memory_budget_mib=0.01)
        >>> np.isclose(blocked, squared_discrepancy(sample, kernel)).item()
        True
    """
    gaussian = isinstance(kernel, (KernelGaussian, KernelSquaredExponential))
    if (not gaussian and not isinstance(kernel, KernelShiftInvar)) or kernel.torchify:
        raise TypeError("kernel must be a NumPy-backed KernelShiftInvar, KernelGaussian, "
                        "or KernelSquaredExponential")
    if not isinstance(normalization, str) or normalization not in ("none", "empty", "one_iid"):
        raise ValueError("normalization must be 'none', 'empty', or 'one_iid'")

    if (isinstance(memory_budget_mib, bool) or not isinstance(memory_budget_mib, Real)
            or not isfinite(memory_budget_mib) or memory_budget_mib <= 0):
        raise ValueError("memory_budget_mib must be a finite positive number")

    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != kernel.d:
        raise ValueError(f"x must have shape (n, {kernel.d})")
    if x.dtype.kind not in "iuf" or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("x must contain finite real points in the unit cube")
    if gaussian and x.dtype.kind == "u":
        # Pairwise differences between unsigned endpoints would wrap around.
        x = x.astype(float)

    n = len(x)
    if weights is not None:
        weights = np.asarray(weights)
        if weights.shape != (n,) or weights.dtype.kind not in "iuf" or not np.isfinite(weights).all():
            raise ValueError(f"quadrature weights must be finite real values of shape ({n},)")
        if n:
            try:
                mass = fsum(weights)
            except (OverflowError, ValueError) as error:
                raise ValueError("quadrature weights must sum to one") from error
            if not isclose(mass, 1.0, rel_tol=0, abs_tol=8 * np.finfo(np.float64).eps):
                raise ValueError("quadrature weights must sum to one")
    elif n:
        weights = np.full(n, 1.0 / n)

    if gaussian and (n or normalization == "one_iid"):
        double_remainder = kernel.double_integral_minus_constant_01d()
    if normalization == "empty" or not n:
        empty_value = kernel.double_integral_01d()

    denominator = None
    if normalization == "empty":
        denominator = empty_value
    elif normalization == "one_iid":
        if gaussian:
            denominator = -double_remainder
        else:
            origin = np.zeros(kernel.d)
            denominator = kernel.kernel_minus_constant(origin, origin)

    if denominator is not None and not np.all(np.isfinite(denominator) & (denominator > 0)):
        raise ValueError(f"the {normalization!r} normalization denominator must be finite and positive")

    if not n:
        batch_shape = np.broadcast(empty_value, kernel.lengthscales[..., 0]).shape
        value = np.broadcast_to(empty_value, batch_shape)[()]
    elif not gaussian and np.all(weights == 1.0 / n) and _is_rank_one_lattice(x):
        value = kernel.kernel_minus_constant(x, x[0]).mean(axis=-1)
    else:
        side = _pair_block_size(x, kernel, weights, memory_budget_mib)
        starts = range(0, n, side)
        value = 0.0
        single_term = 0.0
        for i in starts:
            p = slice(i, i + side)
            for j in starts:
                q = slice(j, j + side)
                remainder = kernel.kernel_minus_constant(x[p, None, :], x[None, q, :])
                value += weights[p] @ remainder @ weights[q]
                del remainder
            if gaussian:
                single_term += kernel.single_integral_minus_constant_01d(x[p]) @ weights[p]
        if gaussian:
            value = value - 2 * single_term + double_remainder

    return value if denominator is None else value / denominator
