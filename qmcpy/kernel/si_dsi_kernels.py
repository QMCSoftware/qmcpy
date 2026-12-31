from __future__ import annotations

from typing import TYPE_CHECKING, Union, Tuple, Callable
if TYPE_CHECKING:
    import torch

from .abstract_kernel import AbstractKernelScaleLengthscales
from ..util.transforms import (
    EPS64, tf_exp_eps, tf_exp_eps_inv, tf_exp_inv, tf_explinear_eps_inv,
    tf_explinear_inv, tf_identity, tf_square_eps_inv,
)
from ..util.shift_invar_ops import BERNOULLIPOLYSDICT, bernoulli_poly
from ..util.dig_shift_invar_ops import (
    to_bin,
    bin_from_numpy_to_torch,
    to_float,
    weighted_walsh_funcs
)
from ..util import ParameterError, MethodImplementationError
import numpy as np
import scipy.special


class AbstractSIDSIKernel(AbstractKernelScaleLengthscales):
    """Abstract base class for shift-invariant and digitally-shift-invariant
    (Walsh) kernels, parameterized by smoothness `alpha`, `lengthscales`, and
    `scale`.

    Subclasses implement `get_per_dim_components`, which builds the family-
    specific per-dimension building blocks (Bernoulli polynomials for
    shift-invariant kernels, weighted Walsh functions for digitally-shift-
    invariant kernels); this base class handles combining them (optionally
    with derivative orders `beta0`/`beta1`) into the full kernel evaluation,
    plus the `[0,1]^d` single/double integrals, which are constant (`scale`)
    for this whole kernel family.
    """

    AUTOGRADKERNEL = False

    def __init__(
        self,
        d,
        scale,
        lengthscales,
        alpha,
        shape_alpha,
        alpha_endsize_ops,
        shape_scale,
        shape_lengthscales,
        tfs_alpha,
        tfs_scale,
        tfs_lengthscales,
        torchify,
        requires_grad_alpha,
        requires_grad_scale,
        requires_grad_lengthscales,
        device,
        compile_call,
        compile_call_kwargs,
        weights,
        shape_weights,
        tfs_weights,
        requires_grad_weights,
    ) -> None:
        # alias lengthscales with weights
        if weights is not None:
            if lengthscales is not None:
                raise ValueError("weights is an alias for lengthscales, so leave lengthscales=None if passing in weights")
            lengthscales = weights
        if shape_weights is not None:
            if shape_lengthscales is not None:
                raise ValueError("shape_weights is an alias for shape_lengthscales, so leave shape_lengthscales=None if passing in shape_weights")
            shape_lengthscales = shape_weights
        if tfs_weights is not None:
            if tfs_lengthscales is not None:
                raise ValueError("tfs_weights is an alias for tfs_lengthscales, so leave tfs_lengthscales=None if passing in tfs_weights")
            tfs_lengthscales = tfs_weights
        if requires_grad_weights is not None:
            if requires_grad_lengthscales is not None:
                raise ValueError("requires_grad_weights is an alias for requires_grad_lengthscales, so leave requires_grad_lengthscales=None if passing in requires_grad_weights")
            requires_grad_lengthscales = requires_grad_weights
        # default requires_grad values
        if requires_grad_alpha is None:
            requires_grad_alpha = True
        if requires_grad_scale is None:
            requires_grad_scale = True
        if requires_grad_lengthscales is None:
            requires_grad_lengthscales = True
        # default lengthscales and check if None
        input_lengthscales_is_none = lengthscales is None
        # default transforms
        if input_lengthscales_is_none:
            lengthscales = 1.0
        if tfs_alpha is None:
            tfs_alpha = (tf_exp_eps_inv, tf_exp_eps)
        if tfs_scale is None:
            tfs_scale = (tf_exp_eps_inv, tf_exp_eps)
        if tfs_lengthscales is None:
            tfs_lengthscales = (tf_exp_eps_inv, tf_exp_eps)
        super().__init__(
            d=d,
            scale=scale,
            lengthscales=lengthscales,
            shape_scale=shape_scale,
            shape_lengthscales=shape_lengthscales,
            tfs_scale=tfs_scale,
            tfs_lengthscales=tfs_lengthscales,
            torchify=torchify,
            requires_grad_scale=requires_grad_scale,
            requires_grad_lengthscales=requires_grad_lengthscales,
            device=device,
            compile_call=compile_call,
            compile_call_kwargs=compile_call_kwargs,
        )
        self.raw_alpha = self.parse_assign_param(
            pname="alpha",
            param=alpha,
            shape_param=shape_alpha,
            requires_grad_param=requires_grad_alpha,
            tfs_param=tfs_alpha,
            endsize_ops=alpha_endsize_ops,
            constraints=["POSITIVE"],
        )
        self.tfs_alpha = tfs_alpha
        if input_lengthscales_is_none:
            lengthscales_new = 2 ** (1 / self.d) - 1.0
            raw_lengthscales_new = self.tfs_lengthscales[0](
                self.nptarray([lengthscales_new])
            )
            if self.torchify:
                self.raw_lengthscales.data[:] = raw_lengthscales_new
            else:
                self.raw_lengthscales[:] = raw_lengthscales_new

    @property
    def alpha(self):
        """Union[np.ndarray, torch.Tensor]: The smoothness parameter
        $\\boldsymbol{\\alpha}$, computed from the raw stored value via
        `tfs_alpha`'s inverse transform.
        """
        return self.tfs_alpha[1](self.raw_alpha)

    def parsed_single_integral_01d(self, x, batch_params):
        """Single integral of this kernel family over `[0,1]^d`, which is
        the constant `scale` (a reproducing-kernel property of shift-
        invariant/digitally-shift-invariant kernels).
        """
        return batch_params["scale"][..., 0] + 0 * x[..., 0]

    def double_integral_01d(self):
        """Double integral of this kernel family over `[0,1]^d x [0,1]^d`,
        which is the constant `scale` (same reproducing-kernel property as
        `parsed_single_integral_01d`).
        """
        return self.scale[..., 0]

    single_integral_unit_cube = AbstractKernelScaleLengthscales.single_integral_01d
    double_integral_unit_cube = double_integral_01d

    def combine_per_dim_components_raw_m1(
        self, kparts: Union[np.ndarray, torch.Tensor], beta0: Union[np.ndarray, torch.Tensor], beta1: Union[np.ndarray, torch.Tensor], c: Union[np.ndarray, torch.Tensor], batch_params: dict, stable: bool
    ) -> tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
        """Combine per-dimension kernel components into `(scale_term, remainder)`.

        Args:
            kparts (Union[np.ndarray, torch.Tensor]): Per-dimension components from `get_per_dim_components`.
            beta0 (Union[np.ndarray, torch.Tensor]): Derivative orders for the first input.
            beta1 (Union[np.ndarray, torch.Tensor]): Derivative orders for the second input.
            c (Union[np.ndarray, torch.Tensor]): Coefficients of the derivative terms.
            batch_params (dict): Batch-broadcast `scale`/`lengthscales`, from `get_batch_params`.
            stable (bool): If `True`, use a numerically stabler (but more
                expensive) product formula.

        Returns:
            tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
                `(sc, v)` such that the full kernel value is `sc + v`;
                `combine_per_dim_components` adds these back together.
        """
        scale = batch_params["scale"][..., 0]
        lengthscales = batch_params["lengthscales"]
        ind = 1.0 * ((beta0 + beta1) == 0)
        v = 1
        p = lengthscales[..., None, :] * kparts
        sc = scale * c.sum(-1)
        if stable:
            v = p[..., 0]
            icp = ind[..., 0]
            for j in range(1, p.shape[-1]):
                v = v * (ind[..., j] + p[..., j]) + icp * p[..., j]
                icp = icp * ind[..., j]
            v = v - 1.0 * (icp == 0)
            v = scale * (v * c).sum(-1)
        else:
            v = scale * ((ind + p).prod(-1) * c).sum(-1) - sc
        return sc, v

    def get_per_dim_components(self, x0, x1, beta0, beta1):
        """*Abstract method* building this kernel family's per-dimension
        components (e.g. Bernoulli polynomials or weighted Walsh functions,
        depending on the subclass), with derivative orders `beta0`/`beta1`
        applied. Called by `parsed___call__`.
        """
        raise MethodImplementationError(self, "get_per_dim_components")

    def combine_per_dim_components(self, kparts: Union[np.ndarray, torch.Tensor], beta0: Union[np.ndarray, torch.Tensor], beta1: Union[np.ndarray, torch.Tensor], c: Union[np.ndarray, torch.Tensor], batch_params: dict, stable: bool) -> Union[np.ndarray, torch.Tensor]:
        """Combine per-dimension kernel components into the final kernel value.

        Args:
            kparts (Union[np.ndarray, torch.Tensor]): Per-dimension components from `get_per_dim_components`.
            beta0 (Union[np.ndarray, torch.Tensor]): Derivative orders for the first input.
            beta1 (Union[np.ndarray, torch.Tensor]): Derivative orders for the second input.
            c (Union[np.ndarray, torch.Tensor]): Coefficients of the derivative terms.
            batch_params (dict): Batch-broadcast `scale`/`lengthscales`, from `get_batch_params`.
            stable (bool): If `True`, use a numerically stabler product formula.

        Returns:
            Union[np.ndarray, torch.Tensor]: The kernel evaluation.
        """
        sc, v = self.combine_per_dim_components_raw_m1(
            kparts, beta0, beta1, c, batch_params, stable
        )
        k = sc + v
        return k

    def parsed___call__(self, x0, x1, beta0, beta1, c, batch_params, stable=False):
        """Evaluate the kernel by building then combining per-dimension components."""
        kparts = self.get_per_dim_components(x0, x1, beta0, beta1)
        k = self.combine_per_dim_components(
            kparts, beta0, beta1, c, batch_params, stable
        )
        return k


class KernelShiftInvar(AbstractSIDSIKernel):
    r"""Shift invariant kernel with smoothness $\boldsymbol{\alpha}$, product
    weights (lengthscales) $\boldsymbol{\gamma}$, and scale $S$:

    $$\begin{aligned} K(\boldsymbol{x},\boldsymbol{z}) &= S \prod_{j=1}^d
    \left(1+ \gamma_j \tilde{K}_{\alpha_j}((x_j - z_j) \mod 1)\right), \\
    \tilde{K}_\alpha(x) &= (-1)^{\alpha+1}\frac{(2 \pi)^{2 \alpha}}{(2\alpha)!}
    B_{2\alpha}(x) \end{aligned}$$

    where $B_n$ is the $n^\text{th}$ Bernoulli polynomial.

    Coordinate weights must be finite and nonnegative. A zero weight
    makes its factor one, so that coordinate does not affect the kernel.
    The default transform stores $\log(\gamma_j-\varepsilon)$ and requires
    $\gamma_j>\varepsilon$ (`EPS64`). Choose a compatible transform
    explicitly for smaller weights.

    For ordinary values, `kernel(x0, x1, stable=True, return_components=True)`
    returns the tuple `(C, R)` of scale and scaled remainder. The scale
    $C=S$ retains singleton point axes and broadcasts against $R$. Both
    components are NumPy arrays (scalars for an unbatched pair of points)
    or Torch tensors. The inherited `__call__` annotation describes only
    the usual single result, including `stable=True` alone.

    For a product $K=S\prod_j(1+a_j)$, start at $r_0=0$ and update
    $r_j=r_{j-1}(1+a_j)+a_j$. This gives $S r_d=K-S$ without subtracting
    the scale from a rounded product.

    Examples:
        >>> from qmcpy import Lattice, fftbr, ifftbr
        >>> n = 8
        >>> d = 4
        >>> lat = Lattice(d,seed=11)
        >>> x = lat(n)
        >>> x.shape
        (8, 4)
        >>> x.dtype
        dtype('float64')
        >>> kernel = KernelShiftInvar(
        ...     d = d,
        ...     alpha = list(range(1,d+1)),
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)])
        >>> k00 = kernel(x[0],x[0])
        >>> k00.item()
        91.23444453396341
        >>> k0 = kernel(x,x[0])
        >>> with np.printoptions(precision=2):
        ...     print(k0)
        [91.23 -2.32  5.69  5.69 12.7  -4.78 -4.78 12.7 ]
        >>> assert k0[0]==k00
        >>> kmat = kernel(x[:,None,:],x[None,:,:])
        >>> with np.printoptions(precision=2):
        ...     print(kmat)
        [[91.23 -2.32  5.69  5.69 12.7  -4.78 -4.78 12.7 ]
         [-2.32 91.23  5.69  5.69 -4.78 12.7  12.7  -4.78]
         [ 5.69  5.69 91.23 -2.32 12.7  -4.78 12.7  -4.78]
         [ 5.69  5.69 -2.32 91.23 -4.78 12.7  -4.78 12.7 ]
         [12.7  -4.78 12.7  -4.78 91.23 -2.32  5.69  5.69]
         [-4.78 12.7  -4.78 12.7  -2.32 91.23  5.69  5.69]
         [-4.78 12.7  12.7  -4.78  5.69  5.69 91.23 -2.32]
         [12.7  -4.78 -4.78 12.7   5.69  5.69 -2.32 91.23]]
        >>> assert (kmat[:,0]==k0).all()
        >>> lam = np.sqrt(n)*fftbr(k0)
        >>> y = np.random.Generator(np.random.PCG64(7)).uniform(low=0,high=1,size=(n))
        >>> np.allclose(ifftbr(fftbr(y)*lam),kmat@y)
        True
        >>> np.allclose(ifftbr(fftbr(y)/lam),np.linalg.solve(kmat,y))
        True
        >>> import torch
        >>> xtorch = torch.from_numpy(x)
        >>> kernel_torch = KernelShiftInvar(
        ...     d = d,
        ...     alpha = list(range(1,d+1)),
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)],
        ...     torchify = True)
        >>> kmat_torch = kernel_torch(xtorch[:,None,:],xtorch[None,:,:])
        >>> np.allclose(kmat_torch.detach().numpy(),kmat)
        True
        >>> kernel.single_integral_01d(x)
        array([10., 10., 10., 10., 10., 10., 10., 10.])
        >>> kernel_torch.single_integral_01d(xtorch)
        tensor([10., 10., 10., 10., 10., 10., 10., 10.], dtype=torch.float64,
               grad_fn=<AddBackward0>)

        Batch Params

        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelShiftInvar(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,2])
        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kfast = kernel(x[:,None,:,None,:],x[None,:,None,:,:])
        >>> kfast.shape
        (4, 3, 6, 6, 5, 5)
        >>> kstable = kernel(x[:,None,:,None,:],x[None,:,None,:,:],stable=True)
        >>> np.abs(kfast-kstable).max()
        np.float64(4.440892098500626e-16)
        >>> scale, remainder = kernel(x, x, stable=True, return_components=True)
        >>> np.array_equal(scale + remainder, kernel(x, x, stable=True))
        True
        >>> np.array_equal(remainder, kernel.kernel_minus_constant(x, x))
        True

        The log/exp pair uses $\log(\gamma)$ without the offset, so it
        accepts $10^{-18}$ but still requires strictly positive weights.
        The full kernel rounds to $C$ at both points.

        >>> import numpy as np
        >>> from qmcpy import KernelShiftInvar
        >>> from qmcpy.util.transforms import tf_exp, tf_exp_inv
        >>> kernel = KernelShiftInvar(
        ...     d=1, alpha=1, scale=2.5, weights=1e-18,
        ...     tfs_weights=(tf_exp_inv, tf_exp),
        ... )
        >>> x0, x1 = np.array([[0.0], [0.5]]), np.array([0.0])
        >>> C, R = kernel(x0, x1, stable=True, return_components=True)
        >>> print(kernel(x0, x1, stable=True) - C)
        [0. 0.]
        >>> print(R)
        [ 8.22467033e-18 -4.11233517e-18]

        Use the identity transform for fixed weights that include zero.
        Changing the first coordinate below leaves the remainder unchanged.

        >>> from qmcpy.util.transforms import tf_identity
        >>> k = KernelShiftInvar(2, alpha=1, weights=[0., 1e-18],
        ...                      tfs_weights=(tf_identity, tf_identity))
        >>> a = np.array([[0., 0.], [0.75, 0.]])
        >>> r = k.kernel_minus_constant(a, np.zeros(2))
        >>> bool(r[0] == r[1] and r[0] > 0)
        True

        With Torch, `tfs_weights=(tf_square_inv, tf_square)` keeps
        trainable weights nonnegative. For $\gamma=\theta^2$, the gradient
        $2\theta$ vanishes at zero. Restore a Torch state dictionary with
        the same transforms because it stores the raw parameters.

        Derivatives

        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> scale = rng.uniform(low=0,high=1,size=(1,))
        >>> lengthscales = rng.uniform(low=0,high=1,size=(3,))
        >>> kernel = KernelShiftInvar(
        ...     d = 3,
        ...     alpha = 3,
        ...     torchify = True,
        ...     scale = torch.from_numpy(scale),
        ...     lengthscales = torch.from_numpy(lengthscales))
        >>> x0 = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,))).requires_grad_(True)
        >>> x1 = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,))).requires_grad_(True)
        >>> x2 = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,))).requires_grad_(True)
        >>> x = torch.stack([x0,x1,x2],axis=-1)
        >>> z0 = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,))).requires_grad_(True)
        >>> z1 = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,))).requires_grad_(True)
        >>> z2 = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,))).requires_grad_(True)
        >>> z = torch.stack([z0,z1,z2],axis=-1)
        >>> c = torch.from_numpy(rng.uniform(low=0,high=1,size=(2,)))
        >>> beta0 = torch.tensor([
        ...     [1,0,0],
        ...     [0,2,0]])
        >>> beta1 = torch.tensor([
        ...     [0,0,2],
        ...     [2,1,0]])
        >>> with torch.no_grad():
        ...     y = kernel(x,z,beta0,beta1,c)
        >>> with np.printoptions(formatter={"float": lambda x: "%.2f"%x}):
        ...     y.numpy()
        array([1455.14, 9475.57, 7807.08, 2785.47])
        >>> y_no_deriv = kernel(x,z)
        >>> y_first = y_no_deriv.clone()
        >>> y_first = torch.autograd.grad(y_first,x0,grad_outputs=torch.ones_like(y_first,requires_grad=True),create_graph=True)[0]
        >>> y_first = torch.autograd.grad(y_first,z2,grad_outputs=torch.ones_like(y_first,requires_grad=True),create_graph=True)[0]
        >>> y_first = torch.autograd.grad(y_first,z2,grad_outputs=torch.ones_like(y_first,requires_grad=True),create_graph=True)[0]
        >>> y_second = y_no_deriv.clone()
        >>> y_second = torch.autograd.grad(y_second,x1,grad_outputs=torch.ones_like(y_second,requires_grad=True),create_graph=True)[0]
        >>> y_second = torch.autograd.grad(y_second,x1,grad_outputs=torch.ones_like(y_second,requires_grad=True),create_graph=True)[0]
        >>> y_second = torch.autograd.grad(y_second,z0,grad_outputs=torch.ones_like(y_second,requires_grad=True),create_graph=True)[0]
        >>> y_second = torch.autograd.grad(y_second,z0,grad_outputs=torch.ones_like(y_second,requires_grad=True),create_graph=True)[0]
        >>> y_second = torch.autograd.grad(y_second,z1,grad_outputs=torch.ones_like(y_second,requires_grad=True),create_graph=True)[0]
        >>> yhat = (y_first*c[0]+y_second*c[1]).detach()
        >>> with np.printoptions(formatter={"float": lambda x: "%.3f"%x}):
        ...     yhat.numpy()
        array([1455.140, 9475.570, 7807.076, 2785.473])
        >>> torch.allclose(y,yhat)
        True
        >>> kernel = KernelShiftInvar(
        ...     d = 3,
        ...     alpha = 3,
        ...     scale = scale,
        ...     lengthscales = lengthscales)
        >>> ynp = kernel(x.detach().numpy(),z.detach().numpy(),beta0.numpy(),beta1.numpy(),c.numpy())
        >>> with np.printoptions(formatter={"float": lambda x: "%.2f"%x}):
        ...     ynp
        array([1455.14, 9475.59, 7807.09, 2785.48])
        >>> np.allclose(ynp,y.numpy())
        True

    **References:**

    [1] V. Kaarnioja, F. Y. Kuo, and I. H. Sloan, "Lattice-based kernel approximation and serendipitous weights for parametric PDEs in very high dimensions," in *International Conference on Monte Carlo and Quasi-Monte Carlo Methods in Scientific Computing*. Cham: Springer International Publishing, 2022.
    """

    _LENGTHSCALE_CONSTRAINT = "NON-NEGATIVE"

    @staticmethod
    def _validate_weights(weights, transforms, torchify):
        """Check coordinate weights before the parser applies the inverse transform."""
        if torchify:
            import torch

            # Scalar parameters are broadcast using the default Torch dtype.
            values = weights * torch.ones(()) if np.isscalar(weights) else torch.as_tensor(weights)
            real = not values.is_complex() and values.dtype != torch.bool
            npt = torch
        else:
            values = np.asarray(weights)
            real = values.dtype.kind in "iuf"
            npt = np
        if not real or not (npt.isfinite(values) & (values >= 0)).all():
            raise ValueError("coordinate weights must be finite, real and nonnegative")

        if transforms is not None and len(transforms) != 2:
            return  # The shared parser reports malformed transform pairs.
        inverse = tf_exp_eps_inv if transforms is None else transforms[0]
        if inverse is tf_exp_eps_inv or inverse is tf_explinear_eps_inv:
            if (values <= EPS64).any():
                raise ValueError(
                    f"coordinate weights must exceed EPS64 ({EPS64}) for this transform. "
                    "Use tfs_weights=(tf_exp_inv, tf_exp) for strictly positive weights, "
                    "or (tf_identity, tf_identity) or (tf_square_inv, tf_square) to allow zero."
                )
        elif inverse is tf_exp_inv or inverse is npt.log or inverse is tf_explinear_inv:
            if (values == 0).any():
                raise ValueError("log transforms require strictly positive coordinate weights")
        elif inverse is tf_square_eps_inv and (values < EPS64).any():
            raise ValueError("tf_square_eps_inv requires coordinate weights at least EPS64")

        # A Python scalar or list can underflow in the default Torch dtype.
        # A rounded zero would silently disable that coordinate.
        if torchify and not isinstance(weights, npt.Tensor):
            if npt.count_nonzero(values) != np.count_nonzero(weights):
                raise ValueError("a coordinate weight rounded to zero. Pass weights as a torch.float64 tensor")

    def __init__(
        self,
        d: int,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        lengthscales: Union[None, np.ndarray, torch.Tensor] = None,
        alpha: Union[float, np.ndarray, torch.Tensor] = 2,
        shape_scale: Union[None, list] = None,
        shape_lengthscales: Union[None, list] = None,
        tfs_scale: Union[None, Tuple[Callable, Callable]] = None,
        tfs_lengthscales: Union[None, Tuple[Callable, Callable]] = None,
        torchify: bool = False,
        requires_grad_scale: Union[None, bool] = None,
        requires_grad_lengthscales: Union[None, bool] = None,
        device: Union[str, torch.device] = "cpu",
        compile_call: bool = False,
        compile_call_kwargs: Union[None, dict] = None,
        weights: Union[None, np.ndarray, torch.Tensor] = None,
        shape_weights: Union[None, list] = None,
        tfs_weights: Union[None, Tuple[Callable, Callable]] = None,
        requires_grad_weights: Union[None, bool] = None,
    ) -> None:
        r"""Initialize a KernelShiftInvar kernel.

        Args:
            d (int): Dimension.
            scale (Union[float, np.ndarray, torch.Tensor]): Scaling factor $S$.
            lengthscales (Union[None, np.ndarray, torch.Tensor]): Finite nonnegative product
                weights $(\gamma_1,\dots,\gamma_d)$. A zero weight ignores that coordinate.
                The default transform requires every weight to exceed `EPS64`.
            alpha (Union[float, np.ndarray, torch.Tensor]): Smoothness parameters
                $(\alpha_1,\dots,\alpha_d)$ where $\alpha_j \geq 1$ for
                $j=1,\dots,d$.
            shape_scale (Union[None, list]): Shape of `scale` when `np.isscalar(scale)`.
            shape_lengthscales (Union[None, list]): Shape of `lengthscales` when
                `np.isscalar(lengthscales)`
            tfs_scale (Union[None, Tuple[Callable, Callable]]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            tfs_lengthscales (Union[None, Tuple[Callable, Callable]]): The first argument
                transforms to the raw value to be optimized; the second applies
                the inverse transform.
            torchify (bool): If `True`, use the `torch` backend. Set to `True`
                if computing gradients with respect to inputs and/or
                hyperparameters.
            requires_grad_scale (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `scale`.
            requires_grad_lengthscales (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `lengthscales`.
            device (Union[str, torch.device]): If `torchify`, put things onto this device.
            compile_call (bool): If `True`, `torch.compile` the
                `parsed___call__` method.
            compile_call_kwargs (Union[None, dict]): When `compile_call` is `True`, pass
                these keyword arguments to `torch.compile`.
            weights (Union[None, np.ndarray, torch.Tensor]): Alias for
                `lengthscales`.
            shape_weights (Union[None, list]): Alias for `shape_lengthscales`.
            tfs_weights (Union[None, Tuple[Callable, Callable]]): Alias for
                `tfs_lengthscales`.
            requires_grad_weights (Union[None, bool]): Alias for
                `requires_grad_lengthscales`.
        """
        coordinate_weights = weights if weights is not None else lengthscales
        if coordinate_weights is not None:
            transforms = tfs_weights if tfs_weights is not None else tfs_lengthscales
            self._validate_weights(coordinate_weights, transforms, torchify)
        if shape_scale is None:
            shape_scale = [1]
        if compile_call_kwargs is None:
            compile_call_kwargs = {}
        super().__init__(
            d=d,
            scale=scale,
            lengthscales=lengthscales,
            alpha=alpha,
            shape_alpha=[d],
            alpha_endsize_ops=[d],
            shape_scale=shape_scale,
            shape_lengthscales=shape_lengthscales,
            tfs_alpha=(tf_identity, tf_identity),
            tfs_scale=tfs_scale,
            requires_grad_alpha=False,
            tfs_lengthscales=tfs_lengthscales,
            torchify=torchify,
            requires_grad_scale=requires_grad_scale,
            requires_grad_lengthscales=requires_grad_lengthscales,
            device=device,
            compile_call=compile_call,
            compile_call_kwargs=compile_call_kwargs,
            weights=weights,
            shape_weights=shape_weights,
            tfs_weights=tfs_weights,
            requires_grad_weights=requires_grad_weights,
        )
        if not self.npt.isfinite(self.raw_lengthscales).all():
            raise ValueError("coordinate weight transform must produce finite raw parameters")
        if not (self.alpha.shape == (self.d,)):
            raise AssertionError
        if not (all(int(alphaj) in BERNOULLIPOLYSDICT for alphaj in self.alpha)):
            raise AssertionError
        if self.torchify:
            import torch

            self.lgamma = torch.lgamma
        else:
            self.lgamma = scipy.special.loggamma

    def integral_components_01d(self) -> tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
        r"""Return the scale and two remainder integrals without sample points.

        The suffix `_01d` means integration over the full unit cube $[0,1]^d$.
        The periodic terms integrate to zero, so $I_R=0$. Shift invariance
        makes $R(x,x)$ constant, so one evaluation at the origin gives $H_R$.

        Returns:
            tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
                $(C,I_R,H_R)$. The scale broadcasts over the parameter batches
                of both remainders.

        Examples:
            >>> from qmcpy import KernelShiftInvar
            >>> kernel = KernelShiftInvar(1, alpha=1, weights=1.)
            >>> C, I_R, H_R = kernel.integral_components_01d()
            >>> np.allclose([C, I_R, H_R], [1, 0, np.pi**2 / 3])
            True
        """
        # Bernoulli polynomials use the coordinate dtype.
        dtype = self.npt.get_default_dtype() if self.torchify else np.float64
        for param in (self.raw_scale, self.raw_lengthscales, self.raw_alpha):
            dtype = self.npt.promote_types(dtype, param.dtype)
        origin = self.npt.zeros_like(self.raw_alpha, dtype=dtype)
        scale, diagonal = self(origin, origin, stable=True, return_components=True)
        # Keep the batch shape and zero gradients for both sets of parameters.
        double = 0 * scale + 0 * self.raw_lengthscales[..., 0]
        return scale, double, diagonal

    def diagonal_integral_minus_constant_01d(self) -> Union[np.ndarray, torch.Tensor]:
        r"""Integrate $R(x,x)$ directly over the unit cube $[0,1]^d$.

        Returns:
            Union[np.ndarray, torch.Tensor]: Constant diagonal remainder $H_R$
                for each parameter batch.
        """
        return self.integral_components_01d()[2]

    def diagonal_integral_01d(self) -> Union[np.ndarray, torch.Tensor]:
        r"""Integrate $K(x,x)$ over the unit cube $[0,1]^d$.

        Returns:
            Union[np.ndarray, torch.Tensor]: Constant diagonal $H_K$ for each
                parameter batch.
        """
        scale, _, diagonal = self.integral_components_01d()
        return scale + diagonal

    diagonal_integral_unit_cube = diagonal_integral_01d
    diagonal_integral_minus_constant_unit_cube = diagonal_integral_minus_constant_01d
    integral_components_unit_cube = integral_components_01d

    def kernel_minus_constant(
        self,
        x0: Union[np.ndarray, torch.Tensor],
        x1: Union[np.ndarray, torch.Tensor],
    ) -> Union[np.ndarray, torch.Tensor]:
        """Evaluate the scaled kernel remainder directly.

        Args:
            x0 (Union[np.ndarray, torch.Tensor]): First input, shape (..., d).
            x1 (Union[np.ndarray, torch.Tensor]): Second input, shape (..., d).

        Returns:
            Union[np.ndarray, torch.Tensor]: The ordinary kernel value minus its
                constant scale, with the same broadcasting as the kernel call.
        """
        return self(x0, x1, _return_remainder=True)

    def parsed___call__(
        self, x0, x1, beta0, beta1, c, batch_params, stable=False, *,
        return_components=False, _return_remainder=False,
    ):
        """Return the full kernel, its direct remainder or both stable components."""
        if not isinstance(return_components, (bool, np.bool_)):
            raise TypeError("return_components must be a boolean")
        if return_components:
            if _return_remainder:
                raise ValueError("return_components and _return_remainder are mutually exclusive")
            if not isinstance(stable, (bool, np.bool_)):
                raise TypeError("stable must be a boolean when returning components")
            if not stable:
                raise ValueError("return_components requires stable=True")
            if len(c) != 1 or c[0] != 1 or (beta0 != 0).any() or (beta1 != 0).any():
                raise ValueError("return_components supports only ordinary kernel values")
        elif not _return_remainder:
            return super().parsed___call__(x0, x1, beta0, beta1, c, batch_params, stable)

        kparts = self.get_per_dim_components(x0, x1, beta0, beta1)
        components = self.combine_per_dim_components_raw_m1(
            kparts, beta0, beta1, c, batch_params, stable=True
        )
        return components if return_components else components[1]

    def get_per_dim_components(self, x0, x1, beta0, beta1):
        """Per-dimension Bernoulli-polynomial components; see the class
        docstring for the kernel formula.
        """
        p = len(beta0)
        betasum = beta0 + beta1
        order = 2 * self.alpha - betasum
        if not ((
            2 <= order
        ).all()):
            raise AssertionError("order must all be at least 2, but got order = %s" % str(order))
        coeffs = (-1) ** (self.alpha + beta1 + 1) * self.npt.exp(
            2 * self.alpha * np.log(2 * np.pi) - self.lgamma(order + 1)
        )
        delta = (x0 - x1) % 1
        kperdim = coeffs * self.npt.stack(
            [
                self.npt.concatenate(
                    [
                        bernoulli_poly(int(order[l, j].item()), delta[..., j, None])
                        for j in range(self.d)
                    ],
                    -1,
                )
                for l in range(p)
            ],
            -2,
        )
        return kperdim


class KernelShiftInvarCombined(AbstractSIDSIKernel):
    r"""Shift invariant kernel with combination weights
    $\boldsymbol{\alpha}_1,\dots,\boldsymbol{\alpha}_d \in \mathbb{R}_{>0}^4$,
    product weights (lengthscales) $\boldsymbol{\gamma}$, and scale $S$:

    $$\begin{aligned} K(\boldsymbol{x},\boldsymbol{z}) &= S \prod_{j=1}^d
    \left(1+ \gamma_j \left(\sum_{p=1}^4 \alpha_{jp} \tilde{K}_p(x_j \mod 1
    z_j)\right)\right) \end{aligned}$$

    where, $\tilde{K}_p$ are defined in `KernelShiftInvar` for $p \in
    \{1,2,3,4\}$

    Examples:
        >>> from qmcpy import Lattice, fftbr, ifftbr
        >>> n = 8
        >>> d = 4
        >>> lat = Lattice(d,seed=11)
        >>> x = lat(n)
        >>> x.shape
        (8, 4)
        >>> x.dtype
        dtype('float64')
        >>> kernel = KernelShiftInvarCombined(
        ...     d = d,
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)])
        >>> k00 = kernel(x[0],x[0])
        >>> k00.item()
        117.22427096475315
        >>> k0 = kernel(x,x[0])
        >>> with np.printoptions(precision=2):
        ...     print(k0)
        [ 117.22  153.84   28.59   36.1  -139.83   77.1    -8.51   35.22]
        >>> assert k0[0]==k00
        >>> kmat = kernel(x[:,None,:],x[None,:,:])
        >>> with np.printoptions(precision=2):
        ...     print(kmat)
        [[ 117.22  153.84   36.1    28.59   35.22   -8.51   77.1  -139.83]
         [ 153.84  117.22   28.59   36.1    -8.51   35.22 -139.83   77.1 ]
         [  28.59   36.1   117.22  153.84 -139.83   77.1    35.22   -8.51]
         [  36.1    28.59  153.84  117.22   77.1  -139.83   -8.51   35.22]
         [-139.83   77.1    35.22   -8.51  117.22  153.84   36.1    28.59]
         [  77.1  -139.83   -8.51   35.22  153.84  117.22   28.59   36.1 ]
         [  -8.51   35.22 -139.83   77.1    28.59   36.1   117.22  153.84]
         [  35.22   -8.51   77.1  -139.83   36.1    28.59  153.84  117.22]]
        >>> assert (kmat[:,0]==k0).all()
        >>> lam = np.sqrt(n)*fftbr(k0)
        >>> y = np.random.Generator(np.random.PCG64(7)).uniform(low=0,high=1,size=(n))
        >>> np.allclose(ifftbr(fftbr(y)*lam),kmat@y)
        True
        >>> np.allclose(ifftbr(fftbr(y)/lam),np.linalg.solve(kmat,y))
        True
        >>> import torch
        >>> xtorch = torch.from_numpy(x)
        >>> kernel_torch = KernelShiftInvarCombined(
        ...     d = d,
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)],
        ...     torchify = True)
        >>> kmat_torch = kernel_torch(xtorch[:,None,:],xtorch[None,:,:])
        >>> np.allclose(kmat_torch.detach().numpy(),kmat)
        True
        >>> kernel.single_integral_01d(x)
        array([10., 10., 10., 10., 10., 10., 10., 10.])
        >>> kernel_torch.single_integral_01d(xtorch)
        tensor([10., 10., 10., 10., 10., 10., 10., 10.], dtype=torch.float64,
               grad_fn=<AddBackward0>)

        Batch Params

        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelShiftInvarCombined(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,2])
        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kfast = kernel(x[:,None,:,None,:],x[None,:,None,:,:])
        >>> kfast.shape
        (4, 3, 6, 6, 5, 5)
        >>> kstable = kernel(x[:,None,:,None,:],x[None,:,None,:,:],stable=True)
        >>> np.abs(kfast-kstable).max()
        np.float64(3.552713678800501e-15)

    **References:**

    [1] V. Kaarnioja, F. Y. Kuo, and I. H. Sloan, "Lattice-based kernel approximation and serendipitous weights for parametric PDEs in very high dimensions," in *International Conference on Monte Carlo and Quasi-Monte Carlo Methods in Scientific Computing*. Cham: Springer International Publishing, 2022.
    """

    def __init__(
        self,
        d: int,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        lengthscales: Union[None, np.ndarray, torch.Tensor] = None,
        alpha: Union[float, np.ndarray, torch.Tensor] = 1,
        shape_scale: Union[None, list] = None,
        shape_lengthscales: Union[None, list] = None,
        shape_alpha: Union[None, list] = None,
        tfs_scale: Union[None, Tuple[Callable, Callable]] = None,
        tfs_lengthscales: Union[None, Tuple[Callable, Callable]] = None,
        tfs_alpha: Union[None, Tuple[Callable, Callable]] = None,
        torchify: bool = False,
        requires_grad_scale: Union[None, bool] = None,
        requires_grad_lengthscales: Union[None, bool] = None,
        requires_grad_alpha: Union[None, bool] = None,
        device: Union[str, torch.device] = "cpu",
        compile_call: bool = False,
        compile_call_kwargs: Union[None, dict] = None,
        weights: Union[None, np.ndarray, torch.Tensor] = None,
        shape_weights: Union[None, list] = None,
        tfs_weights: Union[None, Tuple[Callable, Callable]] = None,
        requires_grad_weights: Union[None, bool] = None,
    ) -> None:
        r"""Initialize a KernelShiftInvarCombined kernel.

        Args:
            d (int): Dimension.
            scale (Union[float, np.ndarray, torch.Tensor]): Scaling factor $S$.
            lengthscales (Union[None, np.ndarray, torch.Tensor]): Product weights
                $(\gamma_1,\dots,\gamma_d)$.
            alpha (Union[float, np.ndarray, torch.Tensor]): Weights
                $\boldsymbol{\alpha}_1,\dots,\boldsymbol{\alpha}_d \in
                \mathbb{R}_{>0}^4$.
            shape_scale (Union[None, list]): Shape of `scale` when `np.isscalar(scale)`.
            shape_lengthscales (Union[None, list]): Shape of `lengthscales` when
                `np.isscalar(lengthscales)`
            shape_alpha (Union[None, list]): Shape of `alpha` when `np.isscalar(alpha)`
            tfs_scale (Union[None, Tuple[Callable, Callable]]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            tfs_lengthscales (Union[None, Tuple[Callable, Callable]]): The first argument
                transforms to the raw value to be optimized; the second applies
                the inverse transform.
            tfs_alpha (Union[None, Tuple[Callable, Callable]]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            torchify (bool): If `True`, use the `torch` backend. Set to `True`
                if computing gradients with respect to inputs and/or
                hyperparameters.
            requires_grad_scale (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `scale`.
            requires_grad_lengthscales (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `lengthscales`.
            requires_grad_alpha (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `alpha`.
            device (Union[str, torch.device]): If `torchify`, put things onto this device.
            compile_call (bool): If `True`, `torch.compile` the
                `parsed___call__` method.
            compile_call_kwargs (Union[None, dict]): When `compile_call` is `True`, pass
                these keyword arguments to `torch.compile`.
            weights (Union[None, np.ndarray, torch.Tensor]): Alias for
                `lengthscales`.
            shape_weights (Union[None, list]): Alias for `shape_lengthscales`.
            tfs_weights (Union[None, Tuple[Callable, Callable]]): Alias for
                `tfs_lengthscales`.
            requires_grad_weights (Union[None, bool]): Alias for
                `requires_grad_lengthscales`.
        """
        if shape_scale is None:
            shape_scale = [1]
        if compile_call_kwargs is None:
            compile_call_kwargs = {}
        super().__init__(
            d=d,
            scale=scale,
            lengthscales=lengthscales,
            alpha=alpha,
            alpha_endsize_ops=[d],
            shape_scale=shape_scale,
            shape_lengthscales=shape_lengthscales,
            shape_alpha=[4, d] if shape_alpha is None else shape_alpha,
            tfs_scale=tfs_scale,
            tfs_alpha=tfs_alpha,
            tfs_lengthscales=tfs_lengthscales,
            torchify=torchify,
            requires_grad_scale=requires_grad_scale,
            requires_grad_lengthscales=requires_grad_lengthscales,
            requires_grad_alpha=requires_grad_alpha,
            device=device,
            compile_call=compile_call,
            compile_call_kwargs=compile_call_kwargs,
            weights=weights,
            shape_weights=shape_weights,
            tfs_weights=tfs_weights,
            requires_grad_weights=requires_grad_weights,
        )
        if not (self.alpha.shape[-2:] == (4, d)):
            raise AssertionError
        if self.torchify:
            import torch

            self.lgamma = torch.lgamma
        else:
            self.lgamma = scipy.special.loggamma
        a = self.npt.arange(1, 5, **self.nptkwargs)
        self.coeffs = (-1) ** (a + 1) * self.npt.exp(
            2 * a * np.log(2 * np.pi) - self.lgamma(2 * a + 1)
        )

    def get_per_dim_components(self, x0, x1, beta0, beta1):
        """Per-dimension Bernoulli-polynomial components for orders 1-4,
        later combined by `combine_per_dim_components_raw_m1` weighted by
        `alpha`. Does not support derivatives (`beta0`/`beta1` must be zero).
        """
        p = len(beta0)
        if not ((beta0 == 0).all() and (
            beta1 == 0
        ).all()):
            raise AssertionError("KernelDSICombined does not support derivatives")
        delta = (x0 - x1) % 1
        kparts = [None] * 4
        kparts[0] = bernoulli_poly(1, delta)
        kparts[1] = bernoulli_poly(2, delta)
        kparts[2] = bernoulli_poly(3, delta)
        kparts[3] = bernoulli_poly(4, delta)
        kparts = self.coeffs[:, None] * self.npt.stack(kparts, -2)
        kperdim = self.npt.stack([kparts for j in range(p)], -2)
        return kperdim

    def combine_per_dim_components_raw_m1(
        self, kparts, beta0, beta1, c, batch_params, stable
    ):
        """Weight the order-1-4 components by `alpha` and sum, then delegate
        to the base class's combination logic.
        """
        kparts = (self.alpha[..., None, :, None, :] * kparts).sum(-3)
        return super().combine_per_dim_components_raw_m1(
            kparts, beta0, beta1, c, batch_params, stable
        )


class KernelDigShiftInvar(AbstractSIDSIKernel):
    r"""Digitally shift invariant kernel in base $b=2$ with smoothness
    $\boldsymbol{\alpha}$, product weights $\boldsymbol{\gamma}$, and scale
    $S$:

    $$\begin{aligned} K(\boldsymbol{x},\boldsymbol{z}) &= S \prod_{j=1}^d
    \left(1+ \gamma_j \tilde{K}_{\alpha_j}(x_j \oplus z_j)\right),
    \qquad\mathrm{where} \\ \tilde{K}_1(x) &= 6 \left(\frac{1}{6} - 2^{\lfloor
    \log_2(x) \rfloor -1}\right), \\ \tilde{K}_2(x) &= \sum_{k \in \mathbb{N}}
    \frac{\mathrm{wal}_k(x)}{2^{\mu_2(k)}} = -\beta(x) x +
    \frac{5}{2}\left[1-t_1(x)\right]-1, \\ \tilde{K}_3(x) &= \sum_{k \in
    \mathbb{N}} \frac{\mathrm{wal}_k(x)}{2^{\mu_3(k)}} =
    \beta(x)x^2-5\left[1-t_1(x)\right]x+\frac{43}{18}\left[1-t_2(x)\right]-1,
    \\ \tilde{K}_4(x) &= \sum_{k \in \mathbb{N}}
    \frac{\mathrm{wal}_k(x)}{2^{\mu_4(k)}} = -
    \frac{2}{3}\beta(x)x^3+5\left[1-t_1(x)\right]x^2 -
    \frac{43}{9}\left[1-t_2(x)\right]x
    +\frac{701}{294}\left[1-t_3(x)\right]+\beta(x)\left[\frac{1}{48}\sum_{a=0}^\infty
    \frac{\mathrm{wal}_{2^a}(x)}{2^{3a}} - \frac{1}{42}\right] - 1.
    \end{aligned}$$

    where

    - $x \oplus z$ is XOR between bits,
    - $\mathrm{wal}_k$ is the $k^\text{th}$ Walsh function,
    - $\beta(x) = - \lfloor \log_2(x) \rfloor$ and $t_\nu(x) = 2^{-\nu \beta(x)}$ where $\beta(0)=t_\nu(0) = 0$, and
    - and $\mu_\alpha$ is the Dick weight function which sums the first $\alpha$ largest indices of $1$ bits in the binary expansion of $k$
    e.g. $k=13=1101_2$ has 1-bit indexes $(4,3,1)$ so

    $$\mu_1(k) = 4, \mu_2(k) = 4+3, \mu_3(k) = 4+3+1 = \mu_4(k) = \mu_5(k) =
    \dots.$$

    Examples:
        >>> from qmcpy import DigitalNetB2, fwht
        >>> n = 8
        >>> d = 4
        >>> dnb2 = DigitalNetB2(d,seed=11)
        >>> x = dnb2(n,return_binary=True)
        >>> x.shape
        (8, 4)
        >>> x.dtype
        dtype('uint64')
        >>> kernel = KernelDigShiftInvar(
        ...     d = d,
        ...     t = dnb2.t,
        ...     alpha = list(range(1,d+1)),
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)])
        >>> k00 = kernel(x[0],x[0])
        >>> k00.item()
        34.490370029184525
        >>> k0 = kernel(x,x[0])
        >>> with np.printoptions(precision=2):
        ...     print(k0)
        [34.49  4.15  9.59  4.98 15.42  5.45 11.99  4.51]
        >>> assert k0[0]==k00
        >>> kmat = kernel(x[:,None,:],x[None,:,:])
        >>> with np.printoptions(precision=2):
        ...     print(kmat)
        [[34.49  4.15  9.59  4.98 15.42  5.45 11.99  4.51]
         [ 4.15 34.49  4.98  9.59  5.45 15.42  4.51 11.99]
         [ 9.59  4.98 34.49  4.15 11.99  4.51 15.42  5.45]
         [ 4.98  9.59  4.15 34.49  4.51 11.99  5.45 15.42]
         [15.42  5.45 11.99  4.51 34.49  4.15  9.59  4.98]
         [ 5.45 15.42  4.51 11.99  4.15 34.49  4.98  9.59]
         [11.99  4.51 15.42  5.45  9.59  4.98 34.49  4.15]
         [ 4.51 11.99  5.45 15.42  4.98  9.59  4.15 34.49]]
        >>> assert (kmat[:,0]==k0).all()
        >>> lam = np.sqrt(n)*fwht(k0)
        >>> y = np.random.Generator(np.random.PCG64(7)).uniform(low=0,high=1,size=(n))
        >>> np.allclose(fwht(fwht(y)*lam),kmat@y)
        True
        >>> np.allclose(fwht(fwht(y)/lam),np.linalg.solve(kmat,y))
        True
        >>> import torch
        >>> xtorch = bin_from_numpy_to_torch(x)
        >>> kernel_torch = KernelDigShiftInvar(
        ...     d = d,
        ...     t = dnb2.t,
        ...     alpha = list(range(1,d+1)),
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)],
        ...     torchify = True)
        >>> kmat_torch = kernel_torch(xtorch[:,None,:],xtorch[None,:,:])
        >>> np.allclose(kmat_torch.detach().numpy(),kmat)
        True
        >>> xf = to_float(x,dnb2.t)
        >>> kmat_from_floats = kernel(xf[:,None,:],xf[None,:,:])
        >>> np.allclose(kmat,kmat_from_floats)
        True
        >>> xftorch = to_float(xtorch,dnb2.t)
        >>> xftorch.dtype
        torch.float32
        >>> kmat_torch_from_floats = kernel_torch(xftorch[:,None,:],xftorch[None,:,:])
        >>> torch.allclose(kmat_torch_from_floats,kmat_torch)
        True
        >>> kernel.single_integral_01d(x)
        array([10., 10., 10., 10., 10., 10., 10., 10.])
        >>> kernel_torch.single_integral_01d(xtorch)
        tensor([10., 10., 10., 10., 10., 10., 10., 10.], grad_fn=<AddBackward0>)

        Batch Params

        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelDigShiftInvar(
        ...     d = 2,
        ...     t = 10,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,2])
        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kfast = kernel(x[:,None,:,None,:],x[None,:,None,:,:])
        >>> kfast.shape
        (4, 3, 6, 6, 5, 5)
        >>> kstable = kernel(x[:,None,:,None,:],x[None,:,None,:,:],stable=True)
        >>> np.abs(kfast-kstable).max()
        np.float64(4.440892098500626e-16)

    **References:**

    [1] J. Dick, "Walsh spaces containing smooth functions and quasi-Monte Carlo rules of arbitrary high order," *SIAM Journal on Numerical Analysis*, vol. 46, no. 3, pp. 1519-1553, 2008.

    [2] J. Dick, "The decay of the Walsh coefficients of smooth functions," *Bulletin of the Australian Mathematical Society*, vol. 80, no. 3, pp. 430-453, 2009.

    [3] R. Jagadeeswaran and F. J. Hickernell, "Fast automatic Bayesian cubature using Sobol' sampling," in *Advances in Modeling and Simulation: Festschrift for Pierre L'Ecuyer*. Cham: Springer International Publishing, 2022, pp. 301-318.

    [4] J. Rathinavel, "Fast automatic Bayesian cubature using matching kernels and designs," Ph.D. dissertation, Illinois Institute of Technology, 2019.

    [5] A. Sorokin, "A unified implementation of quasi-Monte Carlo generators, randomization routines, and fast kernel methods," arXiv preprint arXiv:2502.14256, 2025.
    """

    def __init__(
        self,
        d: int,
        t: Union[None, int] = None,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        lengthscales: Union[None, np.ndarray, torch.Tensor] = None,
        alpha: Union[float, np.ndarray, torch.Tensor] = 2,
        shape_scale: Union[None, list] = None,
        shape_lengthscales: Union[None, list] = None,
        tfs_scale: Union[None, Tuple[Callable, Callable]] = None,
        tfs_lengthscales: Union[None, Tuple[Callable, Callable]] = None,
        torchify: bool = False,
        requires_grad_scale: Union[None, bool] = None,
        requires_grad_lengthscales: Union[None, bool] = None,
        device: Union[str, torch.device] = "cpu",
        compile_call: bool = False,
        compile_call_kwargs: Union[None, dict] = None,
        weights: Union[None, np.ndarray, torch.Tensor] = None,
        shape_weights: Union[None, list] = None,
        tfs_weights: Union[None, Tuple[Callable, Callable]] = None,
        requires_grad_weights: Union[None, bool] = None,
    ) -> None:
        r"""Initialize a KernelDigShiftInvar kernel.

        Args:
            d (int): Dimension.
            t (Union[None, int]): number of bits in binary representations. Typically
                `dnb2.t` where `isinstance(dnb2,DigitalNetB2)`.
            scale (Union[float, np.ndarray, torch.Tensor]): Scaling factor $S$.
            lengthscales (Union[None, np.ndarray, torch.Tensor]): Product weights
                $(\gamma_1,\dots,\gamma_d)$.
            alpha (Union[float, np.ndarray, torch.Tensor]): Smoothness parameters
                $(\alpha_1,\dots,\alpha_d)$ where $\alpha_j \geq 1$ for
                $j=1,\dots,d$.
            shape_scale (Union[None, list]): Shape of `scale` when `np.isscalar(scale)`.
            shape_lengthscales (Union[None, list]): Shape of `lengthscales` when
                `np.isscalar(lengthscales)`
            tfs_scale (Union[None, Tuple[Callable, Callable]]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            tfs_lengthscales (Union[None, Tuple[Callable, Callable]]): The first argument
                transforms to the raw value to be optimized; the second applies
                the inverse transform.
            torchify (bool): If `True`, use the `torch` backend. Set to `True`
                if computing gradients with respect to inputs and/or
                hyperparameters.
            requires_grad_scale (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `scale`.
            requires_grad_lengthscales (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `lengthscales`.
            device (Union[str, torch.device]): If `torchify`, put things onto this device.
            compile_call (bool): If `True`, `torch.compile` the
                `parsed___call__` method.
            compile_call_kwargs (Union[None, dict]): When `compile_call` is `True`, pass
                these keyword arguments to `torch.compile`.
            weights (Union[None, np.ndarray, torch.Tensor]): Alias for
                `lengthscales`.
            shape_weights (Union[None, list]): Alias for `shape_lengthscales`.
            tfs_weights (Union[None, Tuple[Callable, Callable]]): Alias for
                `tfs_lengthscales`.
            requires_grad_weights (Union[None, bool]): Alias for
                `requires_grad_lengthscales`.
        """
        if shape_scale is None:
            shape_scale = [1]
        if compile_call_kwargs is None:
            compile_call_kwargs = {}
        super().__init__(
            d=d,
            scale=scale,
            lengthscales=lengthscales,
            alpha=alpha,
            shape_alpha=[d],
            alpha_endsize_ops=[d],
            shape_scale=shape_scale,
            shape_lengthscales=shape_lengthscales,
            tfs_alpha=(tf_identity, tf_identity),
            tfs_scale=tfs_scale,
            tfs_lengthscales=tfs_lengthscales,
            torchify=torchify,
            requires_grad_alpha=False,
            requires_grad_scale=requires_grad_scale,
            requires_grad_lengthscales=requires_grad_lengthscales,
            device=device,
            compile_call=compile_call,
            compile_call_kwargs=compile_call_kwargs,
            weights=weights,
            shape_weights=shape_weights,
            tfs_weights=tfs_weights,
            requires_grad_weights=requires_grad_weights,
        )
        if not (self.alpha.shape == (self.d,)):
            raise AssertionError
        self.set_t(t)
        if not (all(1 <= int(alphaj) <= 4 for alphaj in self.alpha)):
            raise AssertionError

    @property
    def t(self):
        """int: Number of bits used in the binary representation of inputs
        (see `set_t`). Must be set via `set_t` before use.
        """
        if self._t is None:
            raise ParameterError("please use set_t to set the t value")
        return self._t

    def set_t(self, t: Union[None, int]):
        """Set the number of bits `t` used to binarize inputs via `to_bin`.

        Args:
            t (Union[None, int]): Number of bits, `0 <= t <= 63` when
                `torchify` (`torch.int64` limit) or `0 <= t <= 64` otherwise
                (`np.uint64` limit). `None` clears the value, requiring a
                later call to `set_t` before the kernel can be evaluated.
        """
        if t is None:
            self._t = t
        else:
            if not (t % 1 == 0):
                raise AssertionError
            if self.torchify:
                if not (0 <= t <= 63):  # torch only supports torch.int64
                    raise AssertionError
            else:
                if not (0 <= t <= 64):  # numpy supports np.uint64
                    raise AssertionError
            self._t = t

    def get_per_dim_components(self, x0, x1, beta0, beta1):
        """Per-dimension weighted-Walsh-function components; see the class
        docstring for the kernel formula. Inputs are first binarized to `t` bits.
        """
        t = self.t
        x0 = to_bin(x0, t)
        x1 = to_bin(x1, t)
        p = len(beta0)
        betasum = beta0 + beta1
        order = self.alpha - betasum
        if not ((1 <= order).all() and (order <= 4).all()):
            raise AssertionError(
                "order must all be between 2 and 4, but got order = %s. Try increasing alpha"
                % str(order)
            )
        if not (not (
            (order == 1) * (self.alpha > 1)
        ).any()):
            raise AssertionError("taking the derivative of the order 2 digitally shift invariant kernel is not supported")
        ind = 1.0 * (betasum > 0)
        delta = x0 ^ x1
        kparts = [None] * p
        for l in range(p):
            kparts_l = [None] * self.d
            for j in range(self.d):
                deltaj = delta[..., j, None]
                if (
                    order[l, j] == 1
                ):  # order[j]=alpha[j] as we cannot take derivatives WRT the alpha=1 kernel and this cannot be the derivative of any kernels
                    flog2deltaj = -self.npt.inf * self.npt.ones(
                        deltaj.shape, **self.nptkwargs
                    )
                    pos = deltaj > 0
                    flog2deltaj[pos] = self.npt.floor(self.npt.log2(deltaj[pos])) - t
                    kparts_l[j] = 6 * (1 / 6 - 2 ** (flog2deltaj - 1))
                else:
                    kparts_l[j] = (
                        weighted_walsh_funcs(int(order[l, j]), deltaj[..., None], t)[
                            ..., 0
                        ]
                        - 1
                    )
            kparts[l] = self.npt.concatenate(kparts_l, -1)
        kparts = self.npt.stack(kparts, -2)
        kperdim = (-2) ** betasum * (ind + kparts)
        return kperdim


class KernelDigShiftInvarAdaptiveAlpha(AbstractSIDSIKernel):
    r"""Digitally shift invariant kernel in base $b=2$ with smoothness
    $\boldsymbol{\alpha} \geq \boldsymbol{0}$, product weights
    $\boldsymbol{\gamma}$, and scale $S$:

    $$\begin{aligned} K(\boldsymbol{x},\boldsymbol{z}) &= S \prod_{j=1}^d
    \left(1+ \gamma_j \tilde{K}_{\alpha_j}(x_j \oplus z_j)\right),
    \qquad\mathrm{where} \\ \tilde{K}_\alpha(x) &= \sum_{k \in \mathbb{N}}
    \frac{\mathrm{wal}_k(x)}{2^{{\alpha+1} (\mu_1(k)-1)}} =
    \frac{2^{\alpha+1}}{2^{\alpha+1}-2} -
    \left(\frac{2^{\alpha+1}}{2^{\alpha+1}-2}+1\right) 2^{\alpha(\lfloor
    \log_2(x) \rfloor+1)}, \\ \end{aligned}$$

    where

    - $x \oplus z$ is XOR between bits,
    - $\mathrm{wal}_k$ is the $k^\text{th}$ Walsh function,
    - $\beta(x) = - \lfloor \log_2(x) \rfloor$ and $t_\nu(x) = 2^{-\nu \beta(x)}$ where $\beta(0)=t_\nu(0) = 0$, and
    - and $\mu_\alpha$ is the Dick weight function which sums the first $\alpha$ largest indices of $1$ bits in the binary expansion of $k$
    e.g. $k=13=1101_2$ has 1-bit indexes $(4,3,1)$ so

    $$\mu_1(k) = 4, \mu_2(k) = 4+3, \mu_3(k) = 4+3+1 = \mu_4(k) = \mu_5(k) =
    \dots.$$

    Examples:
        >>> from qmcpy import DigitalNetB2, fwht
        >>> n = 8
        >>> d = 4
        >>> dnb2 = DigitalNetB2(d,seed=11)
        >>> x = dnb2(n,return_binary=True)
        >>> x.shape
        (8, 4)
        >>> x.dtype
        dtype('uint64')
        >>> kernel = KernelDigShiftInvarAdaptiveAlpha(
        ...     d = d,
        ...     t = dnb2.t,
        ...     alpha = list(range(1,d+1)),
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)])
        >>> k00 = kernel(x[0],x[0])
        >>> k00.item()
        48.084656084656096
        >>> k0 = kernel(x,x[0])
        >>> with np.printoptions(precision=2):
        ...     print(k0)
        [48.08  0.    9.38  0.   19.74  0.   14.84  0.  ]
        >>> assert k0[0]==k00
        >>> kmat = kernel(x[:,None,:],x[None,:,:])
        >>> with np.printoptions(precision=2):
        ...     print(kmat)
        [[48.08  0.    9.38  0.   19.74  0.   14.84  0.  ]
         [ 0.   48.08  0.    9.38  0.   19.74  0.   14.84]
         [ 9.38  0.   48.08  0.   14.84  0.   19.74  0.  ]
         [ 0.    9.38  0.   48.08  0.   14.84  0.   19.74]
         [19.74  0.   14.84  0.   48.08  0.    9.38  0.  ]
         [ 0.   19.74  0.   14.84  0.   48.08  0.    9.38]
         [14.84  0.   19.74  0.    9.38  0.   48.08  0.  ]
         [ 0.   14.84  0.   19.74  0.    9.38  0.   48.08]]
        >>> assert (kmat[:,0]==k0).all()
        >>> lam = np.sqrt(n)*fwht(k0)
        >>> y = np.random.Generator(np.random.PCG64(7)).uniform(low=0,high=1,size=(n))
        >>> np.allclose(fwht(fwht(y)*lam),kmat@y)
        True
        >>> np.allclose(fwht(fwht(y)/lam),np.linalg.solve(kmat,y))
        True
        >>> import torch
        >>> xtorch = bin_from_numpy_to_torch(x)
        >>> kernel_torch = KernelDigShiftInvarAdaptiveAlpha(
        ...     d = d,
        ...     t = dnb2.t,
        ...     alpha = list(range(1,d+1)),
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)],
        ...     torchify = True)
        >>> kmat_torch = kernel_torch(xtorch[:,None,:],xtorch[None,:,:])
        >>> np.allclose(kmat_torch.detach().numpy(),kmat,atol=1e-5)
        True
        >>> xf = to_float(x,dnb2.t)
        >>> kmat_from_floats = kernel(xf[:,None,:],xf[None,:,:])
        >>> np.allclose(kmat,kmat_from_floats)
        True
        >>> xftorch = to_float(xtorch,dnb2.t)
        >>> xftorch.dtype
        torch.float32
        >>> kmat_torch_from_floats = kernel_torch(xftorch[:,None,:],xftorch[None,:,:])
        >>> torch.allclose(kmat_torch_from_floats,kmat_torch)
        True
        >>> kernel.single_integral_01d(x)
        array([10., 10., 10., 10., 10., 10., 10., 10.])
        >>> kernel_torch.single_integral_01d(xtorch)
        tensor([10., 10., 10., 10., 10., 10., 10., 10.], grad_fn=<AddBackward0>)

        Batch Params

        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelDigShiftInvarAdaptiveAlpha(
        ...     d = 2,
        ...     t = 10,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,2])
        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kfast = kernel(x[:,None,:,None,:],x[None,:,None,:,:])
        >>> kfast.shape
        (4, 3, 6, 6, 5, 5)
        >>> kstable = kernel(x[:,None,:,None,:],x[None,:,None,:,:],stable=True)
        >>> np.abs(kfast-kstable).max()
        np.float64(4.440892098500626e-16)

    **References:**

    [1] J. Dick and F. Pillichshammer, "Multivariate integration in weighted Hilbert spaces based on Walsh functions and weighted Sobolev spaces," *Journal of Complexity*, vol. 21, no. 2, pp. 149-195, 2005.
    """

    def __init__(
        self,
        d: int,
        t: Union[None, int] = None,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        lengthscales: Union[None, np.ndarray, torch.Tensor] = None,
        alpha: Union[float, np.ndarray, torch.Tensor] = 1,
        shape_scale: Union[None, list] = None,
        shape_lengthscales: Union[None, list] = None,
        shape_alpha: Union[None, list] = None,
        tfs_scale: Union[None, Tuple[Callable, Callable]] = None,
        tfs_lengthscales: Union[None, Tuple[Callable, Callable]] = None,
        tfs_alpha: Union[None, Tuple[Callable, Callable]] = None,
        torchify: bool = False,
        requires_grad_scale: Union[None, bool] = None,
        requires_grad_lengthscales: Union[None, bool] = None,
        requires_grad_alpha: Union[None, bool] = None,
        device: Union[str, torch.device] = "cpu",
        compile_call: bool = False,
        compile_call_kwargs: Union[None, dict] = None,
        weights: Union[None, np.ndarray, torch.Tensor] = None,
        shape_weights: Union[None, list] = None,
        tfs_weights: Union[None, Tuple[Callable, Callable]] = None,
        requires_grad_weights: Union[None, bool] = None,
    ) -> None:
        r"""Initialize a KernelDigShiftInvarAdaptiveAlpha kernel.

        Args:
            d (int): Dimension.
            t (Union[None, int]): number of bits in binary representations. Typically
                `dnb2.t` where `isinstance(dnb2,DigitalNetB2)`.
            scale (Union[float, np.ndarray, torch.Tensor]): Scaling factor $S$.
            lengthscales (Union[None, np.ndarray, torch.Tensor]): Product weights
                $(\gamma_1,\dots,\gamma_d)$.
            alpha (Union[float, np.ndarray, torch.Tensor]): Smoothness parameters
                $(\alpha_1,\dots,\alpha_d)$ where $\alpha_j \geq 1$ for
                $j=1,\dots,d$.
            shape_scale (Union[None, list]): Shape of `scale` when `np.isscalar(scale)`.
            shape_lengthscales (Union[None, list]): Shape of `lengthscales` when
                `np.isscalar(lengthscales)`
            shape_alpha (Union[None, list]): Shape of `alpha` when `np.isscalar(alpha)`
            tfs_scale (Union[None, Tuple[Callable, Callable]]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            tfs_lengthscales (Union[None, Tuple[Callable, Callable]]): The first argument
                transforms to the raw value to be optimized; the second applies
                the inverse transform.
            tfs_alpha (Union[None, Tuple[Callable, Callable]]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            torchify (bool): If `True`, use the `torch` backend. Set to `True`
                if computing gradients with respect to inputs and/or
                hyperparameters.
            requires_grad_scale (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `scale`.
            requires_grad_lengthscales (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `lengthscales`.
            requires_grad_alpha (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `alpha`.
            device (Union[str, torch.device]): If `torchify`, put things onto this device.
            compile_call (bool): If `True`, `torch.compile` the
                `parsed___call__` method.
            compile_call_kwargs (Union[None, dict]): When `compile_call` is `True`, pass
                these keyword arguments to `torch.compile`.
            weights (Union[None, np.ndarray, torch.Tensor]): Alias for
                `lengthscales`.
            shape_weights (Union[None, list]): Alias for `shape_lengthscales`.
            tfs_weights (Union[None, Tuple[Callable, Callable]]): Alias for
                `tfs_lengthscales`.
            requires_grad_weights (Union[None, bool]): Alias for
                `requires_grad_lengthscales`.
        """
        if shape_scale is None:
            shape_scale = [1]
        if compile_call_kwargs is None:
            compile_call_kwargs = {}
        super().__init__(
            d=d,
            scale=scale,
            lengthscales=lengthscales,
            alpha=alpha,
            shape_alpha=[d] if shape_alpha is None else shape_alpha,
            alpha_endsize_ops=[d],
            shape_scale=shape_scale,
            shape_lengthscales=shape_lengthscales,
            tfs_alpha=tfs_alpha,
            tfs_scale=tfs_scale,
            tfs_lengthscales=tfs_lengthscales,
            torchify=torchify,
            requires_grad_alpha=requires_grad_alpha,
            requires_grad_scale=requires_grad_scale,
            requires_grad_lengthscales=requires_grad_lengthscales,
            device=device,
            compile_call=compile_call,
            compile_call_kwargs=compile_call_kwargs,
            weights=weights,
            shape_weights=shape_weights,
            tfs_weights=tfs_weights,
            requires_grad_weights=requires_grad_weights,
        )
        self.set_t(t)
        self.batch_param_names.append("alpha")

    @property
    def t(self):
        """int: Number of bits used in the binary representation of inputs
        (see `set_t`). Must be set via `set_t` before use.
        """
        if self._t is None:
            raise ParameterError("please use set_t to set the t value")
        return self._t

    def set_t(self, t: Union[None, int]):
        """Set the number of bits `t` used to binarize inputs via `to_bin`.

        Args:
            t (Union[None, int]): Number of bits, `0 <= t <= 63` when
                `torchify` (`torch.int64` limit) or `0 <= t <= 64` otherwise
                (`np.uint64` limit). `None` clears the value, requiring a
                later call to `set_t` before the kernel can be evaluated.
        """
        if t is None:
            self._t = t
        else:
            if not (t % 1 == 0):
                raise AssertionError
            if self.torchify:
                if not (0 <= t <= 63):  # torch only supports torch.int64
                    raise AssertionError
            else:
                if not (0 <= t <= 64):  # numpy supports np.uint64
                    raise AssertionError
            self._t = t

    def get_per_dim_components(self, x0, x1, beta0, beta1):
        """Per-dimension components with a per-XOR-bit-length adaptive
        smoothness; see the class docstring for the kernel formula. Inputs
        are first binarized to `t` bits. Does not support derivatives
        (`beta0`/`beta1` must be zero).
        """
        t = self.t
        x0 = to_bin(x0, t)
        x1 = to_bin(x1, t)
        if not ((beta0 == 0).all() and (
            beta1 == 0
        ).all()):
            raise AssertionError("KernelDigShiftInvarAdaptiveAlpha does not support taking derivatives")
        p = len(beta0)
        delta = x0 ^ x1
        flog2delta = self.npt.zeros(delta.shape, **self.nptkwargs)  # should be -inf
        pos = delta > 0
        flog2delta[pos] = self.npt.floor(self.npt.log2(delta[pos])) - t
        flog2deltas = self.npt.stack([flog2delta for j in range(p)], -2)
        return flog2deltas

    def combine_per_dim_components_raw_m1(
        self, flog2deltas, beta0, beta1, c, batch_params, stable
    ):
        """Combine per-XOR-bit-length components using a smoothness `alpha`
        that adapts to each bit length, then delegate to the base class's
        combination logic.
        """
        alpha = batch_params["alpha"]
        p2alphap1 = 2 ** (alpha + 1)
        nu = p2alphap1 / (p2alphap1 - 2)
        neginfs = flog2deltas == 0
        s = (nu + 1) * 2 ** (alpha * (flog2deltas + 1))
        kparts = nu - s
        kparts[neginfs] = (nu - 0 * s)[neginfs]
        return super().combine_per_dim_components_raw_m1(
            kparts, beta0, beta1, c, batch_params, stable
        )


class KernelDigShiftInvarCombined(AbstractSIDSIKernel):
    r"""Digitally shift invariant kernel in base $b=2$ with combination
    weights $\boldsymbol{\alpha}_1,\dots,\boldsymbol{\alpha}_d \in
    \mathbb{R}_{>0}^4$, smoothness $\boldsymbol{\alpha}$, product weights
    $\boldsymbol{\gamma}$, and scale $S$:

    $$\begin{aligned} K(\boldsymbol{x},\boldsymbol{z}) &= S \prod_{j=1}^d
    \left(1+ \gamma_j \left(\sum_{p=1}^4 \alpha_{jp} \tilde{K}_p(x_j \oplus
    z_j)\right)\right) \end{aligned}$$

    where, $\oplus$ is defined in the docs for `KernelDigShiftInvar` and so are
    $\tilde{K}_p$ for $p \in \{1,2,3,4\}$

    Examples:
        >>> from qmcpy import DigitalNetB2, fwht
        >>> n = 8
        >>> d = 4
        >>> dnb2 = DigitalNetB2(d,seed=11)
        >>> x = dnb2(n,return_binary=True)
        >>> x.shape
        (8, 4)
        >>> x.dtype
        dtype('uint64')
        >>> kernel = KernelDigShiftInvarCombined(
        ...     d = d,
        ...     t = dnb2.t,
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)])
        >>> k00 = kernel(x[0],x[0])
        >>> k00.item()
        306.66030731930863
        >>> k0 = kernel(x,x[0])
        >>> with np.printoptions(precision=2):
        ...     print(k0)
        [306.66  -1.65   6.88 -13.5   22.57  -9.34   7.99  -7.54]
        >>> assert k0[0]==k00
        >>> kmat = kernel(x[:,None,:],x[None,:,:])
        >>> with np.printoptions(precision=2):
        ...     print(kmat)
        [[306.66  -1.65   6.88 -13.5   22.57  -9.34   7.99  -7.54]
         [ -1.65 306.66 -13.5    6.88  -9.34  22.57  -7.54   7.99]
         [  6.88 -13.5  306.66  -1.65   7.99  -7.54  22.57  -9.34]
         [-13.5    6.88  -1.65 306.66  -7.54   7.99  -9.34  22.57]
         [ 22.57  -9.34   7.99  -7.54 306.66  -1.65   6.88 -13.5 ]
         [ -9.34  22.57  -7.54   7.99  -1.65 306.66 -13.5    6.88]
         [  7.99  -7.54  22.57  -9.34   6.88 -13.5  306.66  -1.65]
         [ -7.54   7.99  -9.34  22.57 -13.5    6.88  -1.65 306.66]]
        >>> assert (kmat[:,0]==k0).all()
        >>> lam = np.sqrt(n)*fwht(k0)
        >>> y = np.random.Generator(np.random.PCG64(7)).uniform(low=0,high=1,size=(n))
        >>> np.allclose(fwht(fwht(y)*lam),kmat@y)
        True
        >>> np.allclose(fwht(fwht(y)/lam),np.linalg.solve(kmat,y))
        True
        >>> import torch
        >>> xtorch = bin_from_numpy_to_torch(x)
        >>> kernel_torch = KernelDigShiftInvarCombined(
        ...     d = d,
        ...     t = dnb2.t,
        ...     scale = 10,
        ...     lengthscales = [1/j**2 for j in range(1,d+1)],
        ...     torchify = True)
        >>> kmat_torch = kernel_torch(xtorch[:,None,:],xtorch[None,:,:])
        >>> np.allclose(kmat_torch.detach().numpy(),kmat)
        True
        >>> xf = to_float(x,dnb2.t)
        >>> kmat_from_floats = kernel(xf[:,None,:],xf[None,:,:])
        >>> np.allclose(kmat,kmat_from_floats)
        True
        >>> xftorch = to_float(xtorch,dnb2.t)
        >>> xftorch.dtype
        torch.float32
        >>> kmat_torch_from_floats = kernel_torch(xftorch[:,None,:],xftorch[None,:,:])
        >>> torch.allclose(kmat_torch_from_floats,kmat_torch)
        True
        >>> kernel.single_integral_01d(x)
        array([10., 10., 10., 10., 10., 10., 10., 10.])
        >>> kernel_torch.single_integral_01d(xtorch)
        tensor([10., 10., 10., 10., 10., 10., 10., 10.], grad_fn=<AddBackward0>)

        Batch Params

        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelDigShiftInvarCombined(
        ...     d = 2,
        ...     t = 10,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,2])
        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kfast = kernel(x[:,None,:,None,:],x[None,:,None,:,:])
        >>> kfast.shape
        (4, 3, 6, 6, 5, 5)
        >>> kstable = kernel(x[:,None,:,None,:],x[None,:,None,:,:],stable=True)
        >>> np.abs(kfast-kstable).max()
        np.float64(8.881784197001252e-16)
    """

    def __init__(
        self,
        d: int,
        t: Union[None, int] = None,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        lengthscales: Union[None, np.ndarray, torch.Tensor] = None,
        alpha: Union[float, np.ndarray, torch.Tensor] = 1.0,
        shape_scale: Union[None, list] = None,
        shape_lengthscales: Union[None, list] = None,
        shape_alpha: Union[None, list] = None,
        tfs_scale: Union[None, Tuple[Callable, Callable]] = None,
        tfs_lengthscales: Union[None, Tuple[Callable, Callable]] = None,
        tfs_alpha: Union[None, Tuple[Callable, Callable]] = None,
        torchify: bool = False,
        requires_grad_scale: Union[None, bool] = None,
        requires_grad_lengthscales: Union[None, bool] = None,
        requires_grad_alpha: Union[None, bool] = None,
        device: Union[str, torch.device] = "cpu",
        compile_call: bool = False,
        compile_call_kwargs: Union[None, dict] = None,
        weights: Union[None, np.ndarray, torch.Tensor] = None,
        shape_weights: Union[None, list] = None,
        tfs_weights: Union[None, Tuple[Callable, Callable]] = None,
        requires_grad_weights: Union[None, bool] = None,
    ) -> None:
        r"""Initialize a KernelDigShiftInvarCombined kernel.

        Args:
            d (int): Dimension.
            t (Union[None, int]): number of bits in binary representations. Typically
                `dnb2.t` where `isinstance(dnb2,DigitalNetB2)`.
            scale (Union[float, np.ndarray, torch.Tensor]): Scaling factor $S$.
            lengthscales (Union[None, np.ndarray, torch.Tensor]): Product weights
                $(\gamma_1,\dots,\gamma_d)$.
            alpha (Union[float, np.ndarray, torch.Tensor]): Weights
                $\boldsymbol{\alpha}_1,\dots,\boldsymbol{\alpha}_d \in
                \mathbb{R}_{>0}^4$.
            shape_scale (Union[None, list]): Shape of `scale` when `np.isscalar(scale)`.
            shape_lengthscales (Union[None, list]): Shape of `lengthscales` when
                `np.isscalar(lengthscales)`
            shape_alpha (Union[None, list]): Shape of `alpha` when `np.isscalar(alpha)`
            tfs_scale (Union[None, Tuple[Callable, Callable]]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            tfs_lengthscales (Union[None, Tuple[Callable, Callable]]): The first argument
                transforms to the raw value to be optimized; the second applies
                the inverse transform.
            tfs_alpha (Union[None, Tuple[Callable, Callable]]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            torchify (bool): If `True`, use the `torch` backend. Set to `True`
                if computing gradients with respect to inputs and/or
                hyperparameters.
            requires_grad_scale (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `scale`.
            requires_grad_lengthscales (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `lengthscales`.
            requires_grad_alpha (Union[None, bool]): If `True` and `torchify`, set
                `requires_grad=True` for `alpha`.
            device (Union[str, torch.device]): If `torchify`, put things onto this device.
            compile_call (bool): If `True`, `torch.compile` the
                `parsed___call__` method.
            compile_call_kwargs (Union[None, dict]): When `compile_call` is `True`, pass
                these keyword arguments to `torch.compile`.
            weights (Union[None, np.ndarray, torch.Tensor]): Alias for
                `lengthscales`.
            shape_weights (Union[None, list]): Alias for `shape_lengthscales`.
            tfs_weights (Union[None, Tuple[Callable, Callable]]): Alias for
                `tfs_lengthscales`.
            requires_grad_weights (Union[None, bool]): Alias for
                `requires_grad_lengthscales`.
        """
        if shape_scale is None:
            shape_scale = [1]
        if compile_call_kwargs is None:
            compile_call_kwargs = {}
        super().__init__(
            d=d,
            scale=scale,
            lengthscales=lengthscales,
            alpha=alpha,
            shape_alpha=[4, d] if shape_alpha is None else shape_alpha,
            alpha_endsize_ops=[d],
            shape_scale=shape_scale,
            shape_lengthscales=shape_lengthscales,
            tfs_alpha=tfs_alpha,
            tfs_scale=tfs_scale,
            tfs_lengthscales=tfs_lengthscales,
            torchify=torchify,
            requires_grad_alpha=requires_grad_alpha,
            requires_grad_scale=requires_grad_scale,
            requires_grad_lengthscales=requires_grad_lengthscales,
            device=device,
            compile_call=compile_call,
            compile_call_kwargs=compile_call_kwargs,
            weights=weights,
            shape_weights=shape_weights,
            tfs_weights=tfs_weights,
            requires_grad_weights=requires_grad_weights,
        )
        self.set_t(t)
        if not (self.alpha.shape[-2:] == (4, d)):
            raise AssertionError

    @property
    def t(self):
        """int: Number of bits used in the binary representation of inputs
        (see `set_t`). Must be set via `set_t` before use.
        """
        if self._t is None:
            raise ParameterError("please use set_t to set the t value")
        return self._t

    def set_t(self, t: Union[None, int]):
        """Set the number of bits `t` used to binarize inputs via `to_bin`.

        Args:
            t (Union[None, int]): Number of bits, `0 <= t <= 63` when
                `torchify` (`torch.int64` limit) or `0 <= t <= 64` otherwise
                (`np.uint64` limit). `None` clears the value, requiring a
                later call to `set_t` before the kernel can be evaluated.
        """
        if t is None:
            self._t = t
        else:
            if not (t % 1 == 0):
                raise AssertionError
            if self.torchify:
                if not (0 <= t <= 63):  # torch only supports torch.int64
                    raise AssertionError
            else:
                if not (0 <= t <= 64):  # numpy supports np.uint64
                    raise AssertionError
            self._t = t

    def get_per_dim_components(self, x0, x1, beta0, beta1):
        """Per-dimension weighted-Walsh-function components for orders 1-4,
        later combined by `combine_per_dim_components_raw_m1` weighted by
        `alpha`; see the class docstring for the kernel formula. Inputs are
        first binarized to `t` bits. Does not support derivatives
        (`beta0`/`beta1` must be zero).
        """
        t = self.t
        x0 = to_bin(x0, t)
        x1 = to_bin(x1, t)
        p = len(beta0)
        if not ((beta0 == 0).all() and (
            beta1 == 0
        ).all()):
            raise AssertionError("KernelDSICombined does not support derivatives")
        delta = x0 ^ x1
        kparts = [None] * 4
        flog2deltaj = -self.npt.inf * self.npt.ones(delta.shape, **self.nptkwargs)
        pos = delta > 0
        flog2deltaj[pos] = self.npt.floor(self.npt.log2(delta[pos])) - t
        kparts[0] = 6 * (1 / 6 - 2 ** (flog2deltaj - 1))
        kparts[1] = weighted_walsh_funcs(2, delta, t) - 1
        kparts[2] = weighted_walsh_funcs(3, delta, t) - 1
        kparts[3] = weighted_walsh_funcs(4, delta, t) - 1
        kparts = self.npt.stack(kparts, -2)
        kperdim = self.npt.stack([kparts for j in range(p)], -2)
        return kperdim

    def combine_per_dim_components_raw_m1(
        self, kparts, beta0, beta1, c, batch_params, stable
    ):
        """Weight the order-1-4 components by `alpha` and sum, then delegate
        to the base class's combination logic.
        """
        kparts = (self.alpha[..., None, :, None, :] * kparts).sum(-3)
        return super().combine_per_dim_components_raw_m1(
            kparts, beta0, beta1, c, batch_params, stable
        )
