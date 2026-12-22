from __future__ import annotations

from math import factorial
from typing import TYPE_CHECKING, Union, Tuple, Callable
if TYPE_CHECKING:
    import torch

from .abstract_kernel import AbstractKernelScaleLengthscales
from ..discrete_distribution import DigitalNetB2
from ..util.transforms import tf_exp_eps, tf_exp_eps_inv
import numpy as np
import scipy.special


class AbstractKernelGaussianSE(AbstractKernelScaleLengthscales):
    r"""Abstract base class for Gaussian / squared-exponential-family kernels.

    The single integral uses the error function or a Gaussian series for
    coordinates in the unit interval and a normal CDF difference outside it.
    The CDF difference can still lose precision at large lengthscales for
    exterior coordinates. The double integral uses the coordinate factor
    $\sqrt{\pi}\operatorname{erf}(q)/q+\operatorname{expm1}(-q^2)/q^2$,
    where $q=1/(\sqrt{2}\lambda)$, and its series for small $q$.
    Even accurate full products can round to the scale. The integral remainder
    methods combine one-coordinate remainders directly.
    """

    AUTOGRADKERNEL = True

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

    def parsed___call__(self, *args, _return_remainder=False, **kwargs):
        """Evaluate the full kernel or its remainder on the prepared inputs."""
        if _return_remainder:
            return self._evaluate_remainder(*args, **kwargs)
        return self._evaluate_kernel(*args, **kwargs)

    def _evaluate_remainder(self, x0, x1, batch_params):
        scale = batch_params["scale"][..., 0]
        lengthscales = batch_params["lengthscales"]
        scaled_difference = (x0 - x1) / (np.sqrt(2) * lengthscales)
        z = -(scaled_difference**2).sum(-1)
        return scale * self.npt.expm1(z)

    def single_integral_minus_constant_01d(
        self, x: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        r"""Integrate $K(x,t)-C$ over the unit cube.

        Args:
            x (Union[np.ndarray, torch.Tensor]): Points in $[0,1]^d$ with shape
                (..., d), using the kernel's array backend.

        Returns:
            Union[np.ndarray, torch.Tensor]: Scaled integral remainders with
                the same batching and point axes as the single integral.

        Raises:
            AssertionError: If the input backend or shape is invalid.
            ValueError: If a point is outside the unit cube or nonfinite.
        """
        if not isinstance(x, self.nptarraytype) or x.ndim == 0 or x.shape[-1] != self.d:
            raise AssertionError("x must use the kernel backend and have shape (..., d)")
        if not ((x >= 0) & (x <= 1)).all():
            raise ValueError("x must contain finite points in the unit cube")
        batch_params = self.get_batch_params(x.ndim - 1)
        components = self._coordinate_integrals(batch_params["lengthscales"], x)
        return self._combine_integral_remainders(components, batch_params["scale"][..., 0])

    def double_integral_minus_constant_01d(self) -> Union[np.ndarray, torch.Tensor]:
        r"""Double-integrate $K(x,t)-C$ over the unit cube.

        Returns:
            Union[np.ndarray, torch.Tensor]: Scaled double integral remainders
                with the kernel parameter batch shape.
        """
        lengthscales = self.lengthscales
        lengthscales = self.npt.broadcast_to(lengthscales, (*lengthscales.shape[:-1], self.d))
        components = self._coordinate_integrals(lengthscales)
        return self._combine_integral_remainders(components, self.scale[..., 0])

    def _stable_double_integral_01d(self):
        """Multiply full coordinate integrals into the kernel scale."""
        factors = self._coordinate_integrals(self.lengthscales, remainder=False)
        factors = self.npt.broadcast_to(factors, (*factors.shape[:-1], self.d))

        # Accumulate into the scale so a tiny unscaled product need not underflow.
        result = self.scale[..., 0]
        for coordinate in range(self.d):
            result = result * factors[..., coordinate]
        return result

    def _coordinate_integrals(self, lengthscales, x=None, *, remainder=True):
        sqrt_two = np.sqrt(2)
        use_series = lengthscales >= sqrt_two
        # Both branches are evaluated, so give each safe widths outside its regime.
        series_lengths = self.npt.where(use_series, lengthscales, 2.0)
        a = ((1 / sqrt_two) / series_lengths)**2
        width = sqrt_two * self.npt.where(use_series, 1.0, lengthscales)

        # For a <= 1/4, the first omitted exponential term bounds the absolute
        # error by a**17 / 17!, even before integrating the unit-mass moments.
        series = 0.0
        for k in range(16, 0, -1):
            if x is None:
                moment = 2 / ((2*k + 1) * (2*k + 2))
            else:
                moment = (x**(2*k + 1) + (1 - x)**(2*k + 1)) / (2*k + 1)
            series = moment * (1 / factorial(k)) - a * series

        erf = self.npt.erf if self.torchify else scipy.special.erf
        # At argument 8, erf and expm1(-argument**2) are at their rounded
        # limiting values. Cap arguments before dividing by a tiny width.
        if x is None:
            q = 1 / self.npt.clip(width, 1/8, None)
            ordinary = np.sqrt(np.pi) * width * erf(q) + width**2 * self.npt.expm1(-q**2)
        else:
            left = self.npt.minimum(x, 8 * width) / width
            right = self.npt.minimum(1 - x, 8 * width) / width
            ordinary = (np.sqrt(np.pi) / 2) * width * (erf(left) + erf(right))
        series_remainder = -a * series
        if remainder:
            return self.npt.where(use_series, series_remainder, ordinary - 1)
        return self.npt.where(use_series, 1 + series_remainder, ordinary)

    @staticmethod
    def _combine_integral_remainders(components, scale):
        remainder = components[..., 0]
        for coordinate in range(1, components.shape[-1]):
            component = components[..., coordinate]
            remainder = remainder * (1 + component) + component
        return scale * remainder

    def parsed_single_integral_01d(self, x: Union[np.ndarray, torch.Tensor], batch_params: dict) -> Union[np.ndarray, torch.Tensor]:
        """Analytic single integral of the Gaussian/SE-family kernel over `[0,1]^d`.

        Args:
            x (Union[np.ndarray, torch.Tensor]): Points of shape `(...,d)`,
                possibly outside the unit cube.
            batch_params (dict): Batch-broadcast `scale`/`lengthscales`, from `get_batch_params`.

        Returns:
            Union[np.ndarray, torch.Tensor]: Shape `(...,)` integral kernel evaluations.
        """
        lengthscales = batch_params["lengthscales"]
        inside = (x >= 0) & (x <= 1)
        # The series bound requires both distances to the endpoints to be <= 1.
        factors = self._coordinate_integrals(
            lengthscales, self.npt.where(inside, x, 0.0), remainder=False
        )
        if not inside.all():
            # Keep the original CDF formula only for exterior coordinates.
            widths = self.npt.where(inside, 1.0, lengthscales)
            lb = self.nptarray([0], **self.nptkwargs)
            ub = self.nptarray([1], **self.nptkwargs)
            if self.torchify:
                norm = self.npt.distributions.Normal(x, widths)
                cdf_diff = norm.cdf(ub) - norm.cdf(lb)
            else:
                cdf_diff = scipy.special.ndtr((ub - x) / widths) - scipy.special.ndtr((lb - x) / widths)
            factors = self.npt.where(inside, factors, np.sqrt(2 * np.pi) * widths * cdf_diff)

        result = batch_params["scale"][..., 0]
        for coordinate in range(self.d):
            result = result * factors[..., coordinate]
        return result

    def double_integral_01d(self) -> Union[np.ndarray, torch.Tensor]:
        """Analytic double integral of the Gaussian/SE-family kernel over `[0,1]^d x [0,1]^d`.

        Returns:
            Union[np.ndarray, torch.Tensor]: Double integral kernel evaluations.
        """
        return self._stable_double_integral_01d()


class KernelGaussian(AbstractKernelGaussianSE):
    r"""Gaussian / Squared Exponential kernel implemented using the product of
    exponentials.

    $$K(\boldsymbol{x},\boldsymbol{z}) = S \prod_{j=1}^d
    \exp\left(-\left(\frac{x_j-z_j}{\sqrt{2} \gamma_j}\right)^2\right)$$

    Examples:
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelGaussian(d=2)
        >>> x = rng.uniform(low=0,high=1,size=(4,2))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        array([1., 1., 1., 1.])
        >>> kernel(x[:,None,:],x[None,:,:])
        array([[1.        , 0.78888466, 0.9483142 , 0.8228498 ],
               [0.78888466, 1.        , 0.72380317, 0.62226176],
               [0.9483142 , 0.72380317, 1.        , 0.95613874],
               [0.8228498 , 0.62226176, 0.95613874, 1.        ]])

        Multiple randomizations

        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (6, 6, 5, 5)

        Batch hyperparameters

        >>> kernel = KernelGaussian(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1])
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (4, 3, 6, 6, 5, 5)

        Integrals

        >>> kernel = KernelGaussian(
        ...     d = 2,
        ...     scale = rng.uniform(low=0,high=1,size=(3,1,)),
        ...     lengthscales = rng.uniform(low=0,high=1,size=(1,2)))
        >>> kintint = kernel.double_integral_01d()
        >>> kintint
        array([0.50079567, 0.11125229, 0.34760005])
        >>> x_qmc_4d = DigitalNetB2(4,seed=7)(2**16)
        >>> kintint_qmc = kernel(x_qmc_4d[:,:2],x_qmc_4d[:,2:]).mean(1)
        >>> kintint_qmc
        array([0.5007959 , 0.11125234, 0.34760021])
        >>> with np.printoptions(formatter={"float":lambda x: "%.1e"%x}):
        ...     np.abs(kintint-kintint_qmc)
        array([2.3e-07, 5.1e-08, 1.6e-07])
        >>> x = rng.uniform(low=0,high=1,size=(4,2))
        >>> kint = kernel.single_integral_01d(x)
        >>> kint
        array([[0.54610372, 0.4272801 , 0.43001936, 0.44688778],
               [0.12131753, 0.09492073, 0.09552926, 0.0992766 ],
               [0.37904817, 0.29657323, 0.29847453, 0.31018283]])
        >>> x_qmc_2d = DigitalNetB2(2,seed=7)(2**16)
        >>> kint_qmc = kernel(x[:,None,:],x_qmc_2d).mean(-1)
        >>> kint_qmc
        array([[0.54610372, 0.4272801 , 0.43001936, 0.44688778],
               [0.12131753, 0.09492073, 0.09552926, 0.0992766 ],
               [0.37904817, 0.29657323, 0.29847453, 0.31018283]])
        >>> with np.printoptions(formatter={"float":lambda x: "%.1e"%x}):
        ...     np.abs(kint-kint_qmc)
        array([[2.2e-13, 4.0e-13, 4.2e-12, 3.9e-12],
               [4.8e-14, 8.9e-14, 9.4e-13, 8.8e-13],
               [1.5e-13, 2.8e-13, 2.9e-12, 2.7e-12]])
        >>> k_1l = KernelGaussian(d=2,lengthscales=[.5])
        >>> k_2l = KernelGaussian(d=2,lengthscales=[.5,.5])
        >>> print("%.5f"%k_2l.double_integral_01d())
        0.58363
        >>> print("%.5f"%k_1l.double_integral_01d())
        0.58363
        >>> k_1l.single_integral_01d(x)
        array([0.58119655, 0.46559577, 0.57603494, 0.53494393])
        >>> k_2l.single_integral_01d(x)
        array([0.58119655, 0.46559577, 0.57603494, 0.53494393])

        PyTorch

        >>> import torch
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelGaussian(d=2,torchify=True)
        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,2)))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        tensor([1., 1., 1., 1.], dtype=torch.float64, grad_fn=<MulBackward0>)
        >>> kernel(x[:,None,:],x[None,:,:])
        tensor([[1.0000, 0.7889, 0.9483, 0.8228],
                [0.7889, 1.0000, 0.7238, 0.6223],
                [0.9483, 0.7238, 1.0000, 0.9561],
                [0.8228, 0.6223, 0.9561, 1.0000]], dtype=torch.float64,
               grad_fn=<MulBackward0>)

        Multiple randomizations

        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(6,5,2)))
        >>> kernel(x,x).shape
        torch.Size([6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([6, 6, 5, 5])

        Batch hyperparameters

        >>> kernel = KernelGaussian(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1],
        ...     torchify = True)
        >>> kernel(x,x).shape
        torch.Size([4, 3, 6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([4, 3, 6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([4, 3, 6, 6, 5, 5])

        Integrals

        >>> kernel = KernelGaussian(
        ...     d = 2,
        ...     torchify = True,
        ...     scale = torch.from_numpy(rng.uniform(low=0,high=1,size=(3,1,))),
        ...     lengthscales = torch.from_numpy(rng.uniform(low=0,high=1,size=(1,2))),
        ...     requires_grad_scale = False,
        ...     requires_grad_lengthscales = False)
        >>> kintint = kernel.double_integral_01d()
        >>> kintint
        tensor([0.5008, 0.1113, 0.3476], dtype=torch.float64)
        >>> x_qmc_4d = torch.from_numpy(DigitalNetB2(4,seed=7)(2**16))
        >>> kintint_qmc = kernel(x_qmc_4d[:,:2],x_qmc_4d[:,2:]).mean(1)
        >>> kintint_qmc
        tensor([0.5008, 0.1113, 0.3476], dtype=torch.float64)
        >>> with np.printoptions(formatter={"float":lambda x: "%.1e"%x}):
        ...     torch.abs(kintint-kintint_qmc).numpy()
        array([2.3e-07, 5.1e-08, 1.6e-07])
        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,2)))
        >>> kint = kernel.single_integral_01d(x)
        >>> kint
        tensor([[0.5461, 0.4273, 0.4300, 0.4469],
                [0.1213, 0.0949, 0.0955, 0.0993],
                [0.3790, 0.2966, 0.2985, 0.3102]], dtype=torch.float64)
        >>> x_qmc_2d = torch.from_numpy(DigitalNetB2(2,seed=7)(2**16))
        >>> kint_qmc = kernel(x[:,None,:],x_qmc_2d).mean(-1)
        >>> kint_qmc
        tensor([[0.5461, 0.4273, 0.4300, 0.4469],
                [0.1213, 0.0949, 0.0955, 0.0993],
                [0.3790, 0.2966, 0.2985, 0.3102]], dtype=torch.float64)
        >>> with np.printoptions(formatter={"float":lambda x: "%.1e"%x}):
        ...     torch.abs(kint-kint_qmc).numpy()
        array([[2.2e-13, 4.0e-13, 4.2e-12, 3.9e-12],
               [4.8e-14, 8.9e-14, 9.4e-13, 8.8e-13],
               [1.5e-13, 2.8e-13, 2.9e-12, 2.7e-12]])
        >>> k_1l = KernelGaussian(d=2,lengthscales=[.5],torchify=True)
        >>> k_2l = KernelGaussian(d=2,lengthscales=[.5,.5],torchify=True)
        >>> k_2l.double_integral_01d()
        tensor(0.5836, grad_fn=<MulBackward0>)
        >>> k_1l.double_integral_01d()
        tensor(0.5836, grad_fn=<MulBackward0>)
        >>> k_1l.single_integral_01d(x)
        tensor([0.5812, 0.4656, 0.5760, 0.5349], dtype=torch.float64,
               grad_fn=<MulBackward0>)
        >>> k_2l.single_integral_01d(x)
        tensor([0.5812, 0.4656, 0.5760, 0.5349], dtype=torch.float64,
               grad_fn=<MulBackward0>)

        Derivatives

        >>> kernel = KernelGaussian(
        ...     d = 3,
        ...     torchify = True,
        ...     scale = torch.from_numpy(rng.uniform(low=0,high=1,size=(1,))),
        ...     lengthscales = torch.from_numpy(rng.uniform(low=0,high=1,size=(3,))))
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
        >>> y
        tensor([ 97.6657,   3.8621, -65.9329,  -1.1932], dtype=torch.float64)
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
        >>> yhat
        tensor([ 97.6657,   3.8621, -65.9329,  -1.1932], dtype=torch.float64)
        >>> torch.allclose(y,yhat)
        True
    """

    def _evaluate_kernel(self, x0, x1, batch_params):
        """Gaussian / squared exponential kernel evaluation via a direct
        elementwise formula; see the class docstring for the formula.
        """
        scale = batch_params["scale"][..., 0]
        lengthscales = batch_params["lengthscales"]
        k = scale * self.npt.exp(
            -(((x0 - x1) / (np.sqrt(2) * lengthscales)) ** 2)
        ).prod(-1)
        return k


class KernelSquaredExponential(AbstractKernelGaussianSE):
    r"""Gaussian / Squared Exponential kernel implemented using the pairwise
    distance function. Please use `KernelGaussian` when using derivative
    information.

    $$K(\boldsymbol{x},\boldsymbol{z}) = S
    \exp\left(-d_{\boldsymbol{\gamma}}^2(\boldsymbol{x},\boldsymbol{z})\right),
    \qquad d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z}) =
    \left\lVert\frac{\boldsymbol{x}-\boldsymbol{z}}{\sqrt{2}\boldsymbol{\gamma}}\right\rVert_2.$$

    Examples:
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelSquaredExponential(d=2)
        >>> x = rng.uniform(low=0,high=1,size=(4,2))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        array([1., 1., 1., 1.])
        >>> kernel(x[:,None,:],x[None,:,:])
        array([[1.        , 0.78888466, 0.9483142 , 0.8228498 ],
               [0.78888466, 1.        , 0.72380317, 0.62226176],
               [0.9483142 , 0.72380317, 1.        , 0.95613874],
               [0.8228498 , 0.62226176, 0.95613874, 1.        ]])

        Multiple randomizations

        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (6, 6, 5, 5)

        Batch hyperparameters

        >>> kernel = KernelSquaredExponential(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1])
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (4, 3, 6, 6, 5, 5)

        PyTorch

        >>> import torch
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelSquaredExponential(d=2,torchify=True)
        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,2)))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        tensor([1., 1., 1., 1.], dtype=torch.float64, grad_fn=<MulBackward0>)
        >>> kernel(x[:,None,:],x[None,:,:])
        tensor([[1.0000, 0.7889, 0.9483, 0.8228],
                [0.7889, 1.0000, 0.7238, 0.6223],
                [0.9483, 0.7238, 1.0000, 0.9561],
                [0.8228, 0.6223, 0.9561, 1.0000]], dtype=torch.float64,
               grad_fn=<MulBackward0>)

        Multiple randomizations

        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(6,5,2)))
        >>> kernel(x,x).shape
        torch.Size([6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([6, 6, 5, 5])

        Batch hyperparameters

        >>> kernel = KernelSquaredExponential(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1],
        ...     torchify = True)
        >>> kernel(x,x).shape
        torch.Size([4, 3, 6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([4, 3, 6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([4, 3, 6, 6, 5, 5])
    """

    def _evaluate_kernel(self, x0, x1, batch_params):
        """Gaussian / squared exponential kernel evaluation via the pairwise
        distance function; see the class docstring for the formula.
        """
        scale = batch_params["scale"][..., 0]
        lengthscales = batch_params["lengthscales"]
        rdists = self.rel_pairwise_dist_func(x0, x1, lengthscales)
        k = scale * self.npt.exp(-(rdists**2))
        return k


class KernelRationalQuadratic(AbstractKernelScaleLengthscales):
    r"""Rational Quadratic kernel

    $$K(\boldsymbol{x},\boldsymbol{z}) = S
    \left(1+\frac{d_{\boldsymbol{\gamma}}^2(\boldsymbol{x},\boldsymbol{z})}{\alpha}\right)^{-\alpha},
    \qquad d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z}) =
    \left\lVert\frac{\boldsymbol{x}-\boldsymbol{z}}{\sqrt{2}\boldsymbol{\gamma}}\right\rVert_2.$$

    Examples:
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelRationalQuadratic(d=2)
        >>> x = rng.uniform(low=0,high=1,size=(4,2))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        array([1., 1., 1., 1.])
        >>> kernel(x[:,None,:],x[None,:,:])
        array([[1.        , 0.80831912, 0.94960504, 0.83683297],
               [0.80831912, 1.        , 0.75572321, 0.67824456],
               [0.94960504, 0.75572321, 1.        , 0.95707312],
               [0.83683297, 0.67824456, 0.95707312, 1.        ]])

        Multiple randomizations

        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (6, 6, 5, 5)

        Batch hyperparameters

        >>> kernel = KernelRationalQuadratic(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1])
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (4, 3, 6, 6, 5, 5)

        PyTorch

        >>> import torch
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelRationalQuadratic(d=2,torchify=True)
        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,2)))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        tensor([1., 1., 1., 1.], dtype=torch.float64, grad_fn=<MulBackward0>)
        >>> kernel(x[:,None,:],x[None,:,:])
        tensor([[1.0000, 0.8083, 0.9496, 0.8368],
                [0.8083, 1.0000, 0.7557, 0.6782],
                [0.9496, 0.7557, 1.0000, 0.9571],
                [0.8368, 0.6782, 0.9571, 1.0000]], dtype=torch.float64,
               grad_fn=<MulBackward0>)

        Multiple randomizations

        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(6,5,2)))
        >>> kernel(x,x).shape
        torch.Size([6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([6, 6, 5, 5])

        Batch hyperparameters

        >>> kernel = KernelRationalQuadratic(
        ...     d = 2,
        ...     shape_alpha = [4,3,1],
        ...     shape_lengthscales = [3,1],
        ...     torchify = True)
        >>> kernel(x,x).shape
        torch.Size([4, 3, 6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([4, 3, 6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([4, 3, 6, 6, 5, 5])
    """

    AUTOGRADKERNEL = True

    def __init__(
        self,
        d: int,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        lengthscales: Union[float, np.ndarray, torch.Tensor] = 1.0,
        alpha: Union[float, np.ndarray, torch.Tensor] = 1.0,
        shape_scale: Union[None, list] = None,
        shape_lengthscales: Union[None, list] = None,
        shape_alpha: Union[None, list] = None,
        tfs_scale: Tuple[Callable, Callable] = (tf_exp_eps_inv, tf_exp_eps),
        tfs_lengthscales: Tuple[Callable, Callable] = (tf_exp_eps_inv, tf_exp_eps),
        tfs_alpha: Tuple[Callable, Callable] = (tf_exp_eps_inv, tf_exp_eps),
        torchify: bool = False,
        requires_grad_scale: bool = True,
        requires_grad_lengthscales: bool = True,
        requires_grad_alpha: bool = True,
        device: Union[str, torch.device] = "cpu",
        compile_call: bool = False,
        compile_call_kwargs: Union[None, dict] = None,
    ) -> None:
        r"""Initialize a KernelRationalQuadratic kernel.

        Args:
            d (int): Dimension.
            scale (Union[float, np.ndarray, torch.Tensor]): Scaling factor $S$.
            lengthscales (Union[float, np.ndarray, torch.Tensor]): Lengthscales
                $\boldsymbol{\gamma}$.
            alpha (Union[float, np.ndarray, torch.Tensor]): Scale mixture parameter
                $\alpha$.
            shape_scale (Union[None, list]): Shape of `scale` when `np.isscalar(scale)`.
            shape_lengthscales (Union[None, list]): Shape of `lengthscales` when
                `np.isscalar(lengthscales)`
            shape_alpha (Union[None, list]): Shape of `alpha` when `np.isscalar(alpha)`
            tfs_scale (Tuple[Callable, Callable]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            tfs_lengthscales (Tuple[Callable, Callable]): The first argument
                transforms to the raw value to be optimized; the second applies
                the inverse transform.
            tfs_alpha (Tuple[Callable, Callable]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            torchify (bool): If `True`, use the `torch` backend. Set to `True`
                if computing gradients with respect to inputs and/or
                hyperparameters.
            requires_grad_scale (bool): If `True` and `torchify`, set
                `requires_grad=True` for `scale`.
            requires_grad_lengthscales (bool): If `True` and `torchify`, set
                `requires_grad=True` for `lengthscales`.
            requires_grad_alpha (bool): If `True` and `torchify`, set
                `requires_grad=True` for `alpha`.
            device (Union[str, torch.device]): If `torchify`, put things onto this device.
            compile_call (bool): If `True`, `torch.compile` the
                `parsed___call__` method.
            compile_call_kwargs (Union[None, dict]): When `compile_call` is `True`, pass
                these keyword arguments to `torch.compile`.
        """
        if shape_scale is None:
            shape_scale = [1]
        if shape_alpha is None:
            shape_alpha = [1]
        if compile_call_kwargs is None:
            compile_call_kwargs = {}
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
            endsize_ops=[1],
            constraints=["POSITIVE"],
        )
        self.tfs_alpha = tfs_alpha
        self.batch_param_names.append("alpha")

    @property
    def alpha(self):
        """Union[np.ndarray, torch.Tensor]: The shape/mixture parameter
        $\alpha$, computed from the raw stored value via `tfs_alpha`'s inverse transform.
        """
        return self.tfs_alpha[1](self.raw_alpha)

    def parsed___call__(self, x0, x1, batch_params):
        """Rational quadratic kernel evaluation; see the class docstring for the formula."""
        scale = batch_params["scale"][..., 0]
        lengthscales = batch_params["lengthscales"]
        alpha = batch_params["alpha"][..., 0]
        rdists = self.rel_pairwise_dist_func(x0, x1, lengthscales)
        k = scale * (1 + rdists**2 / alpha) ** (-alpha)
        return k


class KernelMatern12(AbstractKernelScaleLengthscales):
    r"""Matern kernel with $\alpha=1/2$.

    $$K(\boldsymbol{x},\boldsymbol{z}) = S
    \exp\left(-d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z})\right),
    \qquad d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z}) =
    \left\lVert\frac{\boldsymbol{x}-\boldsymbol{z}}{\sqrt{2}\boldsymbol{\gamma}}\right\rVert_2.$$

    Examples:
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelMatern12(d=2)
        >>> x = rng.uniform(low=0,high=1,size=(4,2))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        array([1., 1., 1., 1.])
        >>> kernel(x[:,None,:],x[None,:,:])
        array([[1.        , 0.61448839, 0.79424131, 0.64302787],
               [0.61448839, 1.        , 0.56635268, 0.50219691],
               [0.79424131, 0.56635268, 1.        , 0.80913986],
               [0.64302787, 0.50219691, 0.80913986, 1.        ]])

        Multiple randomizations

        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (6, 6, 5, 5)

        Batch hyperparameters

        >>> kernel = KernelMatern12(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1])
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (4, 3, 6, 6, 5, 5)

        PyTorch

        >>> import torch
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelMatern12(d=2,torchify=True)
        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,2)))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        tensor([1., 1., 1., 1.], dtype=torch.float64, grad_fn=<MulBackward0>)
        >>> kernel(x[:,None,:],x[None,:,:])
        tensor([[1.0000, 0.6145, 0.7942, 0.6430],
                [0.6145, 1.0000, 0.5664, 0.5022],
                [0.7942, 0.5664, 1.0000, 0.8091],
                [0.6430, 0.5022, 0.8091, 1.0000]], dtype=torch.float64,
               grad_fn=<MulBackward0>)

        Multiple randomizations

        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(6,5,2)))
        >>> kernel(x,x).shape
        torch.Size([6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([6, 6, 5, 5])

        Batch hyperparameters

        >>> kernel = KernelMatern12(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1],
        ...     torchify = True)
        >>> kernel(x,x).shape
        torch.Size([4, 3, 6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([4, 3, 6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([4, 3, 6, 6, 5, 5])
    """

    AUTOGRADKERNEL = True

    def parsed___call__(self, x0, x1, batch_params):
        """Matern 1/2 (exponential) kernel evaluation; see the class docstring for the formula."""
        scale = batch_params["scale"][..., 0]
        lengthscales = batch_params["lengthscales"]
        rdists = self.rel_pairwise_dist_func(x0, x1, lengthscales)
        k = scale * self.npt.exp(-rdists)
        return k


class KernelMatern32(AbstractKernelScaleLengthscales):
    r"""Matern kernel with $\alpha=3/2$.

    $$K(\boldsymbol{x},\boldsymbol{z}) = S \left(1+\sqrt{3}
    d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z})\right)\exp\left(-\sqrt{3}d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z})\right),
    \qquad d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z}) =
    \left\lVert\frac{\boldsymbol{x}-\boldsymbol{z}}{\sqrt{2}\boldsymbol{\gamma}}\right\rVert_2.$$

    Examples:
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelMatern32(d=2)
        >>> x = rng.uniform(low=0,high=1,size=(4,2))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        array([1., 1., 1., 1.])
        >>> kernel(x[:,None,:],x[None,:,:])
        array([[1.        , 0.79309639, 0.93871358, 0.82137958],
               [0.79309639, 1.        , 0.74137353, 0.66516872],
               [0.93871358, 0.74137353, 1.        , 0.9471166 ],
               [0.82137958, 0.66516872, 0.9471166 , 1.        ]])

        Multiple randomizations

        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (6, 6, 5, 5)

        Batch hyperparameters

        >>> kernel = KernelMatern32(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1])
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (4, 3, 6, 6, 5, 5)

        PyTorch

        >>> import torch
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelMatern32(d=2,torchify=True)
        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,2)))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        tensor([1., 1., 1., 1.], dtype=torch.float64, grad_fn=<MulBackward0>)
        >>> kernel(x[:,None,:],x[None,:,:])
        tensor([[1.0000, 0.7931, 0.9387, 0.8214],
                [0.7931, 1.0000, 0.7414, 0.6652],
                [0.9387, 0.7414, 1.0000, 0.9471],
                [0.8214, 0.6652, 0.9471, 1.0000]], dtype=torch.float64,
               grad_fn=<MulBackward0>)

        Multiple randomizations

        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(6,5,2)))
        >>> kernel(x,x).shape
        torch.Size([6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([6, 6, 5, 5])

        Batch hyperparameters

        >>> kernel = KernelMatern32(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1],
        ...     torchify = True)
        >>> kernel(x,x).shape
        torch.Size([4, 3, 6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([4, 3, 6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([4, 3, 6, 6, 5, 5])
    """

    AUTOGRADKERNEL = True

    def parsed___call__(self, x0, x1, batch_params):
        """Matern 3/2 kernel evaluation; see the class docstring for the formula."""
        scale = batch_params["scale"][..., 0]
        lengthscales = batch_params["lengthscales"]
        rdists = self.rel_pairwise_dist_func(x0, x1, lengthscales)
        k = scale * (1 + np.sqrt(3) * rdists) * self.npt.exp(-np.sqrt(3) * rdists)
        return k


class KernelMatern52(AbstractKernelScaleLengthscales):
    r"""Matern kernel with $\alpha=5/2$.

    $$K(\boldsymbol{x},\boldsymbol{z}) = S \left(1+\sqrt{5}
    d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z}) + \frac{5}{3}
    d_{\boldsymbol{\gamma}}^2(\boldsymbol{x},\boldsymbol{z})\right)\exp\left(-\sqrt{5}d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z})\right),
    \qquad d_{\boldsymbol{\gamma}}(\boldsymbol{x},\boldsymbol{z}) =
    \left\lVert\frac{\boldsymbol{x}-\boldsymbol{z}}{\sqrt{2}\boldsymbol{\gamma}}\right\rVert_2.$$

    Examples:
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelMatern52(d=2)
        >>> x = rng.uniform(low=0,high=1,size=(4,2))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        array([1., 1., 1., 1.])
        >>> kernel(x[:,None,:],x[None,:,:])
        array([[1.        , 0.83612941, 0.95801903, 0.861472  ],
               [0.83612941, 1.        , 0.78812397, 0.71396963],
               [0.95801903, 0.78812397, 1.        , 0.96425994],
               [0.861472  , 0.71396963, 0.96425994, 1.        ]])

        Multiple randomizations

        >>> x = rng.uniform(low=0,high=1,size=(6,5,2))
        >>> kernel(x,x).shape
        (6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (6, 6, 5, 5)

        Batch hyperparameters

        >>> kernel = KernelMatern52(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1])
        >>> kernel(x,x).shape
        (4, 3, 6, 5)
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        (4, 3, 6, 5, 5)
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        (4, 3, 6, 6, 5, 5)

        PyTorch

        >>> import torch
        >>> rng = np.random.Generator(np.random.PCG64(7))
        >>> kernel = KernelMatern52(d=2,torchify=True)
        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(4,2)))
        >>> kernel(x[0],x[0]).item()
        1.0
        >>> kernel(x,x)
        tensor([1., 1., 1., 1.], dtype=torch.float64, grad_fn=<MulBackward0>)
        >>> kernel(x[:,None,:],x[None,:,:])
        tensor([[1.0000, 0.8361, 0.9580, 0.8615],
                [0.8361, 1.0000, 0.7881, 0.7140],
                [0.9580, 0.7881, 1.0000, 0.9643],
                [0.8615, 0.7140, 0.9643, 1.0000]], dtype=torch.float64,
               grad_fn=<MulBackward0>)

        Multiple randomizations

        >>> x = torch.from_numpy(rng.uniform(low=0,high=1,size=(6,5,2)))
        >>> kernel(x,x).shape
        torch.Size([6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([6, 6, 5, 5])

        Batch hyperparameters

        >>> kernel = KernelMatern52(
        ...     d = 2,
        ...     shape_scale = [4,3,1],
        ...     shape_lengthscales = [3,1],
        ...     torchify = True)
        >>> kernel(x,x).shape
        torch.Size([4, 3, 6, 5])
        >>> kernel(x[:,:,None,:],x[:,None,:,:]).shape
        torch.Size([4, 3, 6, 5, 5])
        >>> kernel(x[:,None,:,None,:],x[None,:,None,:,:]).shape
        torch.Size([4, 3, 6, 6, 5, 5])
    """

    AUTOGRADKERNEL = True

    def parsed___call__(self, x0, x1, batch_params):
        """Matern 5/2 kernel evaluation; see the class docstring for the formula."""
        scale = batch_params["scale"][..., 0]
        lengthscales = batch_params["lengthscales"]
        rdists = self.rel_pairwise_dist_func(x0, x1, lengthscales)
        k = scale * (
            (1 + np.sqrt(5) * rdists + 5 / 3 * rdists**2)
            * self.npt.exp(-np.sqrt(5) * rdists)
        )
        return k
