from __future__ import annotations

from typing import TYPE_CHECKING, Union, Tuple, Callable
if TYPE_CHECKING:
    import torch

from ..util import MethodImplementationError
import numpy as np
from ..util.transforms import (
    tf_exp_eps,
    tf_exp_eps_inv,
    parse_assign_param,
    insert_batch_dims,
)


class AbstractKernel(object):
    """Abstract base class for QMCPy kernels.

    Concrete kernels subclass this and implement `parsed___call__` and
    `parsed_single_integral_01d` (and optionally `double_integral_01d`);
    `AbstractKernel` handles NumPy/PyTorch backend dispatch, batched
    parameters, and `torch.compile` wiring.
    """

    def __new__(cls, *args, **kwargs):
        if (
            ("torchify" in kwargs and kwargs["torchify"])
            or ("base_kernel" in kwargs and kwargs["base_kernel"].torchify)
            or (
                len(args) > 0
                and isinstance(args[0], AbstractKernel)
                and args[0].torchify
            )
        ):
            import torch

            x = type(cls.__name__, (cls, torch.nn.Module), {})
            instance = super().__new__(x)
        else:
            instance = super().__new__(cls)
        return instance

    def __init__(self, d, torchify, device, compile_call, compile_call_kwargs) -> None:
        super().__init__()
        # dimension
        if not (d % 1 == 0 and d > 0):
            raise AssertionError("dimension d must be a positive int")
        self.d = d
        # torchify
        self.torchify = torchify
        if self.torchify:
            import torch

            self.npt = torch
            self.nptarray = torch.tensor
            self.nptarraytype = torch.Tensor
            self.device = torch.device(device)
            self.nptkwargs = {"device": device}
        else:
            self.npt = np
            self.nptarray = np.array
            self.nptarraytype = np.ndarray
            self.device = None
            self.nptkwargs = {}
        self.batch_param_names = []
        if compile_call:
            if not (self.torchify):
                raise AssertionError("compile_call requires torchify is True")
            import torch

            self.compiled_parsed___call__ = torch.compile(
                self.parsed___call__, **compile_call_kwargs
            )
        else:
            self.compiled_parsed___call__ = self.parsed___call__

    @property
    def nbdim(self):
        """int: Number of batch dimensions this kernel's output carries,
        beyond the sample dimensions. Determined by calling the kernel on
        empty inputs and inspecting the output's number of dimensions.
        """
        empty = self.npt.empty((0, self.d), **self.nptkwargs)
        v = self.__call__(empty, empty)
        nbdim = v.ndim - 1
        return nbdim

    @property
    def batch_params(self):
        """dict: This kernel's batched parameters (e.g. `scale`,
        `lengthscales`), keyed by name, at their natural (unbroadcast) shapes.
        """
        return {pname: getattr(self, pname) for pname in self.batch_param_names}

    def get_batch_params(self, ndim: int) -> dict:
        """Return `batch_params` with each value reshaped to broadcast against `ndim` extra dimensions.

        Args:
            ndim (int): Number of leading sample dimensions to broadcast against.

        Returns:
            dict: `batch_params`, each value passed through `insert_batch_dims(value, ndim, -1)`.
        """
        return {
            pname: insert_batch_dims(batch_param, ndim, -1)
            for pname, batch_param in self.batch_params.items()
        }

    def __call__(self, x0: Union[np.ndarray, torch.Tensor], x1: Union[np.ndarray, torch.Tensor], beta0: Union[None, np.ndarray, torch.Tensor] = None, beta1: Union[None, np.ndarray, torch.Tensor] = None, c: Union[None, np.ndarray, torch.Tensor] = None, **kwargs: dict) -> Union[np.ndarray, torch.Tensor]:
        r"""Evaluate the kernel with (optional) partial derivatives

        $$\sum_{\ell=1}^p c_{\ell}
        \partial_{\boldsymbol{x}_0}^{\boldsymbol{\beta}_{\ell 0}}
        \partial_{\boldsymbol{x}_1}^{\boldsymbol{\beta}_{\ell 1}}
        K(\boldsymbol{x}_0,\boldsymbol{x}_1).$$

        Args:
            x0 (Union[np.ndarray, torch.Tensor]): Shape `x0.shape=(...,d)`
                first input to kernel with
            x1 (Union[np.ndarray, torch.Tensor]): Shape `x1.shape=(...,d)`
                second input to kernel with
            beta0 (Union[None, np.ndarray, torch.Tensor]): Shape `beta0.shape=(p,d)`
                derivative orders with respect to first inputs,
                $\boldsymbol{\beta}_0$.
            beta1 (Union[None, np.ndarray, torch.Tensor]): Shape `beta1.shape=(p,d)`
                derivative orders with respect to first inputs,
                $\boldsymbol{\beta}_1$.
            c (Union[None, np.ndarray, torch.Tensor]): Shape `c.shape=(p,)`
                coefficients of derivatives.
            **kwargs (dict): keyword arguments to parsed call
        Returns:
            Union[np.ndarray, torch.Tensor]: Shape `y.shape=(x0+x1).shape[:-1]` kernel evaluations.
        """
        if not (isinstance(x0, self.nptarraytype)):
            raise AssertionError
        if not (isinstance(x1, self.nptarraytype)):
            raise AssertionError
        if not (
            x0.shape[-1] == self.d
        ):
            raise AssertionError("the size of the last dimension of x0 must equal d=%d, got x0.shape=%s" % (
                self.d,
                str(tuple(x0.shape)),
            ))
        if not (
            x1.shape[-1] == self.d
        ):
            raise AssertionError("the size of the last dimension of x1 must equal d=%d, got x1.shape=%s" % (
                self.d,
                str(tuple(x1.shape)),
            ))
        if beta0 is None:
            beta0 = self.npt.zeros((1, self.d), dtype=int, **self.nptkwargs)
        if beta1 is None:
            beta1 = self.npt.zeros((1, self.d), dtype=int, **self.nptkwargs)
        if not isinstance(beta0, self.nptarraytype):
            beta0 = self.nptarray(beta0)
        if not isinstance(beta1, self.nptarraytype):
            beta1 = self.nptarray(beta1)
        beta0 = self.npt.atleast_2d(beta0)
        beta1 = self.npt.atleast_2d(beta1)
        if not (
            beta0.ndim == 2 and beta1.ndim == 2
        ):
            raise AssertionError("beta0 and beta1 must both be 2 dimensional")
        p = beta0.shape[0]
        if not (beta0.shape == (
            p,
            self.d,
        )):
            raise AssertionError("expected beta0.shape=(%d,%d) but got beta0.shape=%s" % (
                p,
                self.d,
                str(tuple(beta0.shape)),
            ))
        if not (beta1.shape == (
            p,
            self.d,
        )):
            raise AssertionError("expected beta1.shape=(%d,%d) but got beta1.shape=%s" % (
                p,
                self.d,
                str(tuple(beta1.shape)),
            ))
        if not ((beta0 % 1 == 0).all() and (beta0 >= 0).all()):
            raise AssertionError("require int beta0 >= 0")
        if not ((beta1 % 1 == 0).all() and (beta1 >= 0).all()):
            raise AssertionError("require int beta1 >= 0")
        if c is None:
            c = self.npt.ones(p, **self.nptkwargs)
        if not isinstance(c, self.nptarraytype):
            c = self.nptarray(c)
        c = self.npt.atleast_1d(c)
        if not (c.shape == (p,)):
            raise AssertionError("expected c.shape=(%d,) but got c.shape=%s" % (
                p,
                str(tuple(c.shape)),
            ))
        return self._call_validated(x0, x1, beta0, beta1, c, **kwargs)

    def _call_validated(self, x0, x1, beta0, beta1, c, **kwargs):
        """Dispatch after checking point shapes, derivative orders and coefficients."""
        if not self.AUTOGRADKERNEL:
            batch_params = self.get_batch_params(max(x0.ndim - 1, x1.ndim - 1))
            k = self.compiled_parsed___call__(
                x0, x1, beta0, beta1, c, batch_params, **kwargs
            )
        else:
            if (beta0 == 0).all() and (beta1 == 0).all():
                batch_params = self.get_batch_params(max(x0.ndim - 1, x1.ndim - 1))
                k = c.sum() * self.compiled_parsed___call__(
                    x0, x1, batch_params, **kwargs
                )
            else:  # requires autograd, so self.npt=torch
                if not (self.torchify):
                    raise AssertionError("autograd requires torchify=True")
                import torch

                incoming_grad_enabled = torch.is_grad_enabled()
                torch.set_grad_enabled(True)
                incoming_grad_enabled_params = {
                    pname: param.requires_grad
                    for pname, param in self.named_parameters()
                }
                if not incoming_grad_enabled:
                    for pname, param in self.named_parameters():
                        param.requires_grad_(False)
                if (beta0 > 0).any():
                    tileshapex0 = tuple(
                        self.npt.ceil(
                            self.npt.tensor(x1.shape[:-1])
                            / self.npt.tensor(x0.shape[:-1])
                        ).to(int)
                    )
                    x0gs = [
                        self.npt.tile(
                            x0[..., j].clone().requires_grad_(True), tileshapex0
                        )
                        for j in range(self.d)
                    ]
                    for x0gj in x0gs:
                        x0gj.requires_grad_(True)
                    x0g = self.npt.stack(x0gs, dim=-1)
                else:
                    x0g = x0
                if (beta1 > 0).any():
                    tileshapex1 = tuple(
                        self.npt.ceil(
                            self.npt.tensor(x0.shape[:-1])
                            / self.npt.tensor(x1.shape[:-1])
                        ).to(int)
                    )
                    x1gs = [
                        self.npt.tile(
                            x1[..., j].clone().requires_grad_(True), tileshapex1
                        )
                        for j in range(self.d)
                    ]
                    for x1gj in x1gs:
                        x1gj.requires_grad_(True)
                    x1g = self.npt.stack(x1gs, dim=-1)
                else:
                    x1g = x1
                batch_params = self.get_batch_params(max(x0.ndim - 1, x1.ndim - 1))
                k = 0.0
                k_base = self.compiled_parsed___call__(x0g, x1g, batch_params, **kwargs)
                for l in range(len(c)):
                    if (beta0[l] > 0).any() or (beta1[l] > 0).any():
                        k_part = k_base.clone()
                        for j0 in range(self.d):
                            for _ in range(beta0[l, j0]):
                                k_part = torch.autograd.grad(
                                    k_part,
                                    x0gs[j0],
                                    grad_outputs=torch.ones_like(
                                        k_part, requires_grad=True
                                    ),
                                    create_graph=True,
                                )[0]
                        for j1 in range(self.d):
                            for _ in range(beta1[l, j1]):
                                k_part = torch.autograd.grad(
                                    k_part,
                                    x1gs[j1],
                                    grad_outputs=torch.ones_like(
                                        k_part, requires_grad=True
                                    ),
                                    create_graph=True,
                                )[0]
                    else:
                        k_part = k_base
                    k += c[l] * k_part
                if not incoming_grad_enabled:
                    for pname, param in self.named_parameters():
                        param.requires_grad_(incoming_grad_enabled_params[pname])
                if (not incoming_grad_enabled) or (
                    (not any(incoming_grad_enabled_params.values()))
                    and (not x0.requires_grad)
                    and (not x1.requires_grad)
                ):
                    k = k.detach()
                torch.set_grad_enabled(incoming_grad_enabled)
        return k

    def parsed___call__(self, *args, **kwargs):
        """*Abstract method* computing the kernel on already-validated,
        batch-parsed inputs. Called by `__call__` after input validation and
        batch-parameter preparation; subclasses implement the actual kernel
        formula here.
        """
        raise MethodImplementationError(self, "parsed___call__")

    def single_integral_01d(self, x: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        r"""Evaluate the integral of the kernel over the unit cube

        $$\tilde{K}(\boldsymbol{x}) = \int_{[0,1]^d}
        K(\boldsymbol{x},\boldsymbol{z}) \; \mathrm{d} \boldsymbol{z}.$$

        Args:
            x (Union[np.ndarray, torch.Tensor]): Shape `x0.shape=(...,d)` first
                input to kernel with

        Returns:
            Union[np.ndarray, torch.Tensor]: Shape `y.shape=x.shape[:-1]` integral kernel evaluations.
        """
        if self.npt == np:
            if not (isinstance(x, np.ndarray)):
                raise AssertionError
        else:  # self.npt==torch
            if not (isinstance(x, self.npt.Tensor)):
                raise AssertionError
        if not (
            x.shape[-1] == self.d
        ):
            raise AssertionError("the size of the last dimension of x must equal d=%d, got x.shape=%s" % (
                self.d,
                str(tuple(x.shape)),
            ))
        batch_params = self.get_batch_params(x.ndim - 1)
        return self.parsed_single_integral_01d(x, batch_params)

    def parsed_single_integral_01d(self, x, batch_params):
        """*Abstract method* computing `single_integral_01d` on already-
        validated inputs with batch parameters prepared. Called by
        `single_integral_01d`; subclasses implement the actual formula here.
        """
        raise MethodImplementationError(self, "parsed_single_integral_01d")

    def double_integral_01d(self) -> "Union[np.ndarray, torch.Tensor]":
        r"""Evaluate the integral of the kernel over the unit cube

        $$\tilde{K} = \int_{[0,1]^d} \int_{[0,1]^d}
        K(\boldsymbol{x},\boldsymbol{z}) \; \mathrm{d} \boldsymbol{x} \;
        \mathrm{d} \boldsymbol{z}.$$

        Returns:
            Union[np.ndarray, torch.Tensor]: Double integral kernel evaluations.
        """
        raise MethodImplementationError(self, "double_integral_01d")

    def rel_pairwise_dist_func(self, x0: Union[np.ndarray, torch.Tensor], x1: Union[np.ndarray, torch.Tensor], lengthscales: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        r"""Lengthscale-normalized pairwise distance $\lVert x_0-x_1\rVert / (\sqrt{2}\boldsymbol{\gamma})$.

        A common building block for stationary/RBF-style kernels.

        Args:
            x0 (Union[np.ndarray, torch.Tensor]): First input, shape `(...,d)`.
            x1 (Union[np.ndarray, torch.Tensor]): Second input, shape `(...,d)`.
            lengthscales (Union[np.ndarray, torch.Tensor]): Lengthscales $\boldsymbol{\gamma}$.

        Returns:
            Union[np.ndarray, torch.Tensor]: Normalized pairwise distances, shape `(...,)`.
        """
        return self.npt.linalg.norm((x0 - x1) / (np.sqrt(2) * lengthscales), 2, -1)

    def parse_assign_param(
        self,
        pname: str,
        param: Union[float, np.ndarray, torch.Tensor],
        shape_param: list,
        requires_grad_param: bool,
        tfs_param: Tuple[Callable, Callable],
        endsize_ops: list,
        constraints: list,
    ) -> Union[np.ndarray, torch.Tensor]:
        """Validate, transform, and store a kernel hyperparameter.

        Thin wrapper around `qmcpy.util.transforms.parse_assign_param` that
        fills in this kernel's backend (`torchify`, `npt`, `nptkwargs`).

        Args:
            pname (str): Name of the parameter (for error messages).
            param (Union[float, np.ndarray, torch.Tensor]): The raw user-supplied parameter value.
            shape_param (list): Shape to broadcast `param` to when it is scalar.
            requires_grad_param (bool): If `True` and `torchify`, set `requires_grad=True`.
            tfs_param (Tuple[Callable, Callable]): `(to_raw, from_raw)` transform pair.
            endsize_ops (list): Allowed sizes for the parameter's trailing dimension.
            constraints (list): Named constraints to enforce (e.g. `["POSITIVE"]`).

        Returns:
            Union[np.ndarray, torch.Tensor]: The raw (unconstrained) parameter value to store.
        """
        return parse_assign_param(
            pname=pname,
            param=param,
            shape_param=shape_param,
            requires_grad_param=requires_grad_param,
            tfs_param=tfs_param,
            endsize_ops=endsize_ops,
            constraints=constraints,
            torchify=self.torchify,
            npt=self.npt,
            nptkwargs=self.nptkwargs,
        )


class AbstractKernelScaleLengthscales(AbstractKernel):
    """Abstract base class for kernels parameterized by a scale and lengthscales.

    Adds `scale` and `lengthscales` hyperparameters (each stored internally
    in an unconstrained "raw" form and exposed via a positivity-preserving
    transform) on top of `AbstractKernel`.
    """

    _LENGTHSCALE_CONSTRAINT = "POSITIVE"

    def __init__(
        self,
        d: int,
        scale: Union[float, np.ndarray, torch.Tensor] = 1.0,
        lengthscales: Union[float, np.ndarray, torch.Tensor] = 1.0,
        shape_scale: Union[None, list] = None,
        shape_lengthscales: Union[None, list] = None,
        tfs_scale: Tuple[Callable, Callable] = (tf_exp_eps_inv, tf_exp_eps),
        tfs_lengthscales: Tuple[Callable, Callable] = (tf_exp_eps_inv, tf_exp_eps),
        torchify: bool = False,
        requires_grad_scale: bool = True,
        requires_grad_lengthscales: bool = True,
        device: Union[str, torch.device] = "cpu",
        compile_call: bool = False,
        compile_call_kwargs: Union[None, dict] = None,
    ) -> None:
        r"""Initialize an AbstractKernelScaleLengthscales kernel.

        Args:
            d (int): Dimension.
            scale (Union[float, np.ndarray, torch.Tensor]): Scaling factor $S$.
            lengthscales (Union[float, np.ndarray, torch.Tensor]): Lengthscales
                $\boldsymbol{\gamma}$.
            shape_scale (Union[None, list]): Shape of `scale` when `np.isscalar(scale)`.
            shape_lengthscales (Union[None, list]): Shape of `lengthscales` when
                `np.isscalar(lengthscales)`
            tfs_scale (Tuple[Callable, Callable]): The first argument transforms
                to the raw value to be optimized; the second applies the
                inverse transform.
            tfs_lengthscales (Tuple[Callable, Callable]): The first argument
                transforms to the raw value to be optimized; the second applies
                the inverse transform.
            torchify (bool): If `True`, use the `torch` backend. Set to `True`
                if computing gradients with respect to inputs and/or
                hyperparameters.
            requires_grad_scale (bool): If `True` and `torchify`, set
                `requires_grad=True` for `scale`.
            requires_grad_lengthscales (bool): If `True` and `torchify`, set
                `requires_grad=True` for `lengthscales`.
            device (Union[str, torch.device]): If `torchify`, put things onto this device.
            compile_call (bool): If `True`, `torch.compile` the
                `parsed___call__` method.
            compile_call_kwargs (Union[None, dict]): When `compile_call` is `True`, pass
                these keyword arguments to `torch.compile`.
        """
        if shape_scale is None:
            shape_scale = [1]
        if compile_call_kwargs is None:
            compile_call_kwargs = {}
        super().__init__(
            d=d,
            torchify=torchify,
            device=device,
            compile_call=compile_call,
            compile_call_kwargs=compile_call_kwargs,
        )
        self.raw_scale = self.parse_assign_param(
            pname="scale",
            param=scale,
            shape_param=shape_scale,
            requires_grad_param=requires_grad_scale,
            tfs_param=tfs_scale,
            endsize_ops=[1],
            constraints=["POSITIVE"],
        )
        self.tfs_scale = tfs_scale
        self.batch_param_names.append("scale")
        self.raw_lengthscales = self.parse_assign_param(
            pname="lengthscales",
            param=lengthscales,
            shape_param=[self.d] if shape_lengthscales is None else shape_lengthscales,
            requires_grad_param=requires_grad_lengthscales,
            tfs_param=tfs_lengthscales,
            endsize_ops=[1, self.d],
            constraints=[self._LENGTHSCALE_CONSTRAINT],
        )
        self.tfs_lengthscales = tfs_lengthscales
        self.batch_param_names.append("lengthscales")

    @property
    def scale(self):
        """Union[np.ndarray, torch.Tensor]: The scaling factor $S$, computed
        from the raw (unconstrained) stored value via `tfs_scale`'s inverse transform.
        """
        return self.tfs_scale[1](self.raw_scale)

    @property
    def lengthscales(self):
        """Union[np.ndarray, torch.Tensor]: The lengthscales
        $\\boldsymbol{\\gamma}$, computed from the raw (unconstrained) stored
        value via `tfs_lengthscales`'s inverse transform.
        """
        return self.tfs_lengthscales[1](self.raw_lengthscales)

    @staticmethod
    def _scaled_product_remainder(components, scale):
        r"""Compute $C(\prod_j(1+a_j)-1)$ directly from the increments $a_j$."""
        remainder = components[..., 0]
        for coordinate in range(1, components.shape[-1]):
            component = components[..., coordinate]
            remainder = remainder * (1 + component) + component
        return scale * remainder
