---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
---

# Kernels 

## UML Overview

![](./umls/kernel_overview.svg)

## `AbstractKernel` 

::: qmcpy.kernel.abstract_kernel.AbstractKernel

## `AbstractKernelScaleLengthscales` 

::: qmcpy.kernel.abstract_kernel.AbstractKernelScaleLengthscales

## `KernelShiftInvar` 

::: qmcpy.kernel.si_dsi_kernels.KernelShiftInvar

### Getting the constant and remainder separately

The scale $S$ above is the constant $C$ in $K=C+R$. The default weight transform stores $\log(\gamma-\varepsilon)$, where $\varepsilon$ is `EPS64` (about $2.22\times10^{-16}$). A finite logarithm requires $\gamma>\varepsilon$. For smaller, strictly positive weights, select the log/exp pair explicitly.

```python
import numpy as np
from qmcpy import KernelShiftInvar
from qmcpy.util.transforms import tf_exp, tf_exp_inv

kernel = KernelShiftInvar(
    d=1, alpha=1, scale=2.5, weights=1e-18,
    tfs_weights=(tf_exp_inv, tf_exp),
)
x0, x1 = np.array([[0.0], [0.5]]), np.array([0.0])
C, R = kernel(x0, x1, stable=True, return_components=True)
print(kernel(x0, x1, stable=True) - C)  # [0. 0.]
print(R)  # [ 8.22467033e-18 -4.11233517e-18]
```

Both full values round to 2.5. Returning `(C, R)` separately preserves the small remainder. `C` broadcasts over the two points and `R` equals `kernel.kernel_minus_constant(x0, x1)`.

The inherited `__call__` annotation describes a single result, which is what `stable=True` alone returns. Only `stable=True, return_components=True` returns a tuple. Both components use the kernel's NumPy or Torch backend. This option excludes derivatives and coefficient combinations.

The recurrence above uses the product form $K=C\prod_j(1+a_j)$, where $a_j=\gamma_j k_j(x_j,t_j)$. In two dimensions it gives $R=C[a_1(1+a_2)+a_2]$ directly, without subtracting $C$ from the full product.

### Zero coordinate weights

A zero weight makes $1+\gamma_j q_j=1$, so changing that coordinate has no effect. For fixed NumPy weights, the identity transform accepts both zero and tiny positive values.

```python
import numpy as np
from qmcpy import KernelShiftInvar
from qmcpy.util.transforms import tf_identity

kernel = KernelShiftInvar(
    2, alpha=1, weights=[0., 1e-18], tfs_weights=(tf_identity, tf_identity),
)
x = np.array([[0., 0.], [0.75, 0.]])
R = kernel.kernel_minus_constant(x, np.zeros(2))
print(R)  # [3.28986813e-18 3.28986813e-18]
```

With all weights zero, $K=C$ and $R=0$. For a nonempty point set with normalized quadrature weights, the raw and empty-normalized squared discrepancies are zero. The `one_iid` denominator is zero, so that normalization is undefined.

For trainable Torch weights, squaring the raw parameter keeps the weights nonnegative. Pass a `torch.float64` tensor if the default Torch dtype would round a weight to zero.

```python
import torch
from qmcpy import KernelShiftInvar
from qmcpy.util.transforms import tf_square, tf_square_inv

options = dict(torchify=True, tfs_weights=(tf_square_inv, tf_square))
kernel = KernelShiftInvar(2, weights=[0., 0.125], **options)
restored = KernelShiftInvar(2, **options)
restored.load_state_dict(kernel.state_dict())
torch.testing.assert_close(restored.lengthscales, kernel.lengthscales)
```

For $\gamma=\theta^2$, the derivative $2\theta$ is zero at $\theta=0$. Start with a positive weight if the coordinate should learn from gradients. Reuse the same transforms when restoring a checkpoint. The state dictionary stores raw parameters and omits the transform functions.

## `KernelShiftInvarCombined` 

::: qmcpy.kernel.si_dsi_kernels.KernelShiftInvarCombined

## Weighted product kernels

`KernelCentered`, `KernelSymmetric`, `KernelWrapAround`, `KernelMixture`, `KernelWeightedL2Star` and `KernelUnanchored` use the same component convention. For $K=C\prod_j(1+\gamma_j q_j)$, the constant $C$ is the scale and $R=K-C$ is the scaled remainder. Ordinary calls and `stable=True` alone return $K$.

```python
import numpy as np
from qmcpy import KernelCentered, gram_matrix

x = np.array([[0.25], [0.5]])
kernel = KernelCentered(d=1, scale=2.5, weights=1e-18)
x0, x1 = x[:, None, :], x[None, :, :]
K = kernel(x0, x1)
C, R = kernel(x0, x1, stable=True, return_components=True)
print(K[0, 0], (K - C)[0, 0], R[0, 0])  # 2.5 0.0 6.25e-19
np.testing.assert_array_equal(R, gram_matrix(x, kernel, component="remainder"))
```

The full entry rounds to $2.5$, so subtracting the scale gives zero. The tuple keeps the same direct remainder as `kernel.kernel_minus_constant(x0, x1)`. The scale has singleton point axes and broadcasts over the matrix. Component returns require ordinary values with no derivatives and a single unit coefficient.

## Unit-cube integrals without sample points

The suffixes `_unit_cube` and `_01d` both mean integration over the whole
$d$-dimensional unit cube $[0,1]^d$. Both names call the same method.
For example, `kernel.double_integral_unit_cube()` and `kernel.double_integral_01d()`
give the same result. Existing code can keep using `_01d`.

The six weighted product kernels support all seven names below. Other kernels
have aliases for the integrals they already implement. Multitask integrals
still require both task indices.

| Integral | Full kernel | Remainder |
| --- | --- | --- |
| Single, with the first point fixed | `single_integral_unit_cube(x)` | `single_integral_minus_constant_unit_cube(x)` |
| Double | `double_integral_unit_cube()` | `double_integral_minus_constant_unit_cube()` |
| Expected diagonal | `diagonal_integral_unit_cube()` | `diagonal_integral_minus_constant_unit_cube()` |

Use `integral_components_unit_cube()` to get $(C,I_R,H_R)$ together.
This call and both diagonal methods also work for ordinary `KernelShiftInvar`.

Let $X$ and $T$ be independent uniform points on the cube. The double integral
$I_K=E[K(X,T)]$ uses **two independent points**. The diagonal integral
$H_K=E[K(X,X)]$ uses **the same point twice** and averages over its location.

For $K=C+R$, the scale $C$ multiplies the entire product. Coordinate weights
$\gamma_j$ control the factors in that product. Sample weights $w_i$ control
how much each point contributes to a quadrature rule.

For $n$ independent uniform points with $w_i=1/n$, the expected squared discrepancy is

$$E[D^2]=\frac{H_K-I_K}{n}=\frac{H_R-I_R}{n}.$$

Here $I_R=E[R(X,T)]$ and $H_R=E[R(X,X)]$. The full integrals are $I_K=C+I_R$
and $H_K=C+H_R$. Get both remainders directly to keep small contributions
even when the full integrals round to $C$.

```python
import numpy as np
from qmcpy import KernelCentered

kernel = KernelCentered(d=2)
C, I_R, H_R = kernel.integral_components_unit_cube()
np.testing.assert_allclose([C, I_R, H_R], [1, 25 / 144, 9 / 16])
print((H_R - I_R) / 1000)  # 0.0003888888888888889

tiny = KernelCentered(d=1, scale=2.5, weights=1e-18)
print(tiny.double_integral_01d(), tiny.diagonal_integral_01d())  # 2.5 2.5
print(tiny.diagonal_integral_minus_constant_01d())  # 6.25e-19
```

Each remainder has the broadcast parameter batch shape. The scale can have fewer axes
and broadcasts over both. For the periodic kernel, $I_R=0$ and the diagonal is constant.

`KernelWarnock` has a multiplicative scale with $H_K=C/2^d$ and no separate additive
constant. For `KernelGaussian` and `KernelSquaredExponential`, $H_K=C$ and $H_R=0$.
Their integral remainders are useful for discrepancy, but $K-C$ can be indefinite.
These three kernels keep their existing integral methods.

## `KernelCentered`

::: qmcpy.kernel.product_kernels.KernelCentered
    options:
      inherited_members: [__init__, kernel_minus_constant, single_integral_01d, single_integral_minus_constant_01d, double_integral_01d, double_integral_minus_constant_01d, diagonal_integral_01d, diagonal_integral_minus_constant_01d, integral_components_01d]

With unit scale, unit coordinate weights and equal quadrature weights, `squared_discrepancy(x, KernelCentered(d=x.shape[1]))` matches `scipy.stats.qmc.discrepancy(x, method="CD")`. The centered kernel uses the general pairwise calculation even on a lattice. Its diagonal varies with the point.

For `one_iid`, QMCPy subtracts the double-integral remainder from the expected diagonal remainder. This keeps the denominator accurate when both full values round to the scale. If all coordinate weights are zero, the kernel is constant and this normalization is undefined.

## `KernelSymmetric`

::: qmcpy.kernel.product_kernels.KernelSymmetric
    options:
      inherited_members: [__init__, kernel_minus_constant, single_integral_01d, single_integral_minus_constant_01d, double_integral_01d, double_integral_minus_constant_01d, diagonal_integral_01d, diagonal_integral_minus_constant_01d, integral_components_01d]

The unit-weight factor above comes from the published symmetric discrepancy. The coordinate-weight extension keeps the constant one and multiplies the rest by $g$. Setting $g=0$ removes the coordinate.

The legacy code used $1+g(1-|x-t|)$ with the integrals for $1+g(1-2|x-t|)$. For two equally weighted points $1/4$ and $3/4$ at unit scale and weight, the missing factor of two raises the off-diagonal entries from $1$ to $3/2$. The mean of all four entries rises from $3/2$ to $7/4$. With the same integral terms, this changes $D^2$ from $1/12$ to $1/3$.

Near opposite endpoints the full kernel can be very small. QMCPy uses $\min(x,t)+(1-\max(x,t))$ for the distance left over after subtracting $|x-t|$ from one. It evaluates the remainder separately, so small coordinate weights also retain their contribution.

## `KernelWrapAround`

::: qmcpy.kernel.product_kernels.KernelWrapAround
    options:
      inherited_members: [__init__, kernel_minus_constant, single_integral_01d, single_integral_minus_constant_01d, double_integral_01d, double_integral_minus_constant_01d, diagonal_integral_01d, diagonal_integral_minus_constant_01d, integral_components_01d]

The single integral is constant and equals the double integral $J$. For unit total quadrature weight the two integral terms therefore combine to $-2J+J=-J$. Both integral methods return the actual positive integrals.

## `KernelMixture`

::: qmcpy.kernel.product_kernels.KernelMixture
    options:
      inherited_members: [__init__, kernel_minus_constant, single_integral_01d, single_integral_minus_constant_01d, double_integral_01d, double_integral_minus_constant_01d, diagonal_integral_01d, diagonal_integral_minus_constant_01d, integral_components_01d]

For both kernels, `weights` in the constructor sets the coordinate weights $g$, while `weights` in `squared_discrepancy` sets the quadrature weights. Both use the general pairwise calculation, including on lattices. With unit scale, unit coordinate weights and equal quadrature weights, the raw results match SciPy's `WD` and `MD` respectively.

```python
import numpy as np
from qmcpy import KernelMixture, KernelWrapAround, squared_discrepancy

x = np.array([[0.5]])
for kernel in (KernelWrapAround(d=1), KernelMixture(d=1)):
    print([squared_discrepancy(x, kernel, normalization=m).item()
           for m in ("none", "empty", "one_iid")])
```

For this midpoint the wrap-around results are $1/6$, $1/8$ and $1$. The mixture results are $1/8$, $3/38$ and $3/4$. As with the centered kernel, `one_iid` requires at least one positive coordinate weight in each parameter batch.

## `KernelWeightedL2Star`

::: qmcpy.kernel.product_kernels.KernelWeightedL2Star
    options:
      inherited_members: [__init__, kernel_minus_constant, single_integral_01d, single_integral_minus_constant_01d, double_integral_01d, double_integral_minus_constant_01d, diagonal_integral_01d, diagonal_integral_minus_constant_01d, integral_components_01d]

Each factor contains a one, so the product includes contributions from subsets of the coordinates. A zero coordinate weight removes that coordinate. Use `weights` on the kernel to set these weights and `weights` on `squared_discrepancy` to weight the sample points.

## `KernelUnanchored`

::: qmcpy.kernel.product_kernels.KernelUnanchored
    options:
      inherited_members: [__init__, kernel_minus_constant, single_integral_01d, single_integral_minus_constant_01d, double_integral_01d, double_integral_minus_constant_01d, diagonal_integral_01d, diagonal_integral_minus_constant_01d, integral_components_01d]

The legacy name refers here to the [Brownian bridge covariance](https://math.stanford.edu/~ryzhik/notes-spde-spr24.pdf#page=8) $\min(x,t)-xt$, which vanishes at both endpoints. Its integral in $t$ is $x(1-x)/2$. The [usual first-order unanchored Sobolev kernel](https://lirias.kuleuven.be/retrieve/63d43ffc-fee9-40c4-9ee4-ad050a0aa88c#page=5) has a different nonconstant term whose integral is zero.

## `KernelWarnock`

::: qmcpy.kernel.product_kernels.KernelWarnock
    options:
      inherited_members: [single_integral_01d]

Warnock uses the full product without coordinate weights. It still accepts normalized quadrature weights through `squared_discrepancy`. Direct multiplication preserves small products that could be lost by subtracting and adding a constant. The empty-set denominator is $C/3^d$ and the one-IID-point denominator is $C(2^{-d}-3^{-d})$.

For the midpoint in one dimension, the two star kernels give the same raw squared discrepancy at unit scale and weight. In two dimensions, the weighted kernel includes two extra one-dimensional contributions. SciPy's `L2-star` returns the square root of the Warnock result.

```python
import numpy as np
from scipy.stats import qmc
from qmcpy import KernelWarnock, KernelWeightedL2Star, squared_discrepancy

x = np.array([[0.5, 0.5]])
weighted = squared_discrepancy(x, KernelWeightedL2Star(d=2))
warnock = squared_discrepancy(x, KernelWarnock(d=2))
np.testing.assert_allclose([weighted, warnock], [71 / 288, 23 / 288])
np.testing.assert_allclose(warnock, qmc.discrepancy(x, method="L2-star")**2)
```

## `KernelDigShiftInvar` 

::: qmcpy.kernel.si_dsi_kernels.KernelDigShiftInvar

## `KernelDigShiftInvarAdaptiveAlpha` 

::: qmcpy.kernel.si_dsi_kernels.KernelDigShiftInvarAdaptiveAlpha

## `KernelDigShiftInvarCombined` 

::: qmcpy.kernel.si_dsi_kernels.KernelDigShiftInvarCombined

## `KernelGaussian` 

::: qmcpy.kernel.common_kernels.KernelGaussian

## `KernelSquaredExponential` 

::: qmcpy.kernel.common_kernels.KernelSquaredExponential

## `KernelRationalQuadratic` 

::: qmcpy.kernel.common_kernels.KernelRationalQuadratic

## `KernelMatern12` 

::: qmcpy.kernel.common_kernels.KernelMatern12

## `KernelMatern32` 

::: qmcpy.kernel.common_kernels.KernelMatern32

## `KernelMatern52` 

::: qmcpy.kernel.common_kernels.KernelMatern52

## `KernelMultiTask` 

::: qmcpy.kernel.multitask_kernel.KernelMultiTask

## Gram matrices

A full Gram matrix stores the kernel value for every pair of points, including each point paired with itself. For a kernel $K=C+R$, the constant $C$ contributes to every entry.

$$G_K=C\mathbf{1}\mathbf{1}^\top+G_R,\qquad (G_R)_{ij}=R(x_i,x_j).$$

Use `component="remainder"` to evaluate $G_R$ directly. This preserves small entries that can disappear when the full kernel rounds to $C$.

```python
import numpy as np
from qmcpy import KernelCentered, gram_matrix

x = np.array([[0.25], [0.5]])
kernel = KernelCentered(d=1, scale=1.0, weights=1.0)

G_K = gram_matrix(x, kernel)
G_R = gram_matrix(x, kernel, component="remainder")

np.testing.assert_array_equal(G_K, [[1.25, 1.0], [1.0, 1.0]])
np.testing.assert_array_equal(G_R, [[0.25, 0.0], [0.0, 0.0]])
print(np.linalg.matrix_rank(G_K), np.linalg.matrix_rank(G_R))  # 2 1
```

For this centered kernel, the midpoint contributes only the constant. Removing it leaves a zero row and column. The remainder matrix is singular, but its eigenvalues are $0$ and $1/4$, so it is still positive semidefinite. Repeated points can also make the full matrix singular.

You can multiply a singular matrix by a vector, evaluate a quadratic form or compute its eigenvalues. Its determinant is zero and it has no finite log determinant. An inverse or a unique solution of a square linear system requires a nonsingular matrix. Standard Cholesky factorization requires positive definiteness.

Both components are available for `KernelCentered`, `KernelSymmetric`, `KernelWrapAround`, `KernelMixture`, `KernelWeightedL2Star`, `KernelUnanchored` and `KernelShiftInvar`. Each matrix uses $n^2$ entries per parameter batch.

Use the full matrix for `KernelWarnock`, whose scale multiplies the product and has no separate additive term. For `KernelGaussian` and `KernelSquaredExponential`, subtracting the scale gives a zero diagonal and negative off-diagonal entries for distinct points. The resulting two-point matrix has one negative eigenvalue. These remainders remain useful in `squared_discrepancy`, which also includes the integral terms.

::: qmcpy.kernel.gram_matrix.gram_matrix

## Squared discrepancy

Coordinate weights $\gamma_j$ control how much each dimension contributes to the kernel. Quadrature weights $w_i$ specify how much each sample point contributes to the integral. For a nonempty set they must sum to one within floating-point tolerance. For example, `squared_discrepancy` rejects weights of 0.4 and 0.5 because they leave a constant contribution of $C(1-0.9)^2=0.01C$.

With unit total weight, `KernelShiftInvar` gives $D^2=w^\top Rw$. The weighted product kernels, Gaussian and squared-exponential kernels also need the single and double integrals of $R$. Warnock uses the same calculation with $R=K$.

### Empty point set

Pass `None` for an empty point set. QMCPy takes the dimension from the kernel,
so this is equivalent to passing `np.empty((0, kernel.d))`. Omit the quadrature
weights or pass an empty vector.

```python
import numpy as np
import qmcpy as qp

kernel = qp.KernelCentered(d=2)
raw = qp.squared_discrepancy(None, kernel)
np.testing.assert_allclose(raw, 169 / 144)
np.testing.assert_equal(raw, kernel.double_integral_unit_cube())
print(qp.squared_discrepancy(None, kernel, normalization="empty"))  # 1.0
```

The raw value is the full double integral $I_K$. With `"empty"` the result is
one. With `"one_iid"` the result is $I_K/(H_K-I_K)$. Each normalization
requires a finite, positive denominator. For example, a constant kernel has
$H_K=I_K$, so `"one_iid"` is undefined.

The [kernel discrepancy walkthrough](../demos/kernel_discrepancy.ipynb) compares the three normalizations, the one-column lattice calculation and memory-aware blocks. It also shows where the Gaussian discrepancy can still lose precision.

::: qmcpy.kernel.discrepancy.squared_discrepancy

## UML Specific

![](./umls/kernel_specific.svg)
