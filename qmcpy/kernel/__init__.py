from .common_kernels import (
    KernelGaussian,
    KernelSquaredExponential,
    KernelRationalQuadratic,
    KernelMatern12,
    KernelMatern32,
    KernelMatern52,
)
from .product_kernels import (
    KernelCentered,
    KernelMixture,
    KernelSymmetric,
    KernelUnanchored,
    KernelWarnock,
    KernelWeightedL2Star,
    KernelWrapAround,
)
from .si_dsi_kernels import (
    KernelShiftInvar,
    KernelShiftInvarCombined,
    KernelDigShiftInvar,
    KernelDigShiftInvarAdaptiveAlpha,
    KernelDigShiftInvarCombined,
)
from .multitask_kernel import KernelMultiTask, KernelMultiTaskDerivs
from .discrepancy import squared_discrepancy
from .gram_matrix import gram_matrix

KernelSI = KernelShiftInvar
KernelSICombined = KernelShiftInvarCombined
KernelDSI = KernelDigShiftInvar
KernelDSIAA = KernelDigShiftInvarAdaptiveAlpha
KernelDSICombined = KernelDigShiftInvarCombined
