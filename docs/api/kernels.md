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

## `KernelShiftInvarCombined` 

::: qmcpy.kernel.si_dsi_kernels.KernelShiftInvarCombined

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

## Squared discrepancy

The [kernel discrepancy walkthrough](../demos/kernel_discrepancy.ipynb) compares the three normalizations, the one-column lattice calculation and memory-aware blocks. It also shows where the Gaussian discrepancy can still lose precision.

::: qmcpy.kernel.discrepancy.squared_discrepancy

## UML Specific

![](./umls/kernel_specific.svg)
