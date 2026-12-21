---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
---

# Discrete Distributions

## UML Overview

![](./umls/discrete_distribution_overview.svg)

## `AbstractDiscreteDistribution`

::: qmcpy.discrete_distribution.abstract_discrete_distribution.AbstractDiscreteDistribution

## `DigitalNetB2`

::: qmcpy.discrete_distribution.digital_net_b2.digital_net_b2.DigitalNetB2

## `Lattice`

::: qmcpy.discrete_distribution.lattice.Lattice

## `KorobovLattice`

::: qmcpy.discrete_distribution.korobov.KorobovLattice

## `lattice_vector_wssd_search`

::: qmcpy.discrete_distribution.lattice.lattice_vector_wssd_search.lattice_vector_wssd_search

## `Halton`

::: qmcpy.discrete_distribution.digital_net_any_bases.halton.Halton

## `Hammersley`

::: qmcpy.discrete_distribution.digital_net_any_bases.hammersley.Hammersley

## `Faure`

::: qmcpy.discrete_distribution.digital_net_any_bases.faure.Faure

## `DigitalNetAnyBases`

::: qmcpy.discrete_distribution.digital_net_any_bases.DigitalNetAnyBases

## `Kronecker`

::: qmcpy.discrete_distribution.kronecker.Kronecker

## `LatinHypercube`

::: qmcpy.discrete_distribution.latin_hypercube.LatinHypercube

## `kronecker_vector_search_mobius_transform`

::: qmcpy.discrete_distribution.kronecker.kronecker_search_methods.kronecker_vector_search_mobius_transform

## `DummySampler`

::: qmcpy.discrete_distribution.dummy_sampler.DummySampler


## `IIDStdUniform`

::: qmcpy.discrete_distribution.iid_std_uniform.IIDStdUniform

## `MPMC: Message Passing Monte Carlo`

MPMC requires PyTorch and PyTorch Geometric. Install with:

```bash
python -m pip install "qmcpy[mpmc]"
# Optional compiled accelerator
qmcpy-install-mpmc
```

The second command attempts to install the optional `pyg_lib` accelerator.
MPMC uses a native PyTorch radius graph when the compiled operator is unavailable.
See [MPMC compatibility](../mpmc-compatibility.md) for installation and neighbor
selection details. For GPU support or platform-specific wheels, see the
[PyTorch installation guide](https://pytorch.org/get-started/locally/) and the
[PyTorch Geometric installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

::: qmcpy.discrete_distribution.mpmc.mpmc.MPMC

## UML Specific

![](./umls/discrete_distribution_specific.svg)
