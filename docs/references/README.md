# References for Kernel Discrepancy and Structured Gram Operations

The following publications provide the mathematical foundation for the kernel discrepancy and structured Gram operations proposed in [issue #646](https://github.com/QMCSoftware/qmcpy/issues/646).

## Primary references

### 1. Fast Automatic Bayesian Cubature Using Lattice Sampling

R. Jagadeeswaran and F. J. Hickernell, *Statistics and Computing*, 29, 1215–1229 (2019).

- [Published article](https://doi.org/10.1007/s11222-019-09895-9)
- [Author preprint](https://arxiv.org/abs/1809.09803v2)

**Relevant material:** Section 4.4, "Overcoming cancellation error," p. 1224.

This section provides the recurrence for stable kernel remainder evaluation and the cancellation-resistant credible-interval formulas (40a–c).

### 2. Fast Automatic Bayesian Cubature Using Sobol' Sampling

R. Jagadeeswaran and F. J. Hickernell, *Advances in Modeling and Simulation*, pp. 301–318 (2022).

- [Published chapter](https://doi.org/10.1007/978-3-031-10193-9_15)

**Relevant material:** Section 3.3, pp. 307–310.

This section provides the mathematical foundation for digital shift-invariant kernels, structured Gram matrices, and Walsh diagonalization.

## Additional reference

### 3. Matching Kernels Thesis

Jagadeeswaran Rathinavel.

- [Thesis on arXiv](https://arxiv.org/abs/2210.03253)

Section 6.1 provides additional material on numerical cancellation for shift-invariant and digital shift-invariant kernels.

## Related documentation

- [Kernel discrepancy design](../kernel-discrepancy-design.md)
- [Kernel discrepancy source audit](../kernel-discrepancy-audit.md)

Publisher PDFs are not distributed with this repository. Readers should access the publications through the external links provided above.
