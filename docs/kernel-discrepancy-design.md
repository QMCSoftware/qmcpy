# Kernel discrepancy and structured Gram operations: design

**Status:** Draft for discussion. This is a planning PR, not an approved public
API or numerical implementation. The audit distinguishes the historical baseline
at `3c89e7fc` from the follow-up local diagnostic results after merging
`develop` at `d3ae7e4e`.

**Collaborators:** Fred Hickernell and [Laasya (`Laasya-73`)](https://github.com/Laasya-73).
**Coordination:** [Issue #646](https://github.com/QMCSoftware/qmcpy/issues/646)
and [PR #647](https://github.com/QMCSoftware/qmcpy/pull/647).

Read [AGENTS.md](../AGENTS.md), [CONTRIBUTING.md](../CONTRIBUTING.md),
[good practices](good_practices.md), and [AI policy](ai-assisted-contributions.md).
The [audit](kernel-discrepancy-audit.md) records source evidence and reproduction
status; the [reference guide](references/README.md) links the publications.
Record agreements in reviewed design changes and ownership, dependencies,
validation and handoffs in the issue/PR. This consolidation incorporates Fred's
original plan and Laasya's [supporting review](https://github.com/QMCSoftware/qmcpy/blob/a5a6444f/docs/kernel-discrepancy-pr647-review.md);
proposals remain subject to review.

## Goal and scope

Extend QMCPy's existing kernels with a coherent discrepancy interface for
point-set-versus-measure and point-set-versus-point-set comparisons. Fred's
requirements are:

- Cheap discrepancy evaluation for periodic shift-invariant (SI) kernels with
  matching lattice sequences and digitally shift-invariant (DSI) kernels with
  matching digital sequences.
- Reusable structured Gram-matrix operations for Bayesian credible intervals
  and related kernel methods, preserving existing backend/batch capabilities.
- A general dense or blocked path for kernels, measures, or designs without
  a validated fast pairing. Not every kernel supports cheap evaluation.
- Cancellation-resistant evaluation of small discrepancies, spectra, and
  credible-interval factors, following the joint Jagadeeswaran–Hickernell
  papers [1], [2].

Keep a path toward two-sample tests and GP/Bayesian-cubature use without
replacing the existing kernel model prematurely.

Retain the [original MATH 565 convergence plan](https://github.com/fjhickernell/HickernellAcademicLib/blob/83a47281d7763eb8b4b6b2bc1f44412fa531b7f7/classlib/math_565_%E2%86%92_qmcpy_kernels_discrepancy_convergence_plan.md)
as provenance. It uses former repository names, includes placeholder sections,
and predates current QMCPy capabilities; its proposed dataclasses and module
layout are not an approved migration specification.

The first supported fast examples should include one existing SI/lattice
pair and one existing DSI/digital-net pair, with the uniform unit-cube target.
Agree on the exact classes and admissible sampler settings. Reuse existing
kernel evaluation and analytical-integral hooks, with small dense reference
calculations for independent validation. A squared-exponential or another
nonmatching kernel can demonstrate the general path; it does not inherit the
torus/digital-group shortcut merely by being stationary.

## Mathematical contract

For a target probability measure $\mu$, points $x_i$ and quadrature weights
$w_i$, define

$$
m_\mu(x)=\int k(x,y)\,d\mu(y),\qquad
M_\mu=\iint k(x,y)\,d\mu(x)d\mu(y).
$$

The squared norm of the difference between the weighted empirical measure
and the target in the kernel Hilbert space is

$$
D^2=w^T K w-2\sum_i w_i m_\mu(x_i)+M_\mu,
\qquad K_{ij}=k(x_i,x_j).
$$

This expression includes diagonal terms. For two empirical measures the same
quadratic form applies with concatenated points and signed weights (positive
weights for the first measure, negative for the second). For probability
measures and a positive semidefinite kernel this is the squared maximum mean
discrepancy (MMD). Unbiased estimators omit or reweight diagonal terms and are
separate contracts; they can be negative.

The existing `single_integral_01d` and `double_integral_01d` methods are
unit-cube integrals, not arbitrary `TrueMeasure` expectations. See the audit
for the inspected implementation and the finite-bit DSI caveat below.

When the single moment is constant, $m_\mu(x)=M_\mu=M$, write
$R_c=K-M\mathbf{1}\mathbf{1}^T$. With $s=\sum_i w_i$,

$$
D^2=w^T R_c w+M(s-1)^2.
$$

For normalized equal weights and a complete compatible design with constant
row sums, $D^2$ is the mean of any column of $R_c$. If $\rho_0$ is the
constant-mode eigenvalue of $R_c$, then $D^2=\rho_0/n$. Computing this scalar
does not require a transform. For nonconstant target moments use the general
formula and an independently validated stable evaluation, not this shortcut.

## Structured and general computation paths

Treat speed as a property of the kernel, design, target measure, and requested
operation together. The operator should expose its supported capabilities and
requirements instead of assuming every invariant kernel is fast on every design.

For a complete, compatible design of `n = 2**m` points in `d` dimensions:

| Pairing | Equal-weight uniform-target squared discrepancy | Structured Gram operations |
| --- | --- | --- |
| Periodic SI kernel + rank-1 lattice | Evaluate one correctly indexed kernel/remainder column and reduce it: `O(nd)` for fixed-cost coordinate kernels. No FFT is needed for this scalar. | `O(nd + n log n)` spectral setup; `O(n log n)` matvec/solve; `O(n)` log determinant after the spectrum, subject to a valid positive spectrum. |
| DSI kernel + compatible digital net | The analogous one-column reduction: `O(nd)`. | FWHT spectral setup/products/solves with analogous costs and explicit binary precision/order conventions. |
| General/nonmatching pair | Dense or blocked pairwise reference calculation, typically `O(n^2 d)` kernel work; retain analytical target integrals only for supported pairs. | Dense assembly/storage are quadratic; a general dense factorization is typically cubic. Blocking controls evaluation memory and does not create a fast factorization. |

Here, cheap Gram matrices mean a representation supporting cheap operations,
not a promise to return all `n*n` entries cheaply. Materializing the full array
still has quadratic output/storage cost. For fixed kernel parameters, retain
the generator column and spectrum using linear additional storage. Repeated
hyperparameter fitting incurs setup/likelihood work for each parameter trial;
arbitrary-query cross-covariances and posterior variances have separate costs.

Structured Gram compatibility checks must cover complete dyadic point sets, ordering and
transform normalization, common shifts, digital linear scrambling, binary
precision, interlacing, independent sampler replications, and kernel batches.
`fftbr` expects bit-reversed ordering; other lattice orders need a validated
permutation/transform. Do not enable the simple FWHT route for nested uniform
(Owen/NUS) scrambling, arbitrary prefixes, or arbitrary permutations without
an additional valid construction. Pooling independent replications does not
automatically yield one structured Gram matrix. Target transformations,
derivatives, and observation-noise models need their own compatibility contract.

The scalar discrepancy is invariant under reordering of the same complete point set.
A restriction on FFT/FWHT indexing is not automatically a restriction on the
one-column scalar reduction, which requires constant row sums and correct target
moments.

The proposed Gram interface should provide first-column/remainder data,
spectrum, matvec, solve, log determinant, kernel integrals, and explicit dense
materialization. Final method names remain a design decision. Preserve scalar
scale and parameter conventions when connecting it to Bayesian consumers.

## Proposed initial kernel and design pairs

Laasya proposes starting with one SI/lattice combination and one DSI/digital-net combination, with narrow eligibility rules for independent validation.

| Pair | Proposed initial scope | Existing operation to reuse |
| --- | --- | --- |
| `KernelShiftInvar(alpha=1)` + `Lattice` | One complete rank-1 prefix with `n=2^m` points, one replication, `RADICAL INVERSE` order, and either `FALSE` or a common `SHIFT`. Use the continuous unit-cube Uniform measure and equal quadrature weights. | `fftbr` / `ifftbr` for Gram operations in bit-reversed order. |
| `KernelDigShiftInvar(alpha=1)` + `DigitalNetB2` | One complete compatible dyadic prefix in `RADICAL INVERSE` order, one replication, interlacing factor 1, `return_binary=True`, and matching binary precision `t`. Consider `FALSE`, `DS`, `LMS`, and `LMS DS` initially. | `fwht` for a Gram matrix whose XOR structure has been verified. Discrepancy also needs the correct target moments. |

### SI kernel with a lattice

For the SI case, the kernel evaluates modular differences. If all lattice points have the same shift, that shift disappears in `k(X, X[0])`. In linear group order the Gram matrix is circulant; radical-inverse order gives the bit-reversed indexing expected by the existing FFT code.

The initial proposal does not enable the same FFT indexing for `LINEAR` or `GRAY` yet. They represent valid orderings of a complete lattice, but the transform needs a corresponding permutation or a separately verified indexing rule. That restriction is about the **FFT route**, not the scalar discrepancy: reordering the same complete point set does not change the equal-weight discrepancy or the one-column identity.

For this SI kernel and the continuous Uniform target, the single and double kernel moments are both the scale $S$. With equal quadrature weights and diagonals included, the squared discrepancy is the mean of one **directly evaluated remainder** column. That calculation takes $O(nd)$ work at fixed coordinate cost and does not need an FFT. The FFT is useful when we need structured Gram products and solves.

Sources: [lattice sampling](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/discrete_distribution/lattice/lattice.py#L311) · [SI kernel evaluation](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/si_dsi_kernels.py#L480)

### DSI kernel with a digital net

`KernelDigShiftInvar(alpha=1)` and a compatible `DigitalNetB2` prefix are the proposed second pair. For an affine digital construction $x_i=L(i)\oplus\Delta$, we have $x_i\oplus x_j=L(i\oplus j)$. This is why a column formed using binary XOR differences can be used with the existing FWHT, provided the point ordering and precision match the assumed structure.

The historical audit reports passing cases for Gray order and interlacing factor 2. Those are worth following up on, but the initial proposal does not add them to the first supported contract without targeted tests. The initial proposal also excludes NUS pending a kernel-specific compatibility contract. Follow-up diagnostics show that NUS breaks the binary point XOR identity while preserving the order-one DSI Gram structure and FWHT matvecs in the tested configurations. A sufficient point-structure condition is therefore not a necessary condition for all kernels. These results do not establish general NUS eligibility; see the [NUS audit](kernel-discrepancy-audit.md#nus-point-structure-versus-kernel-structure).

For either structured path, compare against a dense reference: symmetry, spectral normalization, matvecs, solves, and positive eigenvalues where a nonsingular covariance solve is required. If the design doesn't match the kernel, or if a prefix is incomplete or replications are pooled, the proposal uses the planned dense or blocked path **only where the kernel–measure moments are supported**. Otherwise, the API should report that the pair is unsupported.

Sources: [digital-net settings](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/discrete_distribution/digital_net_b2/digital_net_b2.py#L218) · [DSI evaluation](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/si_dsi_kernels.py#L1007) · [audit probes](kernel-discrepancy-audit.md#compatibility-probes) · [transforms](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/fast_transform/ft.py#L6)

## Cancellation resistance is part of the interface

For ordinary product kernels in [1, sec. 4.4], let
$k=S\prod_j(1+a_j)$, where $S$ is the kernel scale. Evaluate the base remainder
$R_b=k-S$ directly, using

$$
r_1=a_1,\qquad r_j=r_{j-1}(1+a_j)+a_j,\qquad R_b=Sr_d.
$$

The existing `combine_per_dim_components_raw_m1(..., stable=True)` recurrence
can be reused. Ordinary full-kernel evaluation adds the constant back, so
`kernel(stable=True) - S` can still round away a small remainder. Do not recover
remainder spectra from full spectra by subtraction either.

For ordinary periodic SI kernels with continuous Uniform target and constant
moment $M=S$, the base remainder and centered remainder coincide. For finite-bit
DSI kernels they need not coincide (see below). A candidate public method
`kernel_minus_constant(...)` would return the directly evaluated base remainder,
with associated scale available through a documented mechanism. Method name,
return shape, backend scope and supported kernels require review; unsupported
kernels must not silently perform cancellation-prone subtraction.

For the normalized credible factor in [1], under its constant-moment and
compatible-design assumptions, evaluate $\rho_0/(nS+\rho_0)$ rather than
$1-nS/\lambda_0$, where $\rho_0$ is the directly obtained remainder eigenvalue.
This dimensionless factor is not the full posterior variance or Bayes half-width.
Preserve the model's mean/scale estimation, normalization and distinct
MLE/FULL/GCV formulas. Do not extend the formula to other measures, derivatives
or finite-bit DSI without verifying its assumptions.

Test tiny positive discrepancies against analytical/high-precision references
using relative tolerances that cannot accept zero. Cover weights, dimensions,
sample size, scale, backend and dtype. Define zero/singular cases and distinguish
negative unbiased estimates, harmless roundoff and invalid covariance spectra.
Unconditional absolute values or undocumented jitter must not conceal defects.

## Finite-bit DSI moments (open decision)

The finite-bit DSI moments deserve a decision before we turn on a fast discrepancy calculation. The implemented `to_bin` operation maps a continuous Uniform coordinate onto equally likely binary cells. For the order-1 coordinate term, the average over all $2^t$ XOR values is $4^{-t}$. The zero XOR contributes 1; for each highest set bit $h=0,\ldots,t-1$, there are $2^h$ values contributing $1-3\,2^{h-t}$.

This gives the following single and double moments for the quantized product kernel under independent Uniform coordinates:

$$
M_t=S\prod_j\left(1+\gamma_j4^{-t}\right),
$$

where $\gamma_j$ is the coordinate weight. For example, with one dimension, `t=2`, scale 1, and weight 1, the enumerated mean is **1.0625**, but the historical moment hooks returned **1.0**.

For the implemented kernel, the remainder centered at the finite-bit Uniform moment is $k-M_t$. The collaborators must decide which kernel to use for discrepancy. Options are the implemented finite-bit kernel with its induced Uniform grid measure, or an idealized Walsh kernel with its own evaluation rule and Uniform moments. For the finite-bit interpretation, check the moments by exhaustive small-grid enumeration, require zero squared discrepancy for a full grid against its induced target, and test the FWHT constant mode separately from the Gram matvec.

Sources: [binary quantization](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/util/dig_shift_invar_ops.py#L164) · [order-1 term](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/si_dsi_kernels.py#L1032) · [moment hooks](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/si_dsi_kernels.py#L140)

For clarity, the coordinate average follows from

$$
2^{-t}\left[1+\sum_{h=0}^{t-1}2^h(1-3\,2^{h-t})\right]=4^{-t}.
$$

The base remainder $R_b=k-S$ and the centered remainder $R_c=k-M_t$ are
therefore distinct. For normalized weights, $D^2=w^T R_b w-(M_t-S)$, not
$w^T R_b w$. For nonnormalized weights use the constant-moment identity above
with $M=M_t$. These identities describe the finite-bit kernel, not a claim that
subtracting the correction is numerically stable. A cancellation-resistant
centered implementation and its spectrum need separate validation. The existing
moment hooks returning $S$ are a historical observation, not a validated
finite-bit moment contract. The formula here is restricted to the ordinary
order-one product kernel and independent Uniform coordinates; other DSI families,
orders and derivative combinations need their own moment derivations.

## Proposed first implementation: SI remainder

Laasya proposes starting with **direct remainder evaluation for ordinary `KernelShiftInvar` values**, rather than implementing discrepancy dispatch and structured Gram operators together.

Reuse the [stable product remainder recurrence](#cancellation-resistance-is-part-of-the-interface)
through a small method such as `KernelShiftInvar.kernel_minus_constant(x0, x1)`,
returning the remainder only. For the matching SI/Uniform case, the caller
could obtain $S$ through the existing `double_integral_01d()` hook.

Keep this **additive**: use the existing validation, broadcasting, parameter-batching, and backend conventions without changing `__call__`, supported derivative calls, or the class hierarchy. The likely future code changes would be confined to `qmcpy/kernel/si_dsi_kernels.py` and focused tests in `test/test_kn_kernels.py`. The method name, supported smoothness values, and backend scope still need Fred's agreement.

Sources: [existing stable recurrence](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/si_dsi_kernels.py#L154) · [kernel call path](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/abstract_kernel.py#L110) · [lattice paper, section 4.4](references/README.md)

### First-patch validation

| Check | Independent reference or check |
| --- | --- |
| Ordinary values and scaling | For `alpha=1`, use $R=2\pi^2S\gamma B_2(u)$, with $u=(x-y)\bmod1$. At $S=2.5$, $\gamma=1/8$, the values at $u=0$ and $u=1/2$ are $5\pi^2/48$ and $-5\pi^2/96$. In two dimensions, compare with $S(a_1+a_2+a_1a_2)$. Start with `rtol=1e-13`, `atol=2e-14` for float64. |
| Small positive discrepancy | For a one-dimensional grid with `n=1024`, $S=1$, and $\gamma=10^{-12}$, the expected column mean is $\gamma\pi^2/(3n^2)\approx3.13746274347\times10^{-18}$. Require a positive value with `rtol=1e-8`, `atol=0`. The [audit example](kernel-discrepancy-audit.md#cancellation-sensitive-discrepancy) shows that averaging the full kernel and then subtracting its constant can return zero. |
| Shapes and existing behavior | Check `(2,1,1)` by `(1,3,1)` inputs with two scale/weight batches, expecting `(2,2,3)`. Confirm ordinary and `stable=True` full-kernel results remain unchanged, and run existing derivative regressions. |
| Backend behavior | Verify NumPy first. If Torch is included in the approved scope, also test values, shapes, dtype, device, and scale/weight gradients. Include compiled calls if Fred wants those covered in the first patch. |

Leave DSI centering, the general discrepancy API, structured Gram operators, and Bayesian integration for their own issues and implementation PRs. The combined-SI symmetry, shifted spectra, signed-integral, and GCV problems already recorded in the [audit](kernel-discrepancy-audit.md#historical-baseline-problems-to-triage) also deserve separate regression and fix work, rather than being bundled into this feature.

## Implementation sequence

1. Triage historical defects into separate issue-linked regression/fix work;
   recheck the current integration baseline before treating them as open bugs.
2. Review the mathematical contracts and the proposed narrow SI remainder
   patch above. Do not combine new discrepancy dispatch with this first patch.
3. Establish general dense/blocked squared discrepancy, then the validated
   SI scalar fast path; resolve DSI target moments before enabling its scalar path.
4. Develop reusable structured Gram operations and validate both FFT and FWHT
   against dense and independent references.
5. Integrate Bayesian consumers only after relevant correctness fixes and
   model-specific credible-factor validation. Expand kernels, measures, prefix
   operations and other consumers through focused follow-up issues.

The sequence is proposed, not an assignment or approval. Preserve the existing
kernel hierarchy, public evaluation and GP/Bayesian behavior. Track parallel work
in issue-linked branches with explicit dependencies. See [AGENTS.md](../AGENTS.md) for safe Git
workflow; do not edit a shared branch concurrently or force-push it.

## Decisions to resolve together

1. **Public API and compatibility.** Use discrepancy terminology and explain
   its relationship to maximum mean discrepancy (MMD). Agree on public names,
   result shapes, and extension points before adding classes. Prefer extending
   `AbstractKernel` and existing measure concepts over a parallel hierarchy.
2. **Squared values and estimators.** Distinguish empirical discrepancy,
   squared discrepancy, and an unbiased estimator of squared discrepancy.
   The prototype's `mmd` and prefix helpers have different default output
   conventions; unsquared outputs currently clip negative squared estimates.
   Specify negative-estimate handling and samples too small for the requested
   estimator rather than inheriting silent clipping or estimator switching.
3. **Kernel–measure compatibility.** List supported pairs and the exact
   single/double-integral formulas needed by each operation. Retain the old
   plan's requirement for analytical integrals; unsupported pairs must fail
   clearly rather than silently use Monte Carlo. Validate that the supplied
   measure adapter and kernel parameters actually match.
4. **Three kinds of weights.** Name coordinate/kernel weights,
   sample/quadrature weights, and weights on a sequence of prefix objectives
   separately. The prototype centered kernel uses `gamma**2`, while current
   SI/DSI and MPMC coordinate weights enter linearly. Agree on normalization
   and conversion instead of carrying parameter values across unchanged.
5. **Array, backend, and resource contracts.** Specify accepted dimensions,
   batching, dtype/device behavior, and memory limits. Begin with a dense
   reference; define blocked evaluation of the same finite sum before large
   examples. Decide whether the first implementation needs PyTorch/autograd support.
6. **Fast paths and stable representations.** Agree on capability dispatch,
   transform/order metadata, remainder/spectrum access, singular behavior,
   and dense fallback. Validate matrix symmetry/positive semidefiniteness,
   operations, and discrepancy separately; matching a dense multiplication
   alone does not establish a valid covariance.
7. **Finite-bit DSI moments.** Choose between the implemented quantized kernel
   and a separately defined idealized Walsh kernel. Confirm centering, moment
   hooks and full-grid tests before enabling DSI discrepancy.
8. **First patch ownership and scope.** Laasya proposes the SI remainder method;
   Fred and Laasya must agree on ownership, supported smoothness, backend and
   compiled-call requirements in issue #646. No interface is approved here.

## Acceptance criteria across implementation stages

After the design decisions above are agreed, create focused implementation
issues with named owners and concrete completion conditions. The applicable implementation PRs should include the following checks in
their respective scopes; the SI remainder patch has its own narrower criteria above:

- A documented contract for the selected comparison and supported pairs,
  including shapes, normalization, outputs, and invalid-input behavior.
- Small deterministic checks against independently derived formulas or
  trusted existing implementations, including diagonal terms and estimator
  differences; compare dense and blocked calculations when blocking is added.
- Edge cases for insufficient samples, mismatched dimensions, unsupported
  kernel–measure pairs, weight conventions, and finite numerical results.
- SI/lattice and DSI/digital-net structured-versus-dense products/solves,
  symmetry and spectra, common-shift invariance, ordering/scrambling rejection,
  independent replications, and supported Torch parameter gradients.
- Cancellation-sensitive discrepancies and credible factors checked against
  high precision, including explicit preservation of a tiny positive result.
- Bayesian signed-integrand and MLE/FULL/GCV regression checks, and clearly
  measured setup, repeated-operation, and dense-output costs.
- A reproducible demo and doctestable examples explaining the interpretation
  and limits of the reported discrepancy.
- Focused tests, affected documentation checks, AI-use disclosure, CI, and
  the required two human reviews before a maintainer merges.

The planning PR does not close the feature issue or establish that any of
these implementation criteria have already been met.

## References

[1] R. Jagadeeswaran and F. J. Hickernell, "Fast automatic Bayesian cubature
using lattice sampling," *Statistics and Computing*, vol. 29, pp. 1215–1229,
2019, doi: [10.1007/s11222-019-09895-9](https://doi.org/10.1007/s11222-019-09895-9).
See Section 4.4, p. 1224, in the [published article](https://doi.org/10.1007/s11222-019-09895-9). An [author preprint](https://arxiv.org/abs/1809.09803v2) is also available.

[2] R. Jagadeeswaran and F. J. Hickernell, "Fast Automatic Bayesian Cubature
Using Sobol’ Sampling," in *Advances in Modeling and Simulation: Festschrift
for Pierre L’Ecuyer*, Z. Botev, A. Keller, C. Lemieux, and B. Tuffin, Eds.,
pp. 301–318, 2022, doi: [10.1007/978-3-031-10193-9_15](https://doi.org/10.1007/978-3-031-10193-9_15).
See Section 3.3, pp. 307–310, in the [published chapter](https://doi.org/10.1007/978-3-031-10193-9_15).
