# Kernel discrepancy and structured Gram operations: source audit

**Historical baseline:** [`3c89e7fc`](https://github.com/QMCSoftware/qmcpy/tree/3c89e7fc),
audited November 3, 2026. Fred's original audit and Laasya's supporting review
provide the evidence below. No numerical fixes are included in this planning PR.
**Follow-up run:** cleanup commit `250ebedc8911b0a073c529d5b78db60bfb886e6f`,
which includes `develop` at `d3ae7e4e`. Laasya executed the six original probes
and a separate NUS diagnostic on Windows 11, Python 3.13.5, NumPy 2.5.5,
SciPy 1.18.1, QMCToolsCL 1.2.4 and QMCPy 2.4. The reported worktree changes
were the design, audit and diagnostic script only. Torch was not installed.
These are local diagnostic results, not CI or implementation validation.

See [issue #646](https://github.com/QMCSoftware/qmcpy/issues/646), the
[design](kernel-discrepancy-design.md) and [references](references/README.md).

## Existing capabilities and source inventory

The QMCPy inventory below was checked at
[`3c89e7fc`](https://github.com/QMCSoftware/qmcpy/tree/3c89e7fc);
recheck affected interfaces when `develop` advances.

| Source | Existing capability and integration constraint |
| --- | --- |
| [QMCPy kernel API](api/kernels.md) and [AbstractKernel](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/abstract_kernel.py) | Existing NumPy/PyTorch evaluation, parameter batches, derivatives, and trainable parameters. Calls broadcast arrays with final coordinate dimension; they do not automatically turn two `(n, d)` and `(m, d)` arrays into a Gram matrix. Preserve these capabilities. |
| Existing `single_integral_01d` and `double_integral_01d` kernel methods | These are unit-cube integrals, not expectations for an arbitrary `TrueMeasure`. Gaussian/squared-exponential and SI/DSI families implement them; not every kernel does. |
| [Classlib discrepancy prototype](https://github.com/fjhickernell/HickernellAcademicLib/tree/83a47281d7763eb8b4b6b2bc1f44412fa531b7f7/classlib/discrepancy) | Contains sample/sample and sample/analytical-measure comparisons, prefix calculations, and several kernels. The uniform-measure adapter has analytical formulas for the centered kernel. It is reference code to evaluate, not a package to copy wholesale. |
| [Kronecker helpers](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/discrete_distribution/kronecker.py) and [MPMC utilities](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/discrete_distribution/mpmc/utils.py) | Existing specialized discrepancy calculations and losses provide comparison cases. Their weight and output conventions need explicit reconciliation with a general interface. |
| [SI/DSI examples](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/si_dsi_kernels.py) and [Bayesian cubature](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/stopping_criterion/abstract_cub_bayes_ld_g.py) | FFT/FWHT products and solves already appear in public-kernel doctests; private Bayesian paths already use first-column spectra. The gap is a shared, validated operator/discrepancy interface. The audit also found baseline correctness defects that must not become the new contract. |

Related work includes [historical discrepancy PR #378](https://github.com/QMCSoftware/qmcpy/pull/378),
[Lattice kronecker PR #556](https://github.com/QMCSoftware/qmcpy/pull/556),
[shift/NaN issue #612](https://github.com/QMCSoftware/qmcpy/issues/612), and
[shape issue #629](https://github.com/QMCSoftware/qmcpy/issues/629).
Check their latest state and avoid duplicating pending fixes. Do not base this
feature on an unmerged branch without an explicit dependency decision.

Additional source details from the original audit:

| Area | Evidence in this revision | Consequence |
| --- | --- | --- |
| Public SI/DSI kernels | [si_dsi_kernels.py](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/si_dsi_kernels.py), including FFT matvec/solve examples near lines 257–279 and FWHT examples near 812–819, 1117–1124, and 1395–1402. | Reuse the existing classes and transforms; do not rebuild the old Classlib kernel hierarchy. |
| Unit-cube integrals | `AbstractSIDSIKernel` methods near lines 140–152 return the constant `scale` for ordinary kernel values. | The hooks return `scale`; this is valid for the ordinary SI/Uniform case but does not establish the finite-bit DSI moment. Matching designs need correct moments and constant row sums. |
| Transforms | [ft.py](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/fast_transform/ft.py): orthonormal `fftbr`/`ifftbr`, `fwht`, and Torch variants. | Preserve bit-reversal, normalization, last-axis batching, binary precision, and supported parameter gradients. |
| Bayesian fast paths | [Lattice spectrum](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/stopping_criterion/cub_qmc_bayes_lattice_g.py#L251), [digital-net spectrum](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/stopping_criterion/cub_qmc_bayes_net_g.py#L251), and [spectral objective/credible bounds](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/stopping_criterion/abstract_cub_bayes_ld_g.py#L113). | First-column FFT/FWHT and spectral likelihood work already avoid dense inverses/determinants. Private kernel formulas need reconciliation with public kernels and independent correctness checks. |
| Cancellation protection | Public `combine_per_dim_components_raw_m1(..., stable=True)` near lines 154–189; Bayesian `kernel_t`, remainder spectra, and `avoid_cancel_error` paths. | Retain and expose the remainder through public discrepancy/Gram operations instead of subtracting the constant after full evaluation. |
| General discrepancy and reusable Gram operators | No general public discrepancy package or reusable structured Gram/operator class was found in the inspected tree. Specialized Kronecker/MPMC calculations exist. | The main architectural work is a common capability/operation contract and independently validated consumers. |

## Compatibility probes

These are historical observations at `3c89e7fc`, not a proof for every permitted
parameter, device, precision, or design. The original experiment definitions for
some results were not retained in the supplied audit. See the evidence table
below before treating any number as reproducible.

- SI/lattice, `n=16`: the documented bit-reversed FFT product agreed with
  dense multiplication to about `3.6e-15` in radical-inverse order. Applying
  that same indexing unchanged to LINEAR or GRAY order produced errors about
  `9.1` and `8.9`. Support another order through an explicit verified
  permutation/transform, or reject/fall back.
- DSI/digital net, `n=8`, `d=2`, seed 11, binary precision 32: dense/FWHT
  products agreed within `3.2e-15` for FALSE, DS, LMS, and LMS DS in radical
  inverse and Gray order. NUS failed the same simple group-based product,
  with errors about `0.0922` and `0.1039` respectively.
- The three DSI families passed small products with two independent sampler
  replications and two kernel parameter batches. Interlacing factors 1 and 2
  passed; the sampler's interlacing factor and kernel's smoothness/combination
  parameters remain distinct.
- CPU Torch float64 products and trainable-parameter gradients agreed with
  dense calculations within approximately `7.2e-15` and `1.1e-14` in those
  small cases. This does not establish every input-derivative contract.
- Whole-design common modular/digital shifts cancel in the correct pairwise
  kernel column. Independent replications should be processed independently;
  their cross-replication Gram blocks do not inherit a single transform.

Full dyadic prefixes are the proposed initial fast-path contract. A sampler accepting
an interval, or a kernel being stationary, does not by itself prove the
matrix has the required group structure.

## Historical baseline problems to triage

Record focused regression/fix tasks before reusing the affected code as an
oracle. These findings belong to the existing revision; the planning branch
contains no attempted numerical fixes.

| Finding | Observed evidence | Required check |
| --- | --- | --- |
| Combined SI kernel can be nonsymmetric | `KernelShiftInvarCombined.get_per_dim_components` near [line 725](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/kernel/si_dsi_kernels.py#L725) evaluates Bernoulli degrees 1–4 with coefficients associated with even-degree kernels. The historical `n=8`, `d=3` example had `max(abs(K-K.T)) = 35.3878784`. | Check the intended kernel against its formula; test symmetry/PSD as well as fast/dense operation parity. |
| Bayesian lattice spectrum uses shifted coordinates as a column | The integration loop stores randomized points in `data.xfull` and passes them through the objective to the private kernel. Its direct polynomial evaluation does not subtract the first point. For `n=32`, `d=3`, seed 11, order 1, fixed `theta=.5`, the restored spectrum differed from the correct dense spectrum by `0.956173`, with minimum eigenvalue `-0.226934`. Using `(X-X[0]) % 1` reduced error to `1.9e-15`. | Verify the actual integration call path and construct `K(X,X[0])` or equivalent differences; preserve returned spectrum normalization. |
| Analogous digital-shift spectrum mismatch | Private order 1, parameter `.5`, matches public DSI order 1 with coordinate weight `.05`. At `n=8`, `d=2`, seed 11, LMS DS, the restored spectrum error was `0.4220068`; XOR differences reduced it to `1.8e-15`. | Correct first-column construction and separately validate the design's group structure. Correcting a first column alone does not establish FWHT diagonalizability, including for NUS. |
| Bayesian integral sign is lost | [AbstractCubBayesLDG near line 187](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/stopping_criterion/abstract_cub_bayes_ld_g.py#L187) applies `abs` to the estimate. A negative linear integrand with target integral `-1.5` produces approximately `+1.5` for both samplers in MLE and FULL modes. | Signed-integrand regression independent of credible-width checks. |
| GCV raises a runtime error | Near [line 171](https://github.com/QMCSoftware/qmcpy/blob/3c89e7fc/qmcpy/stopping_criterion/abstract_cub_bayes_ld_g.py#L171), `temp(temp != 0)` calls a NumPy array. Both GCV probes below raise `TypeError`. | Explicit GCV execution and formula checks, not only the default MLE path. |
| Public stable evaluation does not preserve a separately accessible tiny remainder | Ordinary SI/DSI evaluation adds the stable remainder back to the constant. In the `n=1024`, weight `1e-12` example below, subsequent subtraction gives `0.0`; the known squared discrepancy is about `3.13746274347e-18`. | Direct public remainder access and relative/high-precision checks that cannot pass by returning zero. |

At the audited revision, the objective applied absolute values to eigenvalues. A new
operator must distinguish roundoff from a materially invalid covariance;
absolute values must not conceal a broken kernel or first-column assumption.

## Reproducing the key findings

The diagnostic script [scripts/kernel_discrepancy_audit.py](../scripts/kernel_discrepancy_audit.py)
collects the supplied experiments, an explicitly parameterized DSI
structure probe and the follow-up NUS point-structure diagnostic. Its location is proposed for review. It prints observed
results and source/environment metadata instead of requiring historical bugs
still to fail. Unexpected probe-level exceptions are reported and produce a
nonzero exit status. The Bayesian mode probe reports mode-specific exceptions
as observations; inspect them individually. This is not a regression test suite.

Run from the repository root with QMCPy installed from the intended checkout
in its development environment. Confirm that `QMCPy module` and `QMCPy source
revision` identify that checkout, not a stale installed copy or the separate
local implementation worktree.

```bash
PYTHONPATH=. python scripts/kernel_discrepancy_audit.py --probe all
```

Use `--probe si-ordering`, `--probe dsi-moments`, `--probe dsi-structure`,
`--probe digital-column`, `--probe cancellation`, `--probe bayes-and-symmetry`,
or `--probe nus-point-structure`
for individual experiments. To reproduce historical results, use a separate
checkout of `3c89e7fc` and the same script without changing the active branch.
Record Python, NumPy, QMCPy source revision, worktree state, dependency versions
and outputs for each run. Retain the baseline results separately from results
on the merged revision.

| Finding | Reproduction and historical observations | Follow-up status |
| --- | --- | --- |
| SI ordering | `si-ordering`: n=16, d=2, generating vector `[1, 3]`, m_max=4, no randomization, alpha=1, weight=1/8, v=(1,...,16)/16. Laasya's independent Bernoulli reference gave matvec errors approximately 3.6e-15, 0.47 and 0.073 for radical inverse, linear and Gray. | Reproduced: errors 3.553e-15, 0.4743643 and 0.07325054; all column errors 1.11e-16. Fred's 9.1 and 8.9 remain historical, with incomplete settings. |
| DSI compatibility | `dsi-structure`: n=8, d=2, t=32, seed=11, alpha=1, scale=1, weight=.05, v=(1,...,8)/8, explicit orders and scramblings. Compares FWHT matvec, dense XOR structure, symmetry and eigenvalues. | Executed: all five modes, including NUS, had zero Gram structure and symmetry errors, positive minimum eigenvalue about 0.04078125, and matvec errors at most 3.56e-15. See the NUS follow-up below; this does not reproduce the historical NUS failure. |
| Combined SI symmetry | `bayes-and-symmetry`: n=8, d=3, seed=11, scale=1, lengthscales=[1,.5,.25]. Historical maximum asymmetry 35.3878784. | Reproduced: maximum asymmetry 35.38787840769986. |
| Bayesian shifted lattice spectrum | Original audit describes n=32, d=3, seed=11, order 1, theta=.5, but does not supply the complete private-kernel call and normalization. | Historical observation only; recover exact probe or create an independently validated reproduction before claiming the defect on current develop. |
| Digital-shift spectrum | `digital-column`: n=8, d=2, seed=11, t=32, private parameter .5 and public weight .05. Restore `lambda_factor` before comparing spectra. Historical LMS DS errors 0.4220068 (raw) and 1.8e-15 (XOR). | Reproduced: raw LMS, DS, LMS DS errors 1.776e-15, 0.1411853, 0.4220068; all XOR-corrected errors 1.776e-15. A correct column does not establish full Gram structure. |
| Signed estimates / GCV | `bayes-and-symmetry`: seed 7, n_init=n_limit=32, abs_tol=10, target -1.5; MLE/FULL reported +1.500004667 (lattice) and +1.503910065 (net); GCV raised `TypeError: 'numpy.ndarray' object is not callable`. | Reproduced: MLE/FULL estimates +1.5000046672413436 (lattice), +1.5039100646981751 (net); both GCV modes raised the historical TypeError. |
| Cancellation | `cancellation`: n=1024, d=1, scale=1, weight=1e-12. Historical full subtraction 0.0, direct Bernoulli mean 3.137462743292149e-18, analytical value 3.13746274346967e-18. | Reproduced: full subtraction 0.0; direct 3.137462743292149e-18; known 3.13746274346967e-18 (relative error about 5.66e-11). |
| Finite-bit DSI moment | `dsi-moments`: d=1, t=2, alpha=1, scale=1, weight=1, grid [0,1/4,1/2,3/4]. Laasya reported row/global means 17/16 and hooks returning 1. | Reproduced: row/global means 1.0625, hooks 1.0; full-grid squared discrepancy 0.0 with the quantized moment, 0.0625 with current hooks. |
| Replications, batches, interlacing and Torch gradients | Historical observations above, without complete original probe definitions. | Not independently reproducible from supplied material; require explicit future probes before claiming support. |

### NUS: point structure versus kernel structure

The follow-up diagnostic, now available as `--probe nus-point-structure`,
compares the coordinatewise binary XOR identity with the dense Gram matrix
identity $K_{ij}=K_{i\oplus j,0}$ and a FWHT matvec. It uses
`RADICAL INVERSE` order, `t=32`, order-one DSI, scale 1, weight .05,
and $v=(1,\ldots,n)/n$. For each size, seeds 7, 11 and 19 produced
identical reported errors (to the displayed precision):

| n | d | Randomization | Coordinatewise XOR mismatches | Max Gram structure error | Max matvec error |
| --- | --- | --- | --- | --- | --- |
| 8 | 2 | LMS DS | 0 | 0 | 3.553e-15 |
| 8 | 2 | NUS | 84 | 0 | 3.553e-15 |
| 16 | 3 | LMS DS | 0 | 0 | 8.882e-15 |
| 16 | 3 | NUS | 630 | 0 | 8.882e-15 |
| 32 | 5 | LMS DS | 0 | 0 | 2.132e-14 |
| 32 | 5 | NUS | 4650 | 0 | 2.132e-14 |

The mismatches count individual coordinate entries in the pairwise XOR arrays,
not distinct pairs of points. The affine binary identity is sufficient for
XOR structure of a DSI Gram matrix, but these observations show it is not
necessary for this kernel. One mathematical explanation is that nested
prefix-preserving binary permutations preserve the location of the first
differing digit, and the order-one coordinate term depends only on the
highest set bit of the XOR (and the zero case). This suggests a kernel-specific
route to compatibility, not a general NUS guarantee. Higher-order and combined
DSI kernels and interlaced constructions need separate analysis and validation.
The original NUS failure remains historical because its complete settings
were not supplied. Retain the conservative initial eligibility proposal.

### Cancellation-sensitive discrepancy

The analytical one-dimensional grid reference is
$D^2=\gamma\pi^2/(3n^2)$ at scale 1. The script computes it separately from
the direct Bernoulli remainder and the full-kernel subtraction. Future
implementation tests must require positivity and relative accuracy, not merely
an absolute tolerance accepting zero.

### Finite-bit DSI moment

The order-one moment derivation and proposed target conventions are in the
[design](kernel-discrepancy-design.md#finite-bit-dsi-moments-open-decision).
The four-cell enumeration checks the implemented quantized kernel, not an
idealized continuous Walsh kernel. The audit does not change the existing hooks.

## Existing tests and remaining validation

Fred reported that this command passed **8 tests** on historical baseline `3c89e7fc`:

```bash
python -m pytest -q test/test_kn_kernels.py \
    test/test_ft_fast_transform_fallbacks.py test/test_sc_cubbayes_vec.py
```

Their success does not cover the failures reproduced above. The implementation
work needs direct structured/dense parity, symmetry/PSD, ordering and shift
invariants, incompatible scrambling, independent replications, supported
gradients, analytical moments, signed estimates, every supported credible
mode, cancellation stress cases, and explicit cost measurements. Full test
and notebook suites were not run for this documentation-only audit.

The focused pytest command was rerun in the follow-up environment
after installing scikit-learn 1.10.0.

Results: **7 passed, 1 skipped, 5 subtests passed in 23.54 seconds**.

The environment reported no broken dependency requirements. All seven
diagnostic probes were also executed successfully. The additional NUS
point-structure diagnostic reproduced the results reported above.

PyTorch was not installed, and the full test and notebook suites were
not run. These results establish focused baseline validation, not
validation of the proposed implementation or completion of CI.
The private lattice spectrum, historical NUS failure, and Torch/replication/
batch/interlacing observations remain unreproduced here.
