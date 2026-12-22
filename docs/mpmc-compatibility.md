# QMCPy MPMC Compatibility Matrix

`qmcpy.discrete_distribution.mpmc` depends on the PyTorch Geometric stack, so its support window is narrower than the core QMCPy package. This page records the compatibility policy we should optimize for when pinning dependencies, adding tests, and reviewing MPMC pull requests.

## Recommended Baseline

- MPMC is an optional QMCPy feature. Its required dependencies are PyTorch and PyTorch Geometric.
- `pyg_lib` provides an optional compiled accelerator. Use `qmcpy-install-mpmc` to try the matching `data.pyg.org` wheels.
- `unittests.yml` runs the full suite on `3.10`-`3.12` and `3.14` plus a slim `core-tests` tier on `3.9` (see [Minimum Python Version by Role](CONTRIBUTING.md#minimum-python-version-by-role)); neither installs MPMC.

## Support Policy

For package requirements, see PyTorch [2] and PyTorch Geometric [3]. The CPU wheel index for PyTorch 2.10.0 [4] shows which builds are available.

| Python | Linux / macOS / Windows | MPMC status | Dependency guidance | CI expectation |
|---|---|---|---|---|
| `3.14` | Target | Supported | `torch >= 2.10, < 2.13`, `torch-geometric >= 2.6.1`, optional `pyg_lib >= 0.6.0` | Run MPMC doctests and unit tests |
| `3.13` | Target | Supported | `torch >= 2.10, < 2.13`, `torch-geometric >= 2.6.1`, optional `pyg_lib >= 0.6.0` | Run MPMC doctests and unit tests |
| `3.12` | Target | Supported | `torch >= 2.10, < 2.13`, `torch-geometric >= 2.6.1`, optional `pyg_lib >= 0.6.0` | Run MPMC doctests and unit tests |
| `3.10` to `3.11` | Best effort | Not a release blocker for MPMC | May work with matching PyTorch / PyG wheels, but not required by current CI policy | Optional manual testing only |

Python `3.9` is covered only by the slim `core-tests` tier, which never installs MPMC's PyTorch Geometric stack (see [Minimum Python Version by Role](CONTRIBUTING.md#minimum-python-version-by-role)).

The distinction is intentional:

- Core QMCPy still has a wider Python support window.
- MPMC should track the support window of current PyTorch and PyG releases, which is substantially newer.

## CI Policy

All Tests installs the MPMC stack and runs MPMC doctests and unit tests on
Python `3.13`. Feature-branch push runs use Ubuntu, and full sweeps use all
three operating systems. Radius-graph tests force the fallback on every selected runner.
On Ubuntu, `MPMC_REQUIRE_COMPILED=1` also requires the real compiled operator
to pass the targeted graph tests.

Unit Tests uses extras that omit the MPMC stack. MPMC tests skip when PyTorch or
PyTorch Geometric is unavailable.

See [MPMC Coverage by OS](ci-testing.md#mpmc-coverage-by-os) for the per-operating-system breakdown.

## Radius graph

MPMC uses PyG's compiled radius-graph operator when available and falls back to
native PyTorch otherwise. Both paths limit each target to 32 incoming edges.
The fallback selects the nearest sources within the radius in the same batch
and breaks equal-distance ties by input order. When self-loops are enabled, it
reserves one of the 32 slots for the target itself. It computes distances in
blocks of target nodes to limit peak memory.

When more than 32 candidates are in range, PyG can select a different subset
than the fallback. Backend availability can therefore change the training graph
and the newly trained point set.

## Local Developer Commands

Install the usual test and MPMC extras, then try the compiled accelerator with
QMCPy's installed helper command:

```bash
python -m pip install -e ".[test,test_torch,test_gpytorch,test_botorch,mpmc]"
qmcpy-install-mpmc
```

The `mpmc` extra includes PyTorch and PyTorch Geometric from PyPI. The helper
tries `pyg_lib` wheels that match the installed PyTorch and accelerator builds,
then the pinned source release. If neither installation succeeds, the helper
warns and continues.

Then run the MPMC-specific checks:

```bash
make doctests_mpmc
python -m pytest -q test/test_dd_mpmc_radius_graph.py
WITH_MPMC=1 make tests_no_docker
```

Set `MPMC_REQUIRE_COMPILED=1` for the targeted graph tests to require a working
compiled operator, as on hosted Ubuntu runners.

## Why `pyg_lib` Instead of `torch-cluster`?

The PyG installation guide [1] gives the following requirements.

- PyG is available for Python `3.10` through `3.14`.
- From PyG `2.3` onward, a basic install no longer needs external packages beyond PyTorch.
- `torch-cluster` is no longer required as a separate package because that functionality moved into `pyg-lib >= 0.6.0`.

QMCPy uses `pyg_lib` as its preferred compiled accelerator.

## References

[1] "PyTorch Geometric installation guide." [Online]. Available: [https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). [Accessed: Sep. 17, 2026].

[2] "PyTorch 2.10.0." [Online]. Available: [https://pypi.org/project/torch/2.10.0/](https://pypi.org/project/torch/2.10.0/). [Accessed: Sep. 17, 2026].

[3] "torch-geometric." [Online]. Available: [https://pypi.org/project/torch-geometric/](https://pypi.org/project/torch-geometric/). [Accessed: Sep. 17, 2026].

[4] "PyG wheel index for `torch-2.10.0+cpu`." [Online]. Available: [https://data.pyg.org/whl/torch-2.10.0+cpu.html](https://data.pyg.org/whl/torch-2.10.0+cpu.html). [Accessed: Sep. 17, 2026].
