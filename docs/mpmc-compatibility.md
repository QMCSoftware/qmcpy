# QMCPy MPMC Compatibility Matrix

`qmcpy.discrete_distribution.mpmc` depends on the PyTorch Geometric stack, so its support window is narrower than the core QMCPy package. This page records the compatibility policy we should optimize for when pinning dependencies, adding tests, and reviewing MPMC pull requests.

## Recommended Baseline

- Treat MPMC as an optional feature, not part of the minimum QMCPy dependency set.
- Prefer `pyg_lib` plus `torch-geometric`; do not require `torch-cluster` as a separate dependency.
- For reproducible local work and future CI pinning, prefer a modern PyTorch line with matching `data.pyg.org` wheels installed by `qmcpy-install-mpmc`.
- `unittests.yml` runs the full suite on `3.10`-`3.12` and `3.14` plus a slim `core-tests` tier on `3.9` (see [Minimum Python Version by Role](CONTRIBUTING.md#minimum-python-version-by-role)); neither installs MPMC.

## Support Policy

For package requirements, see PyTorch [2] and PyTorch Geometric [3]. The CPU wheel index for PyTorch 2.10.0 [4] shows which builds are available.

| Python | Linux / macOS / Windows | MPMC status | Dependency guidance | CI expectation |
|---|---|---|---|---|
| `3.14` | Target | Supported | `torch >= 2.10`, `torch-geometric >= 2.6.1`, `pyg_lib >= 0.6.0` from the matching `data.pyg.org` wheel index | Run MPMC doctests and unit tests |
| `3.13` | Target | Supported | `torch >= 2.10`, `torch-geometric >= 2.6.1`, `pyg_lib >= 0.6.0` | Run MPMC doctests and unit tests |
| `3.12` | Target | Supported | `torch >= 2.10`, `torch-geometric >= 2.6.1`, `pyg_lib >= 0.6.0` | Run MPMC doctests and unit tests |
| `3.10` to `3.11` | Best effort | Not a release blocker for MPMC | May work with matching PyTorch / PyG wheels, but not required by current CI policy | Optional manual testing only |

Python `3.9` is covered only by the slim `core-tests` tier, which never installs MPMC's PyTorch Geometric stack (see [Minimum Python Version by Role](CONTRIBUTING.md#minimum-python-version-by-role)).

The distinction is intentional:

- Core QMCPy still has a wider Python support window.
- MPMC should track the support window of current PyTorch and PyG releases, which is substantially newer.

## CI Policy

The current CI split is:

- `alltests.yml`: the only workflow that installs the MPMC stack (`qmcpy-install-mpmc`) and runs `make doctests_mpmc` plus the MPMC unit tests, on Python `3.13`. The steps are not OS-gated: Ubuntu alone on feature-branch pushes, all three OSes on full sweeps.
- `unittests.yml`: `3.10` on Windows, `3.11` and `3.14` on macOS, `3.12` on Ubuntu, plus `core-tests` on all three OSes for `3.9`. Neither calls `qmcpy-install-mpmc`, so `test/test_dd_mpmc.py` skips throughout via `pytest.importorskip("pyg_lib")`. This workflow gives **no** MPMC coverage.

See [MPMC Coverage by OS](ci-testing.md#mpmc-coverage-by-os) for the per-operating-system breakdown.

This keeps MPMC enforcement in one place. The trade-off: MPMC regressions are invisible to `unittests.yml`, so raising MPMC coverage means adding a job to `alltests.yml`, not widening the `unittests.yml` matrix.

## Local Developer Commands

Install the usual test and MPMC extras first, then add the platform-specific PyG runtime with QMCPy's installed helper command:

```bash
python -m pip install -e ".[test,test_torch,test_gpytorch,test_botorch,mpmc]"
qmcpy-install-mpmc
```

The `mpmc` extra contains dependencies available from PyPI. The helper handles `pyg_lib` separately because its wheel page depends on the installed PyTorch version and accelerator build, which standard project metadata cannot select.

Then run the MPMC-specific checks:

```bash
make doctests_mpmc
WITH_MPMC=1 make tests_no_docker
```

## Why `pyg_lib` Instead of `torch-cluster`?

The PyG installation guide [1] gives the following requirements.

- PyG is available for Python `3.10` through `3.14`.
- From PyG `2.3` onward, a basic install no longer needs external packages beyond PyTorch.
- `torch-cluster` is no longer required as a separate package because that functionality moved into `pyg-lib >= 0.6.0`.

For QMCPy MPMC, that makes `pyg_lib` the default path we should maintain first.

## References

[1] "PyTorch Geometric installation guide." [Online]. Available: [https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). [Accessed: Sep. 17, 2026].

[2] "PyTorch 2.10.0." [Online]. Available: [https://pypi.org/project/torch/2.10.0/](https://pypi.org/project/torch/2.10.0/). [Accessed: Sep. 17, 2026].

[3] "torch-geometric." [Online]. Available: [https://pypi.org/project/torch-geometric/](https://pypi.org/project/torch-geometric/). [Accessed: Sep. 17, 2026].

[4] "PyG wheel index for `torch-2.10.0+cpu`." [Online]. Available: [https://data.pyg.org/whl/torch-2.10.0+cpu.html](https://data.pyg.org/whl/torch-2.10.0+cpu.html). [Accessed: Sep. 17, 2026].
