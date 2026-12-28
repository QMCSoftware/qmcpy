# CI/CD Testing

This page summarizes QMCPy's current GitHub Actions CI layout.

## Workflows

| Workflow | Trigger | Runner / Python | Main work |
|---|---|---|---|
| `alltests.yml` | Feature-branch `push` | `ubuntu`, Python `3.13` | <ul><li>Non-Docker doctests</li><li>MPMC doctests and unit tests (Ubuntu only)</li><li>`unittests`</li><li>Coverage upload</li></ul> |
| `alltests.yml` | `push` to `develop` or `master`; PR into `develop` or `master`; branch name ending in `choi`; `workflow_dispatch` | `ubuntu`, `macos`, `windows`; Python `3.13` | <ul><li>Doctests</li><li>MPMC doctests and unit tests on all three OSes</li><li>`unittests`</li><li>Coverage upload</li><li>Booktests</li><li>Linux-only UMBridge doctests when Docker is available</li></ul> |
| `unittests.yml` (`tests` job) | `push` to `develop` or `master`; PR into `develop` or `master`; `workflow_dispatch` | `ubuntu`, `macos`, `windows`; Python `3.10`, `3.11`, `3.12`, `3.14` | <ul><li>Install test and optional extras</li><li>Run `unittests`</li><li>No MPMC stack installed, so MPMC unit tests skip</li></ul> |
| `unittests.yml` (`core-tests` job) | same as above | `ubuntu`, `macos`, `windows`; Python `3.9` | <ul><li>Build and install the no-extra user wheel, check dependencies, and import outside the source tree</li><li>Install `test_core`, then run `unittests_core` (no booktests)</li><li>Blocking test of the declared support-policy floor, on every supported OS</li></ul> |
| `unittests.yml` (`prerelease-tests` job) | same as above | `ubuntu`; Python `3.15.0-rc.1` | <ul><li>Uses `actions/setup-python` with `allow-prereleases`</li><li>Install `test_core`, run `unittests_core`</li><li>Non-blocking compatibility check</li></ul> |
| `docs.yml` | `push` to `master` | `ubuntu`, Python `3.13` | <ul><li>`uml`</li><li>`copydocs`</li><li>`mkdocs gh-deploy --force`</li></ul> |
| `pep8.yml` | `push` to `develop` or `master`; `workflow_dispatch` | `ubuntu`, Python `3.13` | <ul><li>`check_pep8`</li><li>Open a badge-update pull request if badge assets change</li></ul> |
| `pypi-stats.yml` | Weekly schedule; `workflow_dispatch` | `ubuntu`, Python `3.13` | <ul><li>Regenerate PyPI download statistics</li><li>Publish updated files</li></ul> |

There is no nightly CI schedule.

## Policy

- On a feature push, All Tests skips the push matrix if a mergeable PR from the same repository into `develop` or `master` covers that commit. If the lookup fails or mergeability is unknown, the push tests still run.
- The All Tests and Unit Tests matrices let the other jobs finish if one fails.
- macOS and Windows in `alltests.yml` are reserved for `develop`/`master` pushes, pull requests into those branches, branches whose name ends in `choi`, and manual runs.
- `concurrency` cancels superseded runs in both workflows; in `alltests.yml`, `push` and `pull_request` use separate groups so a PR does not inherit cancelled sibling checks from a same-SHA push.
- All Tests runs the Python `3.13` unit suite with MPMC on all three platforms. Unit Tests covers the other Python versions. For a manual `3.13` run, select All Tests.
- The full, core and pre-release Unit Tests jobs can run in parallel as runners become available. They use `actions/setup-python`. All Tests uses it on Windows and Conda on Unix.
- All Tests caches dependency wheels once. Full Unit Tests uses the pip cache from `actions/setup-python`. An exact cache hit skips the separate wheel build in either workflow. Installation and testing still run. The Python 3.9 core jobs always build and verify a fresh QMCPy wheel.
- Both workflows clean up Linux runner tools only when less than 20 GiB is free.
- Full sweeps run notebook tests with Parsl on Unix and three pytest workers on Windows. To repeat the Windows selection, run `make booktests_parallel_pytest PYTEST_XDIST="-n 3 --dist=worksteal" PYTEST="-m 'not slow' --durations=20"`.
- Notebook tests shorten the Brownian bridge, mixed distribution and qEI benchmarks in memory. The projection test uses the bundled lattice vector and smaller figures while keeping all projections.
- The 64-dimensional arithmetic Asian call test uses the geometric call as a control variate. It checks that the sample variance falls and retains the original price tolerance.
- `unittests.yml` is tiered: `tests` installs the full `test` extra (needing Python `3.10`+ via `pytest >= 9.0.3` and `parsl >= 2026.01.05`), `core-tests` verifies the built no-extra wheel before installing the slim `test_core` extra, and `prerelease-tests` looks ahead to the next interpreter. Test modules self-skip through `pytest.importorskip` when an optional stack is missing.
- The pre-release tier is informational and never gates a merge. Promote a version out of it into the `tests` matrix once the job passes; `Programming Language :: Python :: 3.15` is deliberately **not** in `pyproject.toml` classifiers until then.
- UMBridge doctests run only on Linux full sweeps with Docker available.
- MPMC steps in `alltests.yml` are **not** OS-gated: they run on every OS the matrix selects. See [MPMC Coverage by OS](#mpmc-coverage-by-os).
- `workflow_dispatch` means manually triggered workflow.

## Verify coverage

The **All Tests** summary shows unit coverage for the tested commit and links to Codecov. For PRs, GitHub tests the temporary merge commit and Codecov uses the PR head. For pushes to `develop` or `master`, both should match the pushed commit.

Under **Artifacts**, select the OS, Python version and attempt. Compare `totals.percent_covered` for the same workflow and environment. Unit Tests saves `unit-coverage-*` per job. All Tests saves `unit/coverage.json` and doctest reports in `all-coverage-*`. Only Windows full sweeps add `booktests/coverage.json`.

Each successful All Tests job uploads once to Codecov. Missing required reports fail the job. Upload failures warn and preserve the artifacts. For stale badges or missing commits, check the upload log. For `Repository not found`, ask a maintainer to check Codecov access to `QMCSoftware/qmcpy` and the `CODECOV_TOKEN` configuration.

## Simulate workflows locally

On macOS or Linux, run `make simulate_ci` from a trusted checkout. The tests read
`alltests.yml` and `unittests.yml`, check the job conditions and run selected
Bash and PowerShell steps in temporary directories. They use mock GitHub
responses and package managers. No GitHub token, Docker or TeX installation is needed.

| Command | What it checks |
|---|---|
| `make simulate_ci_scope` | Runner selection for pushes, pull requests and manual runs, including duplicate pushes and failed PR lookups |
| `make simulate_ci_coverage` | Report selection, missing reports and unit coverage on all three OSes, offline |
| `make simulate_ci_linux` | Linux TeX packages and disk cleanup below 20 GiB |
| `make simulate_ci_macos` | BasicTeX installation, recovery on retry and failure after three attempts |
| `make simulate_ci_windows` | MiKTeX cache reuse, repairs, retries, error messages and exit codes |
| `make lint_ci` | Separate syntax and expression checks for both workflows with `actionlint` |

The simulations use PyYAML (included in `test_core`). The scope check also
needs `jq` and the Windows check needs PowerShell 7 (`pwsh`). Use
`make simulate_ci_windows PWSH=/path/to/pwsh` for a custom installation.
The Python 3.9 core job on Ubuntu 24.04 runs `make simulate_ci_scope simulate_ci_coverage simulate_ci_linux`
to check the matrices, coverage reports and cache conditions. The other simulations are opt-in.
Use `make unittests` for real tests on your machine. GitHub-hosted runs
remain necessary to verify native installations, test results and timing on each OS.

## MPMC Coverage by OS

MPMC needs a platform-specific `pyg_lib` wheel that PyPI does not carry, installed separately by `qmcpy-install-mpmc`. Only `alltests.yml` does that, and its MPMC steps carry no `if: runner.os` condition, so they run on every OS the matrix selects.

| Workflow / trigger | Python | Ubuntu | macOS | Windows |
|---|---|---|---|---|
| `alltests.yml`, full sweep | `3.13` | Run | Run | Run |
| `alltests.yml`, feature-branch `push` | `3.13` | Run | Not in matrix | Not in matrix |
| `unittests.yml` (`tests`) | `3.10`, `3.11`, `3.12`, `3.14` | Skipped | Skipped | Skipped |
| `unittests.yml` (`core-tests`) | `3.9` | Skipped | Skipped | Skipped |

"Run" covers both the MPMC doctests (`make doctests_mpmc`) and the MPMC unit tests in `test/test_dd_mpmc.py`. `unittests.yml` never calls `qmcpy-install-mpmc`, so those tests skip there via `pytest.importorskip("pyg_lib")` and its jobs pass without exercising MPMC — treat `alltests.yml` as the only source of MPMC signal. See [mpmc-compatibility.md](mpmc-compatibility.md) for the version-support policy behind this split.

## Related Docs

- [tests.md](tests.md): local Makefile targets and coverage commands.
- [booktests.md](booktests.md): notebook-test mechanics and developer commands.

When workflow files `.github/workflows/*.yml` change, update this page together with `mkdocs.yml`, `README.md`, and [tests.md](tests.md) if applicable.
