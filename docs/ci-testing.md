# CI/CD Testing

This page summarizes QMCPy's current GitHub Actions CI layout.

## Reading the README badges

The README shows Unit Tests and All Tests for pushes to `master` and `develop`. Each [badge URL](https://docs.github.com/en/actions/how-tos/monitor-workflows/add-a-status-badge) selects a branch and event, for example `?branch=master&event=push`. The Docs badge tracks [`master`](https://github.com/QMCSoftware/qmcpy/actions/workflows/docs.yml?query=branch%3Amaster). Viewing the README on a feature branch leaves these selections unchanged.

For a specific change, open the pull request’s **Checks** tab or filter [Actions](https://github.com/QMCSoftware/qmcpy/actions) by branch.

[Codecov](https://app.codecov.io/github/QMCSoftware/qmcpy) combines coverage across test suites. Each branch’s badge may show [an older commit](https://github.com/QMCSoftware/qmcpy/issues/678). Click the badge to verify the commit. For releases, [verify the Linux unit report](#verify-coverage).

Each Pylint badge shows the branch’s last committed score out of 10. Click it to check the latest `make check_pep8` run.

## Workflows

| Workflow | Trigger | Runner / Python | Main work |
|---|---|---|---|
| `alltests.yml` | Feature-branch `push` | `ubuntu`, Python `3.13` | <ul><li>Non-Docker doctests</li><li>MPMC doctests and unit tests (Ubuntu only)</li><li>`unittests`</li><li>Coverage upload</li></ul> |
| `alltests.yml` | Push or PR into `develop` or `master`, or `workflow_dispatch` | `ubuntu`, `macos`, `windows`; Python `3.13` | <ul><li>Doctests</li><li>MPMC doctests and unit tests on all three OSes</li><li>`unittests`</li><li>Coverage upload</li><li>Booktests</li><li>Linux-only UMBridge doctests when Docker is available</li></ul> |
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
- Pushes to `develop` and `master` always run the full matrix, even when `develop` is the head of a release PR. Each branch needs coverage for its own commit.
- `concurrency` cancels superseded runs in both workflows; in `alltests.yml`, `push` and `pull_request` use separate groups so a PR does not inherit cancelled sibling checks from a same-SHA push.
- All Tests runs the Python `3.13` unit suite with MPMC on all three platforms. Unit Tests covers the other Python versions. For a manual `3.13` run, select All Tests.
- The full, core and pre-release Unit Tests jobs can run in parallel as runners become available. They use `actions/setup-python`. All Tests uses it on Windows and Conda on Unix.
- All Tests caches dependency wheels once. Full Unit Tests uses the pip cache from `actions/setup-python`. An exact cache hit skips the separate wheel build in either workflow. Installation and testing still run. The Python 3.9 core jobs always build and verify a fresh QMCPy wheel.
- Both workflows clean up Linux runner tools only when less than 20 GiB is free.
- Full sweeps run notebook tests with Parsl on Unix and three pytest workers on Windows. To repeat the Windows selection, run `make booktests_parallel_pytest PYTEST_XDIST="-n 3 --dist=worksteal" PYTEST="-m 'not slow' --durations=20 --no-cov"`.
- Notebook tests shorten the Brownian bridge, mixed distribution and qEI benchmarks in memory. The projection test uses the bundled lattice vector and smaller figures while keeping all projections.
- The 64-dimensional arithmetic Asian call test uses the geometric call as a control variate. It checks that the sample variance falls and retains the original price tolerance.
- `unittests.yml` is tiered: `tests` installs the full `test` extra (needing Python `3.10`+ via `pytest >= 9.0.3` and `parsl >= 2026.01.05`), `core-tests` verifies the built no-extra wheel before installing the slim `test_core` extra, and `prerelease-tests` looks ahead to the next interpreter. Test modules self-skip through `pytest.importorskip` when an optional stack is missing.
- The pre-release tier is informational and never gates a merge. Promote a version out of it into the `tests` matrix once the job passes; `Programming Language :: Python :: 3.15` is deliberately **not** in `pyproject.toml` classifiers until then.
- UMBridge doctests run only on Linux full sweeps with Docker available.
- MPMC fallback tests run on every OS selected by `alltests.yml`. Ubuntu also requires the compiled graph tests to pass. See [MPMC Coverage by OS](#mpmc-coverage-by-os).
- `workflow_dispatch` means manually triggered workflow.

## Verify coverage

For `develop` and release candidates, the Test Lead requires **at least 80% unit-test line coverage** in the Linux Python 3.13 **All Tests** job. Use the unrounded `totals.percent_covered` in `unit/coverage.json`. Report compatibility and combined Codecov results separately. [Exceptions require Executive Committee approval](RELEASE.md#release-decision).

The **All Tests** summary shows unit coverage for the tested commit and links to Codecov. For PRs, GitHub tests the temporary merge commit and Codecov uses the PR head. For pushes to `develop` or `master`, both should match the pushed commit.

Under **Artifacts**, select the OS, Python version and attempt. Compare `totals.percent_covered` for the same workflow and environment. Unit Tests saves `unit-coverage-*` per job. All Tests saves `unit/coverage.json` and doctest reports in `all-coverage-*`. The Windows notebook step uses `--no-cov` because Jupyter kernels run in separate processes. Notebook failures still fail the job.

Compare paths under `files` in the unit report with `git ls-files` from the repository root. In a checkout named `qmcpy`, the local path `qmcpy/qmcpy/__init__.py` appears as `qmcpy/__init__.py` in both.

Each successful All Tests job uploads once to Codecov. Missing required reports fail the job. Upload failures warn and preserve the artifacts. For stale badges or missing commits, check the upload log. For `Repository not found`, ask a maintainer to check Codecov access to `QMCSoftware/qmcpy` and the `CODECOV_TOKEN` configuration.

### Unit test alerts

Both workflows check pytest’s unit coverage and JUnit reports before upload. A warning appears in the Actions log and job summary if coverage drops by **5 percentage points** or more, the passing count falls by **10%** or more, or fewer than **95%** of reported tests pass. The denominator includes skipped tests. The count check catches a smaller suite even when every collected test passes.

| Profile | QMCPy 2.5 unit suite | Coverage | Passed |
|---|---|---:|---:|
| `all` | [All Tests](https://github.com/QMCSoftware/qmcpy/actions/runs/50968389887) | 82% | 1,143 |
| `standard` | [Unit Tests](https://github.com/QMCSoftware/qmcpy/actions/runs/50968389875) | 77% | 1,108 |
| `core` | Core Unit Tests | 73% | 1,055 |

These baselines use the lowest results per suite across runners, with coverage rounded down. Check missing dependencies, skips, test discovery and uncovered lines before revising `BASELINES` in `scripts/check_test_health.py`. Warnings are advisory. Test failures, errors and missing or invalid reports fail the check.

Locally, run `make unittests && make check_test_health` for the full environment. Use `TEST_PROFILE=standard` on the check for the standard CI environment, or `make unittests_core && make check_test_health TEST_PROFILE=core` for core tests. Filtered runs can trigger spurious warnings.

### Check a release commit

Run `python scripts/check_release_ci.py develop <full-commit-SHA>` after the push, then repeat for `master` with its merge SHA. This read-only check queries public GitHub Actions metadata. It stops on missing, pending, cancelled, failed or skipped required jobs, a missing or expired Linux coverage artifact, a commit mismatch or an unavailable API. The Python prerelease job is informational.

Open the linked All Tests run and record the Linux unit percentage from the indicated artifact in the release issue. Codecov combines several suites and may still display an older commit. Verify its commit before reporting a percentage. Follow the [release checklist](RELEASE.md#release-decision) for approvals, the TestPyPI smoke test and publication.

## Simulate workflows locally

On macOS or Linux, run `make simulate_ci` from a trusted checkout. The tests read `alltests.yml` and `unittests.yml`, check the job conditions and run selected Bash and PowerShell steps in temporary directories. They use mock GitHub responses and package managers. No GitHub token, Docker or TeX installation is needed.

| Command | What it checks |
|---|---|
| `make simulate_ci_scope` | Runner selection for pushes, pull requests and manual runs, including duplicate pushes and failed PR lookups |
| `make simulate_ci_coverage` | Report selection, missing reports and unit coverage on all three OSes, offline |
| `make simulate_ci_linux` | Linux TeX packages and disk cleanup below 20 GiB |
| `make simulate_ci_macos` | BasicTeX installation, recovery on retry and failure after three attempts |
| `make simulate_ci_windows` | MiKTeX cache reuse, repairs, retries, error messages and exit codes |
| `make lint_ci` | Separate syntax and expression checks for both workflows with `actionlint` |

The simulations use PyYAML (included in `test_core`). The scope check also needs `jq` and the Windows check needs PowerShell 7 (`pwsh`). Use `make simulate_ci_windows PWSH=/path/to/pwsh` for a custom installation. The Python 3.9 core job on Ubuntu 24.04 runs `make simulate_ci_scope simulate_ci_coverage simulate_ci_linux` to check the matrices, coverage reports and cache conditions. The other simulations are opt-in. Use `make unittests` for real tests on your machine. GitHub-hosted runs remain necessary to verify native installations, test results and timing on each OS.

## MPMC Coverage by OS

MPMC requires PyTorch and PyTorch Geometric. `alltests.yml` runs `qmcpy-install-mpmc` on every selected runner to install the optional `pyg_lib` accelerator when available.

| Workflow / trigger | Python | Ubuntu | macOS | Windows |
|---|---|---|---|---|
| `alltests.yml`, full sweep | `3.13` | Run | Run | Run |
| `alltests.yml`, feature-branch `push` | `3.13` | Run | Not in matrix | Not in matrix |
| `unittests.yml` (`tests`) | `3.10`, `3.11`, `3.12`, `3.14` | Skipped | Skipped | Skipped |
| `unittests.yml` (`core-tests`) | `3.9` | Skipped | Skipped | Skipped |

"Run" covers MPMC doctests (`make doctests_mpmc`) and unit tests, including a forced-fallback radius graph with more than 32 neighbors per target. The targeted `test/test_dd_mpmc_radius_graph.py` run on Ubuntu sets `MPMC_REQUIRE_COMPILED=1`, which fails if the real compiled operator is unavailable. Elsewhere, only the real-operator check skips when the operator is unavailable. `unittests.yml` uses extras that omit the MPMC stack. See [MPMC compatibility](mpmc-compatibility.md) for the version-support policy.

## Related Docs

- [tests.md](tests.md): local Makefile targets and coverage commands.
- [booktests.md](booktests.md): notebook-test mechanics and developer commands.

When workflow files `.github/workflows/*.yml` change, update this page together with `mkdocs.yml`, `README.md`, and [tests.md](tests.md) if applicable.
