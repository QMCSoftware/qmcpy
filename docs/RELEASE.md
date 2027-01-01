# QMCPy Release Documentation

The following is a guide for those in charge of making new releases of QMCPy.

## Setup

In order to publish a release, you will need to have an account on the two websites:

- https://pypi.org
- https://test.pypi.org

Notes:

- These accounts will be different from each other. PyPI is the standard Python package index where users can `pip install qmcpy` from. TestPyPI is a separate package index meant for developers to test their release before publishing on the actual PyPI. In order to release `qmcpy`, you will need to contact Aleksei to request access to the actual `qmcpy` project on both websites.
- When setting up your PyPI account, please have another team member invite you as a collaborator. However, you will need to have two factor authentication (2FA) setup for your account before you can be added. We will not go over the steps on setting up 2FA as that depends on the vendor and method (mobile app or security key) you choose. Please research on the setup procedure for the 2FA vendor and method you pick. Some common 2FA authenticators you can install on your smartphone include Google Authenticator and Microsoft Authenticator.

Please setup and save your PyPI and TestPyPI API keys (do not commit to a public git repo). They should look something like the following 

```
[pypi]
  username = __token__
  password = ...

[testpypi]
  username = __token__
  password = ...
```


## Prepare the candidate

The release lead must announce the release date and freeze time in the release issue. **Freeze all merges into `develop` two or three working days before release.** For a Thursday release with no intervening holidays, start the freeze on Monday or Tuesday.

**Before any merge into `develop` or `master`, every required job in Unit Tests and All Tests must pass on the latest PR revision.** A repository administrator must [require these checks](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/managing-a-branch-protection-rule) on both branches. Wait for queued jobs, including macOS. Retry cancellations and investigate failed or skipped jobs. The Python prerelease job is informational.

Choose a [version](https://packaging.python.org/en/latest/discussions/versioning/) unused on both indexes and set `__version__` in `qmcpy/__init__.py`. Merge the version and [citation updates](#citations-and-zenodo-metadata) into `develop` by pull request before the freeze.

## Citations and Zenodo Metadata

To preview the latest tag before approval, run `python scripts/make_qmcpy_bib.py --refresh --out preview.bib` from the repository root. Add `--release HEAD --tag v2.5` to preview the untagged candidate. [Other preview commands](citing.md#regenerating-the-entries)

In the release issue, link the agreed thresholds and name the approvers for non-commit credit. Include approved acknowledgments in the release notes. In the software decision below, use `add` for additional citation authors and `contributors` for contributor-only credit. [Community credit guidelines](https://qmcsoftware.org/qmcpy/community/#credit-for-non-commit-contributions)

Complete these steps on `develop` before building the final TestPyPI candidate. PyPI displays the JOSS citation from `README.md`. Zenodo reads `.zenodo.json` from the tagged commit when the GitHub release is published, so the file must be committed before the tag. [Citing QMCPy](citing.md) explains who is listed and how.

1. Substitute the planned release tag for `v2.5` in the examples. Run the command from the repository root with full history and tags (`git fetch --unshallow --tags` in a shallow clone).

    ```bash
    make qmcpy_bib BIB_ARGS="--release HEAD --tag v2.5 --zenodo-json .zenodo.json"
    ```

    The first run writes nothing. It prints a record to approve: the decisions, the candidate commit, and the creators computed from its history.
2. In a pull request to `develop`, add this record under `decisions.software` in `scripts/qmcpy_people.json` and complete the credit rules for the documentation, blog, and website. For each product, the maintainers listed under `approvers` sign off in `approved_by`.
3. After that pull request is merged, run the same command again. It writes `.zenodo.json`, updates `cite_qmcpy.bib`, and keeps the JOSS entry in `README.md` in sync. Check the changes with `git diff`.
4. Commit any changes to these three files in a pull request into `develop`. Changes since the approved commit outside these files and `scripts/qmcpy_people.json` require fresh approval, even if later reverted.
5. At the [release decision](#release-decision), use a merge commit to preserve the approved commit in the release history.

## Sanity Checks

At the freeze, disable auto-merge on open PRs targeting `develop`. Immediately open the release PR from `develop` to `master` so CI runs while you verify the `develop` push. Link the PR and record the candidate’s full SHA in the release issue.

If a release fix changes the candidate, restart the freeze, record the new SHA and repeat the checks. Postpone the release if fewer than two working days remain.

Use the same Bash shell throughout. Stop if the checkout has local changes or any check fails.

```bash
git switch develop
git pull --ff-only
git status --short
CANDIDATE=$(git rev-parse HEAD)
echo "$CANDIDATE"
python scripts/check_release_ci.py develop "$CANDIDATE"
python -m pip install -e .
make doctests_no_docker
VERSION=$(python -c 'import qmcpy; print(qmcpy.__version__)')
```

Review the [coverage reports](ci-testing.md#verify-coverage) and investigate any [unit test alerts](ci-testing.md#unit-test-alerts) in the job summaries. Run `make check_links` in a separate checkout of the candidate and inspect the rendered documentation there, since the build regenerates files.

## TestPyPI release

Only the release lead should upload packages. Use [PDM](https://pdm-project.org/latest/usage/publish/) to build and upload the final candidate to TestPyPI. Use `__token__` as the username and the API token for the selected index as the password if prompted. Save the distribution hashes in the release issue. Keep the same `dist/` directory for PyPI.

```bash
pdm publish --repository testpypi
python -m pip hash dist/*
```

Smoke-test the exact TestPyPI wheel in a fresh environment outside the source tree. Download the wheel from TestPyPI alone so a PyPI copy cannot satisfy the test. Install its dependencies from the usual index.

```bash
conda create -y --name tmp python=3.13
conda activate tmp
pushd "$(mktemp -d)"
python -m pip download --no-deps --only-binary=:all: --index-url https://test.pypi.org/simple/ "qmcpy==$VERSION"
python -m pip hash qmcpy-*.whl
```

Compare the wheel hash with the recorded hash before installing. If the candidate changes, prepare a fresh version and repeat the checks.

```bash
python -m pip install qmcpy-*.whl
python - <<'PY'
import numpy as np
import qmcpy as qp

print(qp.__version__)
print(qp.DigitalNetB2(3, seed=7)(8).shape)
print(qp.DigitalNetB2(3, seed=7, replications=2)(8).shape)
qp.KernelShiftInvar(2)(np.ones((3, 1, 2)), np.ones((1, 4, 2)))
PY
```

Expect the candidate version and shapes `(8, 3)` and `(2, 8, 3)`. Repeat the kernel and transform checks with PyTorch installed.

```bash
python -m pip install torch
python - <<'PY'
import qmcpy as qp
import torch

qp.fwht_torch(torch.ones(8))
qp.KernelShiftInvar(2, torchify=True)(torch.ones(3, 1, 2), torch.ones(1, 4, 2))
PY
popd
conda deactivate
```

## Release decision

Record each item in the release issue. Exceptions require documented Executive Committee approval. All required CI jobs must still pass.

For a [coverage exception](ci-testing.md#verify-coverage), record the reason and approved minimum for this release. In a reviewed PR to `develop`, set `QMCPY_MIN_UNIT_COVERAGE` in `.github/workflows/alltests.yml` to that minimum and update `linux_floor` in `test/ci/simulate.py` to match. Restart the freeze and repeat the [candidate checks](#sanity-checks). Restore 80% by PR before routine merges resume.

- [ ] Two human reviewers approved the final candidate. Unit Tests and All Tests passed on the latest release PR revision and on `develop`. Link the approvals and runs.
- [ ] Record the TestPyPI version, hashes and clean-environment smoke-test result.
- [ ] After both checks above pass, a maintainer merges the candidate into `master` with a merge commit. Keep `develop` frozen while the release lead verifies the source tree and both push workflows below.

```bash
git fetch origin master
RELEASE=$(git rev-parse origin/master)
echo "$RELEASE"
git merge-base --is-ancestor "$CANDIDATE" "$RELEASE"
git diff --exit-code "$CANDIDATE" "$RELEASE" --
python scripts/check_release_ci.py master "$RELEASE"
python -m pip hash dist/*
```

- [ ] Verify that Linux unit coverage meets the 80% minimum or the approved temporary minimum on both `develop` and `master`. Link each SHA to both runs and its report.
- [ ] Compare the complete list of distribution filenames and hashes with TestPyPI.
- [ ] The release lead lifts the `develop` freeze only after all checks above pass.

The script checks CI metadata. The release lead verifies the approvals, artifact contents and smoke test. A badge alone cannot establish release readiness.

## PyPI Release

After completing the checklist, publish the verified files [without rebuilding](https://pdm-project.org/latest/reference/cli/#publish).

```bash
git merge-base --is-ancestor "$CANDIDATE" "$RELEASE" &&
    git diff --exit-code "$CANDIDATE" "$RELEASE" -- &&
    python scripts/check_release_ci.py master "$RELEASE" &&
    pdm publish --no-build
```

Verify the published version and file hashes on PyPI.

## GitHub Release

On the [releases page](https://github.com/QMCSoftware/qmcpy/releases), tag the verified merge SHA, generate release notes and publish the release. After Zenodo archives it, verify the creators and contributors. Run `make qmcpy_bib BIB_ARGS=--refresh` to pick up the deposit and review any citation changes in a PR to `develop`.

## Cleanup 

Delete the `tmp` environment with 

```bash 
conda env remove --name tmp 
```

## Advertising QMCPy

Please share the QMCPy release with team members and the greater community if possible. In the past we have posted both the PyPI and GitHub release links to the group on Slack.  


## Additional Post-Release Tasks

- Update this document if necessary.
- Draft an announcement in `docs/release` for NA Digest, `qmcpy.org`, etc.  Add it to `mkdocs.yml` for team to review.
- Coordinate branch cleanup and communicate to contributors.
- Review Release Issue; close or reassign sub‑issues to a future release as appropriate.
- If critical issues appear, prepare and publish a patch release (e.g., vX.Y.1).

