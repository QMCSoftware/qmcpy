"""Check the public QMCPy push runs for an exact release candidate. Read only."""

import argparse
import json
import re
from urllib.request import urlopen


def get(path):
    """Read public GitHub metadata without using release credentials."""
    with urlopen(f"https://api.github.com/repos/QMCSoftware/qmcpy/{path}", timeout=20) as response:
        return json.load(response)


def passed_jobs(workflow, branch, sha):
    """Check the latest push attempt, including jobs hidden by a green workflow."""
    query = f"branch={branch}&event=push&head_sha={sha}&per_page=1"
    runs = get(f"actions/workflows/{workflow}.yml/runs?{query}")["workflow_runs"]
    if not runs:
        raise ValueError(f"No {workflow} push run for {branch} at {sha}")
    run = runs[0]
    print(run["html_url"])
    if (run["head_branch"], run["head_sha"], run["event"]) != (branch, sha, "push"):
        raise ValueError("Run does not match the candidate push.")
    if run["conclusion"] != "success":
        raise ValueError(f"{workflow} is {run['conclusion'] or run['status']}")
    path = f"actions/runs/{run['id']}"
    jobs = get(f"{path}/jobs?per_page=100")["jobs"]
    for job in jobs:
        if job["conclusion"] != "success" and not job["name"].endswith(", pre-release)"):
            status = job["conclusion"] or job["status"]
            if "${{ matrix." in job["name"]:
                raise ValueError(f"{workflow} matrix is {status}")
            raise ValueError(f"{job['name']} is {status}")
    names = {job["name"] for job in jobs}
    if workflow == "alltests" and "Notebook and reference quality gates" not in names:
        raise ValueError("Missing notebook and reference quality gates")
    suites = ("Unit Tests", "Core Unit Tests") if workflow == "unittests" else ("All Tests",)
    for suite in suites:
        for os in ("ubuntu", "macos", "windows"):
            # The standard unit matrix tests two Python versions on macOS.
            count = 2 if (suite, os) == ("Unit Tests", "macos") else 1
            if sum(name.startswith(f"{suite} on {os}-") for name in names) < count:
                raise ValueError(f"Missing {suite} on {os}")
    return path, jobs


def check(branch, sha):
    """Require successful branch runs and a current Linux unit report."""
    if branch not in ("develop", "master") or not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Use develop or master and the full candidate commit SHA.")
    passed_jobs("unittests", branch, sha)
    path, jobs = passed_jobs("alltests", branch, sha)

    # A partial rerun can leave a successful Linux job from an earlier attempt.
    linux = next(j for j in jobs if j["name"].startswith("All Tests on ubuntu-"))
    version = re.search(r"\(Python ([0-9.]+)\)", linux["name"])
    if not version:
        raise ValueError("Cannot identify Python version for Linux coverage.")
    name = f"all-coverage-Linux-py{version[1]}-{linux['run_attempt']}"
    reports = get(f"{path}/artifacts?name={name}")["artifacts"]
    if not any(a["name"] == name and not a["expired"] and a["size_in_bytes"] > 0
               and a["workflow_run"]["head_sha"] == sha for a in reports):
        raise ValueError(f"Missing, stale or expired coverage artifact {name} for {sha}")
    if get(f"git/ref/heads/{branch}")["object"]["sha"] != sha:
        raise ValueError(f"{branch} has moved. Verify the new candidate.")
    print(f"CI passed for {branch} at {sha}. Review {name} and the release checklist.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("develop", "master"))
    parser.add_argument("sha", help="Full commit SHA recorded in the release issue")
    args = parser.parse_args()
    try:
        check(args.branch, args.sha)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Release CI check stopped. {error}") from error
