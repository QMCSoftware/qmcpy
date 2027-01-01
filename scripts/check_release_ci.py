"""Check the public QMCPy push runs for an exact release candidate. Read only."""

import argparse
from itertools import count
import json
import re
from urllib.request import urlopen

# Match the blocking push matrices in unittests.yml and alltests.yml.
ALL_PYTHON = "3.13"
ALL_JOBS = {os: f"All Tests on {os}-latest (Python {ALL_PYTHON})" for os in ("ubuntu", "macos", "windows")}
REQUIRED_JOBS = {
    "unittests": {
        "Unit Tests on macos-latest (Python 3.11)",
        "Unit Tests on macos-latest (Python 3.14)",
        "Unit Tests on ubuntu-latest (Python 3.12)",
        "Unit Tests on windows-latest (Python 3.10)",
        "Core Unit Tests on ubuntu-24.04 (Python 3.9)",
        "Core Unit Tests on macos-latest (Python 3.9)",
        "Core Unit Tests on windows-latest (Python 3.9)",
    },
    "alltests": {"Notebook and reference quality gates", *ALL_JOBS.values()},
}


def get(path):
    """Read public GitHub metadata without using release credentials."""
    with urlopen(f"https://api.github.com/repos/QMCSoftware/qmcpy/{path}", timeout=20) as response:
        return json.load(response)


def latest_jobs(path):
    """Keep each job's newest attempt, including jobs omitted from a partial rerun."""
    latest = {}
    for page in count(1):
        jobs = get(f"{path}/jobs?filter=all&per_page=100&page={page}")["jobs"]
        for job in jobs:
            name = job["name"]
            if name not in latest or job["run_attempt"] > latest[name]["run_attempt"]:
                latest[name] = job
        if len(jobs) < 100:
            return latest


def passed_jobs(workflow, branch, sha):
    """Check the latest push run, including jobs hidden by a green workflow."""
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
    jobs = latest_jobs(path)
    for job in jobs.values():
        if job["conclusion"] != "success" and not job["name"].endswith(", pre-release)"):
            status = job["conclusion"] or job["status"]
            if "${{ matrix." in job["name"]:
                raise ValueError(f"{workflow} matrix is {status}")
            raise ValueError(f"{job['name']} is {status}")
    missing = REQUIRED_JOBS[workflow] - jobs.keys()
    if missing:
        raise ValueError(f"Missing {', '.join(sorted(missing))}")
    return path, jobs


def check(branch, sha):
    """Require successful branch runs and a current Linux unit report."""
    if branch not in ("develop", "master") or not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Use develop or master and the full candidate commit SHA.")
    passed_jobs("unittests", branch, sha)
    path, jobs = passed_jobs("alltests", branch, sha)

    # A partial rerun can leave a successful Linux job from an earlier attempt.
    linux = jobs[ALL_JOBS["ubuntu"]]
    name = f"all-coverage-Linux-py{ALL_PYTHON}-{linux['run_attempt']}"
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
