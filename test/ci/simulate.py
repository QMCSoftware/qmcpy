"""Opt-in tests of the checked-out workflow scripts with local stand-ins."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
ALL = yaml.safe_load((WORKFLOWS / "alltests.yml").read_bytes())["jobs"]
UNIT = yaml.safe_load((WORKFLOWS / "unittests.yml").read_bytes())["jobs"]
RUNNERS = {"Linux": "ubuntu-latest", "macOS": "macos-latest", "Windows": "windows-latest"}


def step(job, name):
    """Look up a named step in the workflow under test."""
    return {s["name"]: s for s in job["steps"] if "name" in s}[name]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        # Keep real installers, sudo, gh and credentials out of the subprocesses.
        self.env = dict(HOME=tmp.name, PATH=tmp.name, GITHUB_OUTPUT=str(self.work / "out"))
        for tool in ("awk", "grep"):
            (self.work / tool).symlink_to(shutil.which(tool))

    def _run(self, *command, status=0, **env):
        result = subprocess.run(
            command, cwd=self.work, env={**self.env, **env}, timeout=20,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        self.assertEqual(result.returncode, status, result.stdout)
        return result.stdout

    def _bash(self, script, **kwargs):
        return self._run("/bin/bash", "-eo", "pipefail", "-c", script, **kwargs)

    def test_scope(self):
        """All Tests selects a full sweep, Linux only, or a covered push."""
        jq = shutil.which("jq")
        self.assertTrue(jq, "Install jq to simulate GitHub PR lookup.")
        (self.work / "jq").symlink_to(jq)
        self.assertFalse(ALL["tests"]["strategy"]["fail-fast"])
        self.assertFalse(UNIT["tests"]["strategy"]["fail-fast"])
        self.assertEqual(ALL["tests"]["if"], "needs.select-matrix.outputs.os-matrix != ''")
        self.assertEqual(ALL["tests"]["strategy"]["matrix"]["python-version"], ["3.13"])
        self.assertEqual(UNIT["core-tests"]["strategy"]["matrix"]["python-version"], ["3.9"])
        self.assertEqual(UNIT["prerelease-tests"]["runs-on"], RUNNERS["Linux"])
        self.assertTrue(UNIT["prerelease-tests"]["continue-on-error"])
        for name, job in UNIT.items():
            target = "unittests" if name == "tests" else "unittests_core"
            calls = [s["run"].split()[1] for s in job["steps"] if s.get("run", "").startswith("make unittests")]
            self.assertEqual(calls, [target], name)
        # Apply the workflow's own jq filter to a synthetic GitHub response.
        code = r'''
gh() {
  [[ "$1 $2 $3 $4 $5 $6" == "pr list --repo QMCSoftware/qmcpy --head $REF_NAME" ]] || return 2
  [[ "$PRS" != error ]] || return 1
  jq -r "${10}" <<< "$PRS"
}
''' + ALL["select-matrix"]["steps"][0]["run"]
        sha = "7" * 40
        pr = dict(headRefOid=sha, baseRefName="develop", isCrossRepository=False, mergeable="MERGEABLE")
        cases = [
            ("push", "ci_choi", [pr], "skip"),
            ("push", "topic", [dict(pr, baseRefName="master")], "skip"),
            ("push", "ci_choi", [], "linux"),
            ("push", "topic", [], "linux"),
            ("push", "ci_choi", None, "linux"),
            ("push", "develop", [dict(pr, baseRefName="master")], "full"),
            ("push", "master", [pr], "full"),
            ("push", "v2.5", [pr], "linux"),
            ("pull_request", "develop", [pr], "full"),
            ("pull_request", "master", [pr], "full"),
            ("workflow_dispatch", "topic", [pr], "full"),
        ]
        for change in (dict(headRefOid="6" * 40), dict(mergeable="CONFLICTING"), dict(mergeable="UNKNOWN"),
                       dict(isCrossRepository=True), dict(baseRefName="other")):
            cases.append(("push", "topic", [dict(pr, **change)], "linux"))
        output = self.work / "out"
        for event, ref, prs, expected in cases:
            with self.subTest(event=event, ref=ref, prs=prs):
                output.write_text("")
                is_pr = event == "pull_request"
                log = self._bash(
                    code, EVENT_NAME=event, GITHUB_REPOSITORY="QMCSoftware/qmcpy", GITHUB_SHA=sha,
                    REF_NAME="667/merge" if is_pr else ref, BASE_REF=ref if is_pr else "",
                    GITHUB_REF_TYPE="tag" if ref == "v2.5" else "branch",
                    PRS="error" if prs is None else json.dumps(prs),
                )
                values = dict(line.split("=", 1) for line in output.read_text().splitlines())
                if expected == "skip":
                    self.assertIn("covered", log)
                    self.assertFalse(values)
                else:
                    full = expected == "full"
                    self.assertCountEqual(json.loads(values["os-matrix"]), RUNNERS.values() if full else ["ubuntu-latest"])
                    self.assertEqual(json.loads(values["run-booktests"]), full)

    def test_coverage(self):
        """Archive reports and upload each once, with unit coverage shown separately."""
        _, master, develop = (ROOT / "README.md").read_text(encoding="utf-8").split("<br>", 2)
        labels = "https://raw.githubusercontent.com/QMCSoftware/qmcpy/1b2b77e7ec88238029eaa0eb927976ab1af56cc3/docs/assets"
        for branch, row in (("master", master), ("develop", develop)):
            tree = f"https://github.com/QMCSoftware/qmcpy/tree/{branch}"
            self.assertIn(f'href="{tree}"><img src="{labels}/branch-{branch}.svg"', row)
            badge = f"https://codecov.io/gh/QMCSoftware/qmcpy/branch/{branch}/graph/badge.svg"
            self.assertIn(f'href="https://app.codecov.io/github/QMCSoftware/qmcpy/tree/{branch}"><img src="{badge}"', row)
            pylint = f"https://raw.githubusercontent.com/QMCSoftware/qmcpy/{branch}/docs/assets/pep8-badge.svg"
            runs = f"https://github.com/QMCSoftware/qmcpy/actions/workflows/pep8.yml?query=branch%3A{branch}+event%3Apush"
            self.assertIn(f'href="{runs}"><img src="{pylint}"', row)

        job = ALL["tests"]
        linux_floor = "${{ runner.os == 'Linux' && matrix.python-version == '3.13' && '80' || '0' }}"
        for matrix in [job, *UNIT.values()]:
            health = step(matrix, "Check unit coverage and pass rate")
            self.assertEqual(health["run"].split()[:2], ["make", "check_test_health"])
            self.assertIn("!cancelled()", health["if"])
            self.assertEqual(health.get("env", {}).get("QMCPY_MIN_UNIT_COVERAGE"), linux_floor if matrix is job else None)
            (save,) = [s for s in matrix["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")]
            folder = "**" if matrix is job else "unit"
            self.assertEqual(save["with"]["path"], f"artifacts/coverage/{folder}/coverage.json")
        (upload,) = [s for s in job["steps"] if s.get("uses", "").startswith("codecov/")]
        inputs = upload["with"]
        self.assertTrue(upload["continue-on-error"] and inputs["disable_search"] and inputs["fail_ci_if_error"])
        self.assertEqual(inputs["files"], "${{ steps.coverage.outputs.files }}")
        self.assertEqual(inputs["slug"], "${{ github.repository }}")
        self.assertIn("--no-cov", step(job, "Run booktests (pytest, Windows)")["run"])

        command = (sys.executable, "-c", step(job, "Collect coverage reports")["run"])
        summary = self.work / "summary"
        env = dict(GITHUB_STEP_SUMMARY=str(summary), GITHUB_SHA="7" * 40, RUN_BOOKTESTS="true",
                   REPORT_SHA="6" * 40, GITHUB_REPOSITORY="QMCSoftware/qmcpy")
        base = ["unit"] + ["doctests/" + s for s in "minimal mpmc torch gpytorch botorch pymc".split()]
        extra = {"macOS": [], "Linux": ["doctests/umbridge"], "Windows": []}
        (self.work / "coverage.json").write_text("{}")  # Ignore unrelated reports.
        for runner, optional in extra.items():
            files = [f"artifacts/coverage/{s}/coverage.json" for s in base + optional]
            for name in files:
                path = self.work / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"totals": {"percent_covered": 82 if name == files[0] else 37}}))
            output = self.work / runner
            self._run(*command, RUNNER_OS=runner, GITHUB_OUTPUT=str(output), **env)
            self.assertEqual(output.read_text().strip(), "files=" + ",".join(files), runner)
            if optional:
                (self.work / files[-1]).unlink()
        for value in ("82.00%", env["GITHUB_SHA"], "QMCSoftware/qmcpy/commit/" + env["REPORT_SHA"]):
            self.assertEqual(summary.read_text().count(value), len(extra))
        for runner, missing in (("Windows", "doctests/pymc"), ("Linux", "unit")):
            name = f"artifacts/coverage/{missing}/coverage.json"
            (self.work / name).unlink(missing_ok=True)
            self.assertIn(name, self._run(*command, RUNNER_OS=runner, status=1, **env))

    def _runner(self, os_name, versions):
        """Check unit coverage, cache guards and notebook selection for one OS."""
        runner = RUNNERS[os_name]
        matrix = UNIT["tests"]["strategy"]["matrix"]["include"]
        self.assertCountEqual([m["python-version"] for m in matrix if m["os"] == runner], versions)
        core_runner = "ubuntu-24.04" if os_name == "Linux" else runner
        self.assertEqual(UNIT["core-tests"]["strategy"]["matrix"]["os"].count(core_runner), 1)
        guard = f"runner.os == '{os_name}'"
        setup = next(s for s in UNIT["tests"]["steps"] if s.get("id") == "python")
        self.assertEqual(setup["with"]["cache"], "pip")
        self.assertEqual(step(ALL["tests"], "Cache wheel files")["id"], "wheels")
        for workflow, name, cache in (
            (UNIT, "Build wheels on cache miss", "python"),
            (ALL, "Build and cache wheels", "wheels"),
        ):
            build = step(workflow["tests"], f"{name} ({os_name})")
            self.assertEqual(build["if"], guard + f" && steps.{cache}.outputs.cache-hit != 'true'")
            install = step(workflow["tests"], f"Install Python dependencies ({os_name})")
            self.assertEqual(install["if"], guard)
            self.assertIn("pip install --find-links ./.wheels", install["run"])
        windows = os_name == "Windows"
        book = step(ALL["tests"], "Run booktests (pytest, Windows)" if windows else "Run booktests (Parsl, Unix)")
        condition = "runner.os == 'Windows'" if windows else "runner.os != 'Windows'"
        platform = "Windows" if windows else "Unix"
        wheel = step(UNIT["core-tests"], f"Build and test the user wheel ({platform})")
        self.assertEqual(wheel["if"], condition)
        self.assertIn("python -m build --wheel", wheel["run"])
        self.assertEqual(book["if"], condition + " && env.RUN_BOOKTESTS == 'true'")
        self.assertIn("booktests_parallel_pytest" if windows else "booktests_parallel_no_docker", book["run"])
        tex = step(ALL["tests"], f"Install minimal LaTeX ({os_name})")
        self.assertEqual(tex["if"], guard + " && env.RUN_BOOKTESTS == 'true'")
        return tex["run"]

    def test_linux(self):
        """Linux installs TeX and frees disk space only below 20 GiB."""
        tex = self._runner("Linux", ["3.12"])
        mock = 'sudo() { echo "$*"; }\n'
        self.assertIn("cm-super", self._bash(mock + tex))
        mock += 'conda() { :; }\npip() { :; }\n'
        mock += 'df() { echo header; echo "disk 0 0 $((GIB * 1024 * 1024))"; }\n'
        for cleanup in (
            step(UNIT["tests"], "Free space for Linux dependencies if less than 20 GiB is available"),
            step(ALL["tests"], "Free space (Linux)"),
        ):
            for gib in (19, 20, 21):
                with self.subTest(step=cleanup["name"], gib=gib):
                    log = self._bash(mock + cleanup["run"], GIB=str(gib))
                    self.assertEqual("apt-get clean" in log, gib < 20)

    def test_macos(self):
        """macOS succeeds, recovers on retry, or stops after three attempts."""
        tex = self._runner("macOS", ["3.11", "3.14"])
        mock = '''
brew() { echo "$*"; ((++brew_calls > failures)); }
sudo() { echo "$*"; }
sleep() { :; }
'''
        for failures in (0, 1, 3):
            with self.subTest(failures=failures):
                log = self._bash(mock + tex.replace("/usr/libexec/path_helper", ":"),
                                 failures=str(failures), status=int(failures == 3))
                self.assertEqual(log.splitlines().count("install --cask basictex"), min(failures + 1, 3))
                self.assertEqual("tlmgr install" in log, failures < 3)

    def test_windows(self):
        """Windows repairs MiKTeX caches and reports retry failures clearly."""
        tex = self._runner("Windows", ["3.10"])
        cache = step(ALL["tests"], "Cache MiKTeX (Windows)")["with"]
        self.assertNotIn("hashFiles", cache["key"])
        self.assertEqual(cache["key"], cache["restore-keys"].strip() + "${{ runner.arch }}")
        path = os.environ["PATH"] + os.pathsep + str(ROOT / ".cache/pwsh")
        pwsh = shutil.which(os.environ.get("PWSH", "pwsh"), path=path)
        self.assertTrue(pwsh, "Install PowerShell 7 or set PWSH to its executable.")
        code = Path(__file__).with_name("miktex.ps1").read_text() + "\n" + tex
        cases = [("cached", "", 0), ("fresh", "", 1), ("recover", "", 2),
                 ("timeout", "", 3), ("other", "", 3)]
        for file in ("data", "latex.exe", "kpsewhich.exe", "miktex.exe", "initexmf.exe"):
            cases.extend([("cached", file, 1), ("broken", file, 1)])
        repairs = {"type1ec.sty": "cm-super", "tex.pro": "dvips", "dvips.exe": "miktex-dvips-bin-x64-2.9",
                   "underscore.sty": "underscore"}
        cases.extend(("cached", file, 0) for file in repairs)
        for case, omit, attempts in cases:
            with self.subTest(case=case, omit=omit):
                script = Path(tempfile.mkdtemp(dir=self.work)) / "install.ps1"
                script.write_text(code)
                log = self._run(Path(pwsh).resolve(), "-NoProfile", "-NonInteractive",
                                "-File", script, CASE=case, OMIT=omit, BROKEN=omit if case == "broken" else "",
                                status=int(case in ("timeout", "other", "broken")))
                self.assertEqual(log.count("Mock MiKTeX install"), attempts, log)
                waits = [int(line.split()[-1]) for line in log.splitlines() if line.startswith("Mock sleep ")]
                self.assertEqual(waits, [20 * 2**i for i in range(attempts - 1)])
                if case == "broken":
                    self.assertIn("Incomplete MiKTeX installation", log)
                elif case in ("timeout", "other"):
                    reason = "MiKTeX download timed out" if case == "timeout" else "Exit code 5"
                    self.assertIn("::error title=Windows LaTeX setup::Install MiKTeX via Chocolatey "
                                  f"failed after 3 attempts. {reason}", log)
                    self.assertNotIn("$MaxAttempts", log)
                else:
                    self.assertIn("Required MiKTeX files and commands verified.", log)
                    self.assertEqual(log.count("Mock refresh"), int(bool(omit or attempts)))
                    if attempts == 0:
                        env = script.with_name("env").read_text()
                        self.assertIn(r"MIKTEX_COMMONINSTALL=C:\Program Files\MiKTeX", env)
                        self.assertIn(r"MIKTEX_COMMONDATA=C:\ProgramData\MiKTeX", env)
                        self.assertIn(r"MIKTEX_COMMONCONFIG=C:\ProgramData\MiKTeX", env)
                    if omit in repairs:
                        self.assertIn("Mock repair " + repairs[omit], log)


if __name__ == "__main__":
    unittest.main()
