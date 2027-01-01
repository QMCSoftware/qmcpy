"""Exercise release checks offline with GitHub Actions responses and test reports."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.check_release_ci import check
from scripts.check_test_health import check as check_health


class TestUnitHealth(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.summary = self.root / "summary"
        self.output = StringIO()

    def reports(self, coverage=82, tests=1200, skipped=0, failures=0, errors=0, subtests=0):
        totals = {"percent_covered": coverage, "num_statements": 100}
        (self.root / "coverage.json").write_text(json.dumps({"totals": totals}))
        (self.root / "junit.xml").write_text(
            f'<testsuites><testsuite tests="{tests + subtests}" skipped="{skipped}" '
            f'failures="{failures}" errors="{errors}">'
            + "<testcase/>" * tests + "</testsuite></testsuites>"
        )

    def verify(self, profile="all"):
        with patch.dict("os.environ", GITHUB_ACTIONS="true", GITHUB_STEP_SUMMARY=str(self.summary)):
            with redirect_stdout(self.output):
                check_health(self.root, profile)

    def test_healthy(self):
        for profile, coverage, passed, skipped in (("all", 82, 1143, 4), ("standard", 77, 1108, 8),
                                                   ("core", 73, 1055, 20), ("all", 77.01, 1140, 60)):
            self.reports(coverage, passed + skipped, skipped)
            self.verify(profile)
        self.assertNotIn("::warning", self.output.getvalue())
        self.assertFalse(self.summary.exists())

    @patch.dict("os.environ", QMCPY_MIN_UNIT_COVERAGE="80")
    def test_coverage_floor(self):
        for coverage in (79.99, 79.999, 80, 80.01):  # 79.999 displays as 80.00%.
            expected = self.assertRaisesRegex(ValueError, "below 80%") if coverage < 80 else nullcontext()
            with self.subTest(coverage=coverage), expected:
                self.reports(coverage)
                self.verify()

    def test_drops(self):
        for values, reason in ((dict(coverage=35.89), "coverage down"),
                               (dict(coverage=77), "coverage down"),
                               (dict(skipped=61), "pass rate"),
                               (dict(tests=1000, subtests=1100), "passing count")):
            with self.subTest(values=values):
                self.reports(**values)
                self.verify()
                self.assertIn(reason, self.summary.read_text().splitlines()[-1])
        self.assertEqual(self.output.getvalue().count("::warning"), 4)
        self.assertIn("1000/1000 passed", self.summary.read_text())

    def test_incomplete(self):
        for values in (dict(failures=1), dict(errors=1), dict(tests=0), dict(skipped=1201),
                       dict(coverage=101), dict(coverage="NaN")):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.reports(**values)
                self.verify()
        for name in ("coverage.json", "junit.xml"):
            self.reports()
            (self.root / name).unlink()
            with self.assertRaises(FileNotFoundError):
                self.verify()


class TestReleaseCI(TestCase):
    def setUp(self):
        def job(suite, runner, python):
            return dict(name=f"{suite} on {runner} (Python {python})", conclusion="success", run_attempt=1)

        self.unit = [job("Core Unit Tests", runner, "3.9")
                     for runner in ("ubuntu-24.04", "macos-latest", "windows-latest")]
        self.unit += [job("Unit Tests", f"{os}-latest", version) for os, version in (
            ("ubuntu", "3.12"), ("macos", "3.11"), ("windows", "3.10"), ("macos", "3.14")
        )]
        self.all_tests = [job("All Tests", f"{os}-latest", "3.13") for os in ("ubuntu", "macos", "windows")]
        self.all_tests.append(dict(name="Notebook and reference quality gates", conclusion="success", run_attempt=1))
        self.sha = "a" * 40
        self.branch = "master"
        run = dict(head_branch=self.branch, head_sha=self.sha, event="push",
                   html_url="run", conclusion="success", run_attempt=2)
        self.responses = {}
        for workflow, jobs in (("unittests", self.unit), ("alltests", self.all_tests)):
            query = f"branch={self.branch}&event=push&head_sha={self.sha}&per_page=1"
            self.responses[f"actions/workflows/{workflow}.yml/runs?{query}"] = {
                "workflow_runs": [dict(run, id=workflow)]
            }
            path = f"actions/runs/{workflow}/jobs"
            self.responses[f"{path}?per_page=100"] = {"jobs": jobs}
            self.responses[f"{path}?filter=all&per_page=100&page=1"] = {"jobs": jobs}
        self.report = dict(name="all-coverage-Linux-py3.13-1", expired=False,
                           size_in_bytes=128, workflow_run={"head_sha": self.sha})
        self.responses[f"actions/runs/alltests/artifacts?name={self.report['name']}"] = {
            "artifacts": [self.report]
        }
        self.responses["git/ref/heads/master"] = {"object": {"sha": self.sha}}
        mock = patch("scripts.check_release_ci.get", side_effect=self.responses.__getitem__)
        self.get = mock.start()
        self.addCleanup(mock.stop)

    def test_partial_rerun(self):
        self.unit.append(dict(self.unit[0], name="Core Unit Tests (Python 3.15.0-rc.1, pre-release)",
                              conclusion="failure"))
        mac = self.all_tests[1]
        mac["conclusion"] = "failure"
        retry = dict(mac, run_attempt=2, conclusion="success")
        self.responses["actions/runs/alltests/jobs?per_page=100"] = {"jobs": [retry]}
        self.all_tests.insert(0, dict(self.all_tests[0], name="All Tests on ubuntu-latest (Python 3.12)"))
        self.all_tests.insert(0, retry)
        check(self.branch, self.sha)
        self.get.assert_any_call("actions/runs/alltests/artifacts?name=all-coverage-Linux-py3.13-1")

    def test_failed_retry(self):
        self.all_tests.extend(dict(self.all_tests[0], name=f"extra {i}") for i in range(100 - len(self.all_tests)))
        retry = dict(self.all_tests[1], run_attempt=2, conclusion="failure")
        self.responses["actions/runs/alltests/jobs?filter=all&per_page=100&page=2"] = {"jobs": [retry]}
        with self.assertRaisesRegex(ValueError, "macos.*failure"):
            check(self.branch, self.sha)

    def test_wrong_python(self):
        for job in self.unit + self.all_tests[:-1]:
            name = job["name"]
            version = "3.11" if name.endswith("3.12)") else "3.12"
            wrong = f"{name.split(' (Python')[0]} (Python {version})"
            with self.subTest(job=name), patch.dict(job, name=wrong):
                with self.assertRaisesRegex(ValueError, re.escape(name)):
                    check(self.branch, self.sha)

    def test_incomplete(self):
        for job in (self.unit[1], self.all_tests[1]):
            for state in ("queued", "cancelled", "failure", "skipped"):
                with self.subTest(job=job["name"], state=state), patch.dict(
                    job, status=state, conclusion=None if state == "queued" else state
                ), self.assertRaisesRegex(ValueError, state):
                    check(self.branch, self.sha)
        self.all_tests.pop(2)
        with self.assertRaisesRegex(ValueError, "Missing All Tests on windows"):
            check(self.branch, self.sha)

    def test_missing_jobs(self):
        with patch.dict(self.all_tests[0], name="All Tests on ${{ matrix.os }}", conclusion="skipped"):
            with self.assertRaisesRegex(ValueError, "matrix is skipped"):
                check(self.branch, self.sha)
        self.all_tests.pop()
        with self.assertRaisesRegex(ValueError, "quality gates"):
            check(self.branch, self.sha)
        self.unit.pop()
        with self.assertRaisesRegex(ValueError, "Unit Tests on macos"):
            check(self.branch, self.sha)

    def test_wrong_run(self):
        data = next(value for value in self.responses.values() if "workflow_runs" in value)
        with patch.dict(data["workflow_runs"][0], event="pull_request"), self.assertRaisesRegex(
            ValueError, "candidate push"
        ):
            check(self.branch, self.sha)
        data["workflow_runs"].clear()
        with self.assertRaisesRegex(ValueError, "No unittests push"):
            check(self.branch, self.sha)

    def test_coverage(self):
        for change in (dict(expired=True), dict(size_in_bytes=0), dict(name="wrong-attempt"),
                       dict(workflow_run={"head_sha": "b" * 40})):
            with self.subTest(change=change), patch.dict(self.report, change), self.assertRaisesRegex(
                ValueError, "coverage artifact"
            ):
                check(self.branch, self.sha)
        self.responses[f"actions/runs/alltests/artifacts?name={self.report['name']}"]["artifacts"].clear()
        with self.assertRaisesRegex(ValueError, "coverage artifact"):
            check(self.branch, self.sha)

    def test_changed_candidate(self):
        self.responses["git/ref/heads/master"]["object"]["sha"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "master has moved"):
            check(self.branch, self.sha)
