"""Report unit-test regressions from pytest's coverage and JUnit reports."""

import argparse
import json
import os
from pathlib import Path
from xml.etree import ElementTree


# QMCPy 2.5 minima across OSes, rounded down for coverage. See docs/ci-testing.md.
# Each pair is (unit coverage percent, passing tests).
BASELINES = {"all": (82, 1143), "standard": (77, 1108), "core": (73, 1055)}


def check(directory, profile):
    """Check results and any coverage minimum, warning on large drops."""
    baseline_coverage, baseline_passed = BASELINES[profile]
    totals = json.loads((directory / "coverage.json").read_bytes())["totals"]
    coverage = float(totals["percent_covered"])
    if totals["num_statements"] <= 0 or not 0 <= coverage <= 100:
        raise ValueError("Invalid or empty unit coverage")

    suites = ElementTree.parse(directory / "junit.xml").findall("testsuite")
    total = failed = skipped = 0
    for suite in suites:
        # pytest 9 includes subtests in the header total but emits one testcase per test.
        n = len(suite.findall("testcase"))
        reported, failures, errors, skips = (int(suite.attrib[k]) for k in ("tests", "failures", "errors", "skipped"))
        if min(failures, errors, skips) < 0 or not failures + errors + skips <= n <= reported:
            raise ValueError("Inconsistent JUnit counts")
        total += n
        failed += failures + errors
        skipped += skips
    if not total:
        raise ValueError("No unit tests reported")
    passed = total - failed - skipped
    rate = 100 * passed / total
    report = (f"{profile} unit tests: {coverage:.2f}% coverage, {passed}/{total} passed "
              f"({rate:.2f}%), {skipped} skipped, {failed} failures/errors")
    print(report)

    alerts = []
    if coverage <= baseline_coverage - 5:
        alerts.append(f"coverage down from {baseline_coverage}%")
    if rate < 95:
        alerts.append("pass rate below 95%")
    if passed <= 0.9 * baseline_passed:
        alerts.append(f"passing count down from {baseline_passed}")
    if alerts:
        message = f"{report}. Investigate {', '.join(alerts)}."
        prefix = "::warning title=Unit test regression::" if os.getenv("GITHUB_ACTIONS") else "WARNING: "
        print(prefix + message)
        if summary := os.getenv("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as output:
                print(f"### Unit test regression\n\n{message}", file=output)
    if failed:
        raise ValueError("Unit test failures or errors reported")
    minimum = int(os.getenv("QMCPY_MIN_UNIT_COVERAGE", "0"))
    if coverage < minimum:
        raise ValueError(f"Unit coverage {coverage}% is below {minimum}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("profile", choices=BASELINES)
    args = parser.parse_args()
    try:
        check(args.directory, args.profile)
    except (OSError, KeyError, TypeError, ValueError, ElementTree.ParseError) as error:
        raise SystemExit(f"Unit test health check failed: {error}") from error
