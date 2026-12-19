import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestQualityGates(unittest.TestCase):

    def test_utf8_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            md, nb = Path(directory, "a.md"), Path(directory, "b.ipynb")
            text = "First line.\nSecond line.\n\nSee $[1]$.\n"
            cell = {"cell_type": "markdown", "source": text}
            invalid = json.dumps({"cells": [cell], "metadata": {"title": "\ud800"}}).encode()
            for script, args in (("check_ref_style.py", ["--fix"]), ("unwrap_markdown.py", [])):
                with self.subTest(script=script):
                    md.write_bytes(text.encode())
                    nb.write_bytes(invalid)
                    result = subprocess.run([sys.executable, REPO_ROOT / "scripts" / script, *args, md, nb],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(md.read_bytes(), text.encode())
                    self.assertEqual(nb.read_bytes(), invalid)

    def test_ci_develop_branch_setup_is_idempotent(self):
        workflow = (REPO_ROOT / ".github/workflows/alltests.yml").read_text()
        branch_command = next(
            line.strip()
            for line in workflow.splitlines()
            if "git branch develop refs/remotes/origin/develop" in line
        )
        commands = [shlex.split(command) for command in branch_command.split(" || ")]

        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-b", "develop"], check=True)
            subprocess.run(
                [
                    "git", "-C", str(repo), "-c", "user.name=Test",
                    "-c", "user.email=test@example.invalid", "commit",
                    "-q", "--allow-empty", "-m", "initial",
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/develop", "HEAD"],
                check=True,
            )

            self._run_shell_or(commands, repo)
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach"], check=True)
            subprocess.run(["git", "-C", str(repo), "branch", "-D", "develop"], check=True)
            self._run_shell_or(commands, repo)

            result = subprocess.run(
                ["git", "-C", str(repo), "show-ref", "--verify", "refs/heads/develop"]
            )
            self.assertEqual(result.returncode, 0)

    @staticmethod
    def _run_shell_or(commands, cwd):
        for command in commands:
            result = subprocess.run(command, cwd=cwd)
            if result.returncode == 0:
                return
        raise AssertionError("workflow branch setup command failed")

    def test_prepush_uses_read_only_strict_checks(self):
        makefile = (REPO_ROOT / "makefile").read_text()
        recipe = makefile.split("\nprepush:\n", 1)[1].split("\n\n", 1)[0]

        self.assertIn("$(MAKE) check_format", recipe)
        self.assertNotIn("$(MAKE) format", recipe)
        self.assertIn("$(MAKE) check_notebook_execution_changed STRICT=--strict", recipe)
        self.assertIn("$(MAKE) check_ref_style_changed STRICT=--strict", recipe)

    @unittest.skipUnless(shutil.which("make"), "requires make")
    def test_link_builds_uml(self):
        with tempfile.TemporaryDirectory() as checkout:
            for target in ("check_links", "check_links_external"):
                with self.subTest(target=target):
                    plan = subprocess.check_output(
                        ["make", "-nf", str(REPO_ROOT / "makefile"), target,
                         f"PYTHON={sys.executable}", "MKDOCS=mkdocs"],
                        cwd=checkout, text=True,
                    )
                    self.assertIn("docs/api/umls/", plan[:plan.index("mkdocs build")])

    @unittest.skipUnless(shutil.which("make") and shutil.which("sh"), "requires make and sh")
    def test_missing_dot(self):
        with tempfile.TemporaryDirectory() as tools:
            pyreverse = Path(tools) / "pyreverse"
            pyreverse.write_text("#!/bin/sh\nexit 32\n", encoding="ascii")
            pyreverse.chmod(0o755)
            result = subprocess.run(
                ["make", "-f", str(REPO_ROOT / "makefile"), "check_links",
                 f"PATH={tools}", f"SHELL={shutil.which('sh')}", "PYTHON=python"],
                cwd=tools, capture_output=True, text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"Install Graphviz.*\bdot\b")

    @unittest.skipIf(os.name == "nt" or shutil.which("sh") is None, "POSIX hook")
    def test_prepush_hook_propagates_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_make = Path(directory) / "make"
            fake_make.write_text("#!/bin/sh\nexit 17\n", encoding="utf-8")
            fake_make.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{directory}:{env['PATH']}"

            result = subprocess.run(
                ["sh", str(REPO_ROOT / ".githooks/pre-push")],
                cwd=REPO_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
            )

        self.assertEqual(result.returncode, 17)

    @unittest.skipIf(
        os.name == "nt" or not shutil.which("sh") or not shutil.which("make"),
        "POSIX hook",
    )
    def test_first_push_uses_merge_base_with_local_develop(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)

            def git(*args):
                return subprocess.run(
                    ["git", *args], cwd=repo, check=True, capture_output=True, text=True,
                ).stdout.strip()

            git("init", "-q", "-b", "develop")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.invalid")
            (repo / "makefile").write_text(
                "prepush:\n\t@printf 'checked %s %s\\n' \"$(NOTEBOOK_EXECUTION_DIFF_BASE)\" "
                "\"$(REFERENCES_STYLE_DIFF_BASE)\"\n",
                encoding="utf-8",
            )
            git("add", "makefile")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            git("commit", "-qm", "develop change", "--allow-empty")
            git("checkout", "-qb", "feature", base)
            git("commit", "-qm", "feature change", "--allow-empty")
            head = git("rev-parse", "HEAD")
            result = subprocess.run(
                ["sh", str(REPO_ROOT / ".githooks/pre-push"), "origin"],
                cwd=repo, capture_output=True, text=True,
                input=f"refs/heads/feature {head} refs/heads/feature {'0' * 40}\n",
            )

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"checked {base} {base}", result.stdout)

    @unittest.skipIf(
        os.name == "nt" or not shutil.which("bash") or not shutil.which("make"),
        "POSIX quality gates",
    )
    def test_ci_hook_gates(self):
        workflow = (REPO_ROOT / ".github/workflows/alltests.yml").read_text()
        step = workflow.split("- name: Check changed notebooks and references\n", 1)[1]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("\n  #", 1)[0])
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "scripts").mkdir()
            (repo / "demos").mkdir()
            (repo / "demos" / "legacy.ipynb").write_text(json.dumps({"cells": [{
                "cell_type": "code", "source": ["1 + 1"], "outputs": [],
                "execution_count": 5,
            }]}), encoding="utf-8")
            for name in ("check_notebook_execution.py", "check_ref_style.py", "check_latex_math.py"):
                shutil.copyfile(REPO_ROOT / "scripts" / name, repo / "scripts" / name)
            # Use the real gate and validators; stub unrelated checks.
            (repo / "makefile").write_text(
                (REPO_ROOT / "makefile").read_text() + "\ncheck_format check tests_fast:\n\t@true\n",
                encoding="utf-8",
            )

            def git(*args):
                return subprocess.run(
                    ["git", *args], cwd=repo, check=True, capture_output=True, text=True,
                ).stdout.strip()

            git("init", "-q", "-b", "develop")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.invalid")
            git("config", "core.quotePath", "true")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            git("update-ref", "refs/remotes/origin/develop", base)
            env = dict(os.environ, PYTHON=sys.executable, QUALITY_BASE=base,
                       GITHUB_EVENT_NAME="push", PYTHONDONTWRITEBYTECODE="1")
            # The outer pre-push hook's comparison commit belongs to a different repository.
            for key in ("MAKEFLAGS", "NOTEBOOK_EXECUTION_DIFF_BASE", "REFERENCES_STYLE_DIFF_BASE"):
                env.pop(key, None)
            notebook = repo / "demos" / "café.ipynb"
            reference = repo / "cité.md"
            for category, count, citation in (
                (None, 1, False),
                ("execution-count-not-sequential", 2, False),
                ("undefined-citation", 1, True),
            ):
                with self.subTest(category=category):
                    git("checkout", "-q", "-B", "develop", "HEAD")
                    notebook.write_text(json.dumps({"cells": [{
                        "cell_type": "code", "source": ["1 + 1"], "outputs": [],
                        "execution_count": count,
                    }]}), encoding="utf-8")
                    reference.write_text("See [1].\n" if citation else "Example.\n", encoding="utf-8")
                    git("add", ".")
                    git("commit", "-qm", "example")
                    head = git("rev-parse", "HEAD")
                    if category == "execution-count-not-sequential":
                        git("branch", "advanced-target", head)
                    hook = ["sh", str(REPO_ROOT / ".githooks/pre-push"), "origin"]
                    feature_push = (hook, base, f"refs/heads/feature {head} refs/heads/feature {base}\n")
                    commands = [
                        (["bash", "-c", script], base, ""),  # push to develop
                        (hook, base, f"refs/heads/develop {head} refs/heads/develop {base}\n"),
                        (["bash", "-c", script], "", ""),
                        (["bash", "-c", script], "0" * 40, ""),
                        feature_push,
                        (hook, base, f"refs/heads/feature {head} refs/heads/feature {'0' * 40}\n"),
                    ]
                    for index, (command, comparison, updates) in enumerate([*commands, feature_push]):
                        if index == 2:
                            git("branch", "-f", "feature", "HEAD")
                            git("checkout", "-q", "feature")
                            git("branch", "-f", "develop", base)
                        if index == len(commands):  # Replay the same push with a hidden edit.
                            edited_notebook = '{"cells":[]}' if category else '{"cells":null}'
                            notebook.write_text(edited_notebook)
                            reference.write_text("Example.\n")
                            git("update-index", "--assume-unchanged", str(notebook))
                            worktrees = git("worktree", "list", "--porcelain")
                        result = subprocess.run(
                            command, cwd=repo, env=dict(env, QUALITY_BASE=comparison),
                            input=updates, capture_output=True, text=True,
                        )
                        self.assertEqual(result.returncode == 0, category is None, result.stdout + result.stderr)
                        if category:
                            self.assertIn(category, result.stdout)
                    self.assertEqual(notebook.read_text(), edited_notebook)
                    self.assertEqual(git("worktree", "list", "--porcelain"), worktrees)
                    git("update-index", "--no-assume-unchanged", str(notebook))
                    git("restore", "--", str(notebook), str(reference))
                    self.assertEqual(git("status", "--porcelain"), "")
                    git("branch", "-f", "develop", "HEAD")
                    git("checkout", "-q", "develop")
            result = subprocess.run(
                hook, cwd=repo, env=env, capture_output=True, text=True,
                input=f"(delete) {'0' * 40} refs/heads/feature {head}\n",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout, "")
            result = subprocess.run(
                hook, cwd=repo, env=env, capture_output=True, text=True,
                input=f"refs/heads/other {base} refs/heads/other {'0' * 40}\n",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("check out", result.stderr)

            # The target added a bad notebook after the PR event. The PR adds a valid page.
            git("checkout", "-qb", "proposal", base)
            (repo / "proposal.md").write_text("A valid PR change.\n")
            git("add", "proposal.md")
            git("commit", "-qm", "proposal")
            git("checkout", "-q", "advanced-target")
            git("merge", "-q", "--no-ff", "-m", "test merge", "proposal")
            result = subprocess.run(["bash", "-c", script], cwd=repo, capture_output=True, text=True,
                                    env=dict(env, GITHUB_EVENT_NAME="pull_request"))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("1 file(s) scanned", result.stdout)

            # A manual prepush sees the same PR files even when local develop is stale.
            git("branch", "-f", "develop", base)
            git("update-ref", "refs/remotes/origin/develop", "HEAD^1")
            for has_remote in (True, False):
                if not has_remote:
                    git("update-ref", "-d", "refs/remotes/origin/develop")
                result = subprocess.run(["make", "prepush"], cwd=repo, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, has_remote, result.stdout + result.stderr)
                self.assertIn("1 file(s) scanned" if has_remote else "execution-count-not-sequential", result.stdout)


if __name__ == "__main__":
    unittest.main()
