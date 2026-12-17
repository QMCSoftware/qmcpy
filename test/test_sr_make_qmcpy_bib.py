import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
import unittest.mock as mock

from scripts.make_qmcpy_bib import (
    CITE_NOTE, GITHUB, JOSS, LATEST, README_END, RELEASES, README_START, SITE, ZENODO, Fetcher, People, approval_problems,
    authors_field, bib_entry, bib_name, bib_spans, blog_authors, cite_entries, by_commits, decision_problems, dedupe,
    docs_authors, initials, main, match_deposits, parse_log, primary_zip, readme_citation, software_authors,
    split_byline, stale_index, tex, update_bib, update_readme, website_authors, zenodo_json, zip_commit,
)

BASE = {
    "aliases": {"schoi32": "Sou-Cheng T. Choi", "sou-cheng-choi": "Sou-Cheng T. Choi",
                "Sou-Cheng Choi": "Sou-Cheng T. Choi", "alegresor": "Aleksei G. Sorokin",
                "Aleksei Sorokin": "Aleksei G. Sorokin", "thegman108": "Dylan Xu",
                "Nargeshsz": "Narges Hosseinzadeh", "Mike McCourt": "Michael J. McCourt"},
    "same_person": [["David Zhang", "Bocheng David Zhang"]],
    "not_people": ["Copilot"],
    "webmasters": ["Jiangrui Kang"],
}
PEOPLE = People(BASE)
OTHER = "@misc{Other,\n  Author = {Fred J. Hickernell},\n  Title = {Kept},\n  Year = {2026},\n}"
CITE = OTHER + "\n\n@misc{QMCPy,\n  Author = {Sou-Cheng T. Choi},\n  Title = {Old},\n  Year = {2026},\n}\n"
NEW = {"QMCPy": bib_entry("QMCPy", ["Sorokin, Aleksei G."], "{QMCPy}", r"\url{https://doi.org/10.5281/zenodo.3964489}", 2026),
       "QMCBlog": bib_entry("QMCBlog", ["Choi, Sou-Cheng T."], "{QMCPy} Blogs", r"\url{https://qmcsoftware.org/blogs/}", 2026)}


def log(*commits):
    """git log text in the script's format: (sha, name, email, [trailers])."""
    return "".join("%s\x1f%s\x1f%s\x1f%s\x1d\n" % (s, n, e, "\x1e".join(t)) for s, n, e, t in commits)


def zip_tail(comment):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "x")
        z.comment = comment
    return buf.getvalue()[-4096:]


def deposit(id_, files, version=None, title="", date="2020-01-01", commit=None):
    return {"id": id_, "doi": "10.5281/zenodo.%d" % id_, "files": [{"key": f} for f in files],
            "metadata": {"version": version, "title": title, "publication_date": date}, "_commit": commit}


def git_out(repo, *args):
    return subprocess.run(["git", "-C", str(repo)] + list(args), check=True, capture_output=True, text=True).stdout.strip()


def add_commit(repo, who, day, files):
    """Commit files as `who` on 2020-01-<day>, and return the commit ID."""
    for name, text in files.items():
        Path(repo, name).parent.mkdir(parents=True, exist_ok=True)
        Path(repo, name).write_text(text, encoding="utf-8")
    date = "2020-01-%02dT00:00:00Z" % day
    env = dict(os.environ, GIT_AUTHOR_NAME=who, GIT_AUTHOR_EMAIL="a@example.org", GIT_COMMITTER_NAME=who,
               GIT_COMMITTER_EMAIL="c@example.org", GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    git_out(repo, "add", "-A")
    subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                    "commit", "-qm", "c"], check=True, env=env)
    return git_out(repo, "rev-parse", "HEAD")


def seed(cache, versions, metadata=None):
    """Cache a Zenodo index with one version per (id, version, commit), its ZIP tails, and empty GitHub and blog lists."""
    f = Fetcher(cache)

    def put(url, data, tail=None):
        f.path(url, tail).parent.mkdir(parents=True, exist_ok=True)
        f.path(url, tail).write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())

    deps = []
    for id_, v, sha in versions:
        url = "https://zenodo.example/%d.zip" % id_
        deps.append({"id": id_, "doi": "10.5281/zenodo.%d" % id_,
                     "files": [{"key": "QMCSoftware-%s.zip" % v, "links": {"self": url}}],
                     "metadata": {"version": "v" + v, "title": "QMCPy v" + v, "publication_date": "2020-02-0%d" % id_,
                                  "creators": [{"name": "Sorokin, Aleksei G."}, {"name": "schoi32"}]}})
        put(url, zip_tail(sha.encode()), 4096)
    if metadata:
        deps[-1]["metadata"].update(metadata)
    put(LATEST, {"id": 9})
    put("%s/9/versions?size=25&page=1" % ZENODO, {"hits": {"total": len(deps), "hits": deps}})
    put("https://api.github.com/repos/%s/releases?per_page=100" % GITHUB, [])
    put(SITE + "/listings.json", [{"listing": "/blogs/index.html", "items": []}])


def citation_approval(commit=None):
    decisions = {p: {"*": {"add": [], "contributors": [], "group": None, "approved_by": ["reviewer"]}}
                 for p in ("software", "docs", "blog", "website")}
    if commit:
        decisions["software"]["*"].update(commit=commit, creators=["Sou-Cheng T. Choi", "Aleksei G. Sorokin"])
    decisions["blog"]["*"].update(add=["Sou-Cheng T. Choi"], count_editors=False)
    decisions["website"]["*"]["webmasters"] = True
    return dict(BASE, approvers={p: ["reviewer"] for p in decisions}, decisions=decisions)


class TestMakeQmcpyBib(unittest.TestCase):

    def test_splits_bylines(self):
        self.assertEqual(split_byline("Joshua Jay Herman, Brandon Sharp, and Sou-Cheng Choi"),
                         ["Joshua Jay Herman", "Brandon Sharp", "Sou-Cheng Choi"])
        self.assertEqual(split_byline("Sou-Cheng Choi and Aleksei Sorokin"), ["Sou-Cheng Choi", "Aleksei Sorokin"])
        self.assertEqual(split_byline("Sou-Cheng Choi (with edits by Fred Hickernell)"), ["Sou-Cheng Choi"])
        self.assertEqual(split_byline("Sou-Cheng Choi (with edits by Fred Hickernell)", count_editors=True),
                         ["Sou-Cheng Choi", "Fred Hickernell"])

    def test_merges_duplicate_accounts(self):
        names = [PEOPLE.name(n) for n in ["Aleksei G. Sorokin", "schoi32", "sou-cheng-choi", "Sorokin, Aleksei"]]
        self.assertEqual(dedupe(names, PEOPLE), ["Aleksei G. Sorokin", "Sou-Cheng T. Choi"])
        self.assertEqual(PEOPLE.name("x", "65416426+thegman108@users.noreply.github.com"), "Dylan Xu")
        self.assertEqual(dedupe(["David Zhang", "Bocheng David Zhang"], PEOPLE), ["David Zhang"])

    def test_drops_bots(self):
        self.assertIsNone(PEOPLE.name("dependabot[bot]"))
        self.assertIsNone(PEOPLE.name("Copilot"))
        self.assertIsNone(PEOPLE.name("Claude Sonnet 5", "noreply@anthropic.com"))

    def test_counts_coauthor_once(self):
        stats = parse_log(log(
            ("a1", "sou-cheng-choi", "", ["Narges Hosseinzadeh <n@x>", "Nargeshsz <1+Nargeshsz@users.noreply.github.com>"]),
            ("a2", "schoi32", "", ["Copilot <c@x>"]),
        ), PEOPLE)
        self.assertEqual(stats["narges hosseinzadeh"]["commits"], 1)
        self.assertFalse(stats["narges hosseinzadeh"]["authored"])
        self.assertEqual(stats["sou-cheng t. choi"]["commits"], 2)
        self.assertEqual(set(stats), {"narges hosseinzadeh", "sou-cheng t. choi"})

    def test_orders_by_commits(self):
        stats = {"b a": {"commits": 2}, "c z": {"commits": 5}, "d b": {"commits": 2}}
        self.assertEqual(by_commits(["B A", "D B", "C Z", "E Q"], stats, PEOPLE), ["C Z", "B A", "D B", "E Q"])

    def test_builds_author_lists(self):
        stats = parse_log(log(("1", "alegresor", "", []), ("2", "alegresor", "", []), ("3", "schoi32", "", []),
                              ("4", "Yuhan Ding", "", [])), PEOPLE)
        rel = {"tag": "v9", "stats": stats, "package_authors": ["Mike McCourt"],
               "zenodo": {"metadata": {"creators": [{"name": "schoi32"}, {"name": "alegresor"}]}}}
        software = software_authors(rel, PEOPLE)
        self.assertEqual(software, ["Aleksei G. Sorokin", "Sou-Cheng T. Choi", "Michael J. McCourt"])
        self.assertEqual(software_authors(rel, PEOPLE, order="zenodo"),
                         ["Sou-Cheng T. Choi", "Aleksei G. Sorokin", "Michael J. McCourt"])
        docs = docs_authors(rel, software, PEOPLE)
        self.assertEqual(docs, software + ["Yuhan Ding"])
        posts = [{"bylines": ["Sou-Cheng Choi and Art B. Owen"]}, {"bylines": ["Sou-Cheng Choi"]},
                 {"bylines": ["Bocheng David Zhang"]}]
        blog, counts = blog_authors(posts, PEOPLE)
        self.assertEqual(blog, ["Sou-Cheng T. Choi", "Art B. Owen", "Bocheng David Zhang"])
        self.assertEqual(counts[PEOPLE.key("Sou-Cheng T. Choi")], 2)
        self.assertEqual(website_authors(docs, blog, PEOPLE),
                         docs + ["Art B. Owen", "Bocheng David Zhang", "Jiangrui Kang"])

    def test_blog_puts_first(self):
        people = People(dict(BASE, decisions={"blog": {"*": {"first": ["Aleksei G. Sorokin", "Sou-Cheng T. Choi"]}}}))
        posts = [{"bylines": ["Sou-Cheng Choi"]}, {"bylines": ["Sou-Cheng Choi"]}, {"bylines": ["Aleksei Sorokin and Art B. Owen"]}]
        self.assertEqual(blog_authors(posts, people)[0], ["Aleksei G. Sorokin", "Sou-Cheng T. Choi", "Art B. Owen"])

    def test_one_record_decides(self):
        people = People(dict(BASE, decisions={"software": {
            "*": {"contributors": ["Yuhan Ding"]},
            "v2.4": {"contributors": ["Mike McCourt"], "group": "QMCPy Developers"}}}))
        self.assertEqual(people.listed("software", "v2.4", "contributors"), ["Michael J. McCourt"])
        self.assertEqual(people.listed("software", "v2.3", "contributors"), ["Yuhan Ding"])
        args = types.SimpleNamespace(initials=False)
        self.assertEqual(authors_field("software", "v2.4", ["Ann Bo"], people, args, {}), ["{QMCPy Developers}"])
        self.assertEqual(authors_field("software", "v2.3", ["Ann Bo"], people, args, {}), ["Bo, Ann"])

    def test_zenodo_json_uses_record(self):
        rec = {"creators": ["Sou-Cheng T. Choi", "Aleksei G. Sorokin"],
               "contributors": ["Mike McCourt", "schoi32", "Michael J. McCourt"]}
        z = zenodo_json(rec, PEOPLE)
        self.assertEqual([c["name"] for c in z["creators"]], ["Choi, Sou-Cheng T.", "Sorokin, Aleksei G."])
        self.assertEqual(z["contributors"], [{"name": "McCourt, Michael J.", "type": "Other"}])
        self.assertEqual(zenodo_json(dict(rec, group="QMCPy Developers"), PEOPLE)["creators"], [{"name": "QMCPy Developers"}])

    def test_reports_open_decisions(self):
        self.assertEqual(decision_problems({}, "blog", []), ["undecided add, contributors, group, count_editors", "not approved"])
        rec = {"add": [], "contributors": [], "group": None, "approved_by": ["rvare"]}
        self.assertEqual(decision_problems(rec, "docs", []), ["no approvers named"])
        self.assertEqual(decision_problems(rec, "docs", ["alegresor"]), ["approved by rvare, not named as approvers"])
        self.assertEqual(decision_problems(rec, "docs", ["RVARE"]), [])

    def test_checks_approval(self):
        rec = {"add": [], "contributors": [], "group": None, "commit": "a" * 40, "creators": ["Ann Bo"], "approved_by": ["x"]}
        self.assertEqual(approval_problems(rec, ["x"], [], ["Ann Bo"]), [])
        self.assertEqual(approval_problems(rec, ["x"], [".zenodo.json"], ["Ann Bo"]), [])
        self.assertIn("change a.py", approval_problems(rec, ["x"], ["a.py"], ["Ann Bo"])[0])
        self.assertIn("not in this release's history", approval_problems(rec, ["x"], None, ["Ann Bo"])[0])
        self.assertIn("creators differ", approval_problems(rec, ["x"], [], ["Ann Bo", "Cy Du"])[0])

    def test_rejects_bad_people_file(self):
        bad = People({"group": {}, "decisions": {"software": {"v2.4": {"group": {"v2.4": "X"}, "add": "Ann Bo", "colour": 1}}}})
        self.assertEqual(len(bad.check()), 4)

    def test_formats_names(self):
        self.assertEqual(initials("Sou-Cheng T."), "S.-C. T.")
        self.assertEqual(bib_name("Sou-Cheng T. Choi", PEOPLE, short=True), "Choi, S.-C. T.")
        self.assertEqual(bib_name("Abdul-Lateef Haji-Ali", PEOPLE), "Haji-Ali, Abdul-Lateef")
        self.assertEqual(tex("A & B_C 50%"), r"A \& B\_C 50\%")

    def test_reads_zip_comment(self):
        sha = "bd730df4aef2160b04a064a8b74d3d89e6225b6d"
        self.assertEqual(zip_commit(zip_tail(sha.encode())), sha)
        self.assertIsNone(zip_commit(zip_tail(b"")))

    def test_picks_deposit_zip(self):
        two = deposit(4780673, ["QMCSoftware-1.5.zip", "QMCSoftware-1.0.zip"], title="QMCSoftware v1.5")
        self.assertEqual(primary_zip(two)["key"], "QMCSoftware-1.5.zip")
        self.assertIsNone(primary_zip(deposit(1, ["a-1.0.zip", "b-1.0.zip"], title="v1.0")))

    def test_matches_deposits(self):
        tags = ["v0.3.2-alpha", "v1.0", "v1.5", "v2.3"]
        commits = {"v0.3.2-alpha": "0c37", "v1.0": "bd73", "v1.5": "343d", "v2.3": "cdc0"}
        deps = [deposit(3964490, ["x.zip"], date="2020-07-28", commit="0c37"),
                deposit(4747966, ["QMCSoftware-1.0.zip"], date="2021-02-13", commit="bd73"),
                deposit(4780673, ["QMCSoftware-1.5.zip", "QMCSoftware-1.0.zip"], title="QMCSoftware v1.5",
                        date="2024-07-19"),
                deposit(20276350, ["v2.3.zip"], version="v2.3", date="2026-05-18", commit="cdc0"),
                deposit(20297697, ["v2.3.zip"], version="v2.3", date="2026-05-19", commit="cdc0")]
        found, unmatched = match_deposits(tags, commits, deps)
        self.assertEqual({t: [d["id"] for d, _ in found[t]] for t in tags},
                         {"v0.3.2-alpha": [3964490], "v1.0": [4747966], "v1.5": [4780673],
                          "v2.3": [20297697, 20276350]})
        self.assertEqual(found["v1.5"][0][1], "title")
        self.assertEqual(unmatched, [])

    def test_version_source(self):
        tags = {"v2.3": "abcd", "v2.4": "ef01"}
        for version, title, source in (("2.4", "", "version field"), ("2.4", "v2.3", "version field"),
                                       ("v9.9", "QMCPy v2.4", "title")):
            item = deposit(1, ["archive.zip"], version=version, title=title)
            found, unmatched = match_deposits(list(tags), tags, [item])
            self.assertEqual((found, unmatched), ({"v2.3": [], "v2.4": [(item, source)]}, []))

    def test_leaves_conflicts_unmatched(self):
        deps = [deposit(1, ["QMCSoftware-v2.4.zip"], version="v2.4", commit="cdc0"),
                deposit(2, ["QMCSoftware-v2.4.zip"], version="v2.4", commit="ffff"),
                deposit(3, ["QMCSoftware-9.9.zip"], version="v9.9", title="QMCPy v9.9")]
        found, unmatched = match_deposits(["v2.3", "v2.4"], {"v2.3": "cdc0", "v2.4": "aaaa"}, deps)
        self.assertEqual(found, {"v2.3": [], "v2.4": []})
        self.assertIn("cdc0 is v2.3's, but its ZIP names 2.4", unmatched[0][1])
        self.assertIn("no release tag's commit", unmatched[1][1])
        self.assertIn("no commit ID", unmatched[2][1])

    def test_refetches_stale_index(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fetcher(d)
            f.path(LATEST).parent.mkdir(parents=True, exist_ok=True)
            f.path(LATEST).write_bytes(b"old")
            os.utime(f.path(LATEST), (100, 100))
            self.assertEqual(stale_index(f, {"v2.3": 50, "v2.4": 200}), "v2.4")
            self.assertIsNone(stale_index(f, {"v2.3": 50}))
            with mock.patch("scripts.make_qmcpy_bib.download", return_value=b"new"):
                self.assertEqual(f.get(LATEST), b"old")
                self.assertEqual(f.get(LATEST, fresh=True), b"new")

    def test_updates_cite_file(self):
        once = update_bib(CITE, NEW)
        self.assertEqual(update_bib(once, NEW), once)
        self.assertTrue(once.startswith(CITE_NOTE + "\n\n" + OTHER + "\n"))
        self.assertEqual([k for k, _, _ in bib_spans(once)], ["Other", "QMCPy", "QMCBlog"])
        self.assertNotIn("Old", once)

    def test_cite_file_has_joss(self):
        entries = cite_entries({"software": (["Choi, Sou-Cheng T."], "", "", "2026")}, {"version": "2.4"}, "1.0")
        self.assertEqual(list(entries), ["Sorokin2026", "QMCPy"])
        self.assertTrue(update_bib("", entries).startswith(CITE_NOTE + "\n\n" + JOSS))
        self.assertIn(JOSS, update_bib(CITE.replace("Other", "Sorokin2026"), entries))
        self.assertIn("(versions 1.0 to 2.4)", entries["QMCPy"])

    def test_updates_readme(self):
        cite = readme_citation(["Aleksei G. Sorokin", "Sou-Cheng T. Choi", "Fred J. Hickernell"], {"version": "2.4"}, "1.0", "2026")
        text = update_readme("# QMCPy\n%s\nold\n%s\nrest\n" % (README_START, README_END), cite)
        self.assertEqual(update_readme(text, cite), text)
        self.assertNotIn("old", text)
        self.assertIn("Sorokin, Sou-Cheng T. Choi, and Fred J. Hickernell,\n", text)
        self.assertIn("(versions 1.0 to 2.4). Zenodo, 2026.\nhttps://doi.org/10.5281/zenodo.3964489\n", text)
        with self.assertRaises(ValueError):
            update_readme("# QMCPy\n", cite)

    @unittest.skipUnless(shutil.which("bibtex"), "needs bibtex")
    def test_bibtex_prints_links(self):
        def bibtex(text):
            with tempfile.TemporaryDirectory() as d:
                Path(d, "c.bib").write_text(text, encoding="utf-8")
                Path(d, "s.aux").write_text("\\citation{*}\n\\bibstyle{plain}\n\\bibdata{c}\n", encoding="utf-8")
                subprocess.run(["bibtex", "s"], cwd=d, check=True, capture_output=True)
                return Path(d, "s.bbl").read_text(encoding="utf-8"), Path(d, "s.blg").read_text(encoding="utf-8")
        committed = (Path(__file__).resolve().parents[1] / "cite_qmcpy.bib").read_text(encoding="utf-8")
        for text in (update_bib(CITE, NEW), committed):
            bbl, blg = bibtex(text)
            self.assertNotIn("Warning", blg)
            self.assertNotIn("error message", blg)
            self.assertEqual(bbl.count("\\bibitem"), len(bib_spans(text)))
        bbl = bibtex(update_bib(CITE, NEW))[0]
        for item, link in (("QMCPy", "zenodo.3964489"), ("QMCBlog", "qmcsoftware.org/blogs/")):
            self.assertIn(link, bbl.split("\\bibitem{%s}" % item)[1].split("\\bibitem")[0])

    @unittest.skipUnless(shutil.which("make"), "needs make")
    def test_make_target_always_runs(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(Path(__file__).resolve().parents[1] / "makefile", d)
            Path(d, "qmcpy_bib").mkdir()
            out = subprocess.run(["make", "-n", "qmcpy_bib", "PYTHON=python"], cwd=d, capture_output=True, text=True, check=False)
        self.assertIn("scripts/make_qmcpy_bib.py", out.stdout)


class TestRuns(unittest.TestCase):
    """Whole offline runs on a three-commit repository (tags v1.0, v1.1) and a seeded cache."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.repo = cls.root / "repo"
        cls.repo.mkdir()
        git_out(cls.repo, "init", "-q")
        add_commit(cls.repo, "Aleksei G. Sorokin", 1, {"pyproject.toml": 'authors = [{name = "Aleksei G. Sorokin"}]\n', "sphinx/a.rst": "x"})
        c2 = add_commit(cls.repo, "schoi32", 2, {"a.py": "1"})
        git_out(cls.repo, "tag", "v1.0")
        cls.c3 = add_commit(cls.repo, "Yuhan Ding", 3, {"docs/a.md": "x"})
        git_out(cls.repo, "tag", "v1.1")
        cls.cache = cls.root / "cache"
        seed(cls.cache, [(1, "1.0", c2), (2, "1.1", cls.c3)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def scratch(self):
        return Path(tempfile.mkdtemp(dir=self.root))

    def run_main(self, *args, repo=None, people=None, cache=None, cache_flags=("--offline",)):
        path = self.scratch() / "people.json"
        path.write_text(json.dumps(people or {"aliases": {"schoi32": "Sou-Cheng T. Choi"}}), encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["--repo", str(repo or self.repo), "--people", str(path), "--cache", str(cache or self.cache),
                         *cache_flags, *args])
        return code, err.getvalue()

    def approval(self, commit_id, creators):
        return {"aliases": {"schoi32": "Sou-Cheng T. Choi"}, "approvers": {"software": ["alegresor"]},
                "decisions": {"software": {"v1.1" if commit_id == self.c3 else "v1.2": {
                    "add": [], "contributors": [], "group": None, "commit": commit_id, "creators": creators,
                    "approved_by": ["alegresor"]}}}}

    def test_strict_failure_keeps_files(self):
        out = self.scratch() / "q.bib"
        out.write_text("GOOD", encoding="utf-8")
        code, report = self.run_main("--strict", "--out", str(out), people={"aliases": {}})
        self.assertEqual((code, out.read_text(encoding="utf-8")), (1, "GOOD"))
        self.assertIn("nothing written", report)

    def test_preview_paths(self):
        repo = shutil.copytree(self.repo, self.scratch() / "repo")
        bib, alias = repo / "cite_qmcpy.bib", repo / "Cite_QMCPy.bib"
        self.assertEqual(self.run_main("--out", str(bib), repo=repo)[0], 1)
        self.assertFalse(bib.exists())
        bib.write_bytes(b"published\n")
        if not alias.exists():  # These names are distinct on this volume.
            self.assertEqual(self.run_main("--out", str(alias), repo=repo)[0], 0)
            self.assertTrue(alias.is_file())
            self.assertEqual(bib.read_bytes(), b"published\n")
            alias = repo / "linked.bib"
            os.link(bib, alias)  # Also exercise two names for the same file.
        for name, release in (("cite_qmcpy.bib", "latest"), ("README.md", "latest"),
                              (".zenodo.json", "latest"), (".zenodo.json", "all"),
                              (alias.name, "latest"), (alias.name, "all")):
            with self.subTest(name=name, release=release):
                path = repo / name
                path.write_bytes(b"published\n")
                code, report = self.run_main("--release", release, "--out", str(path), repo=repo)
                self.assertEqual((code, path.read_bytes()), (1, b"published\n"))
                self.assertIn("choose a preview destination", report)

        path = self.scratch() / "custom.bib"
        path.write_text(CITE, encoding="utf-8")
        code, _ = self.run_main("--out", str(path), "--cite-file", str(path), people=citation_approval(self.c3))
        self.assertEqual((code, path.read_text(encoding="utf-8")), (1, CITE))

    def test_new_preview_paths(self):
        repo = shutil.copytree(self.repo, self.scratch() / "repo")
        insensitive = (repo / "A.PY").exists()  # The fixture contains a.py.
        for name in ("Release.bib", "release.bib", "candidate.bib"):
            with self.subTest(name=name):
                folder = self.scratch()
                preview, cite = folder / name, folder / "release.bib"
                code, report = self.run_main("--out", str(preview), "--cite-file", str(cite),
                                             people=citation_approval(self.c3))
                if name == "release.bib" or (insensitive and name == "Release.bib"):
                    self.assertEqual((code, list(folder.iterdir())), (1, []))
                    self.assertIn("choose a preview destination", report)
                else:
                    self.assertEqual(code, 0)
                    self.assertIn("citation candidates", preview.read_text(encoding="utf-8"))
                    self.assertIn("QMCPyDocsCanonical", cite.read_text(encoding="utf-8"))
        code, _ = self.run_main("--out", str(repo / ".ZENODO.JSON"), repo=repo)
        self.assertEqual(code, int(insensitive))
        self.assertFalse((repo / ".zenodo.json").exists())

    def test_publication_collision(self):
        path = self.scratch() / "release"
        code, report = self.run_main("--cite-file", str(path), "--zenodo-json", str(path),
                                     people=citation_approval(self.c3))
        self.assertEqual(code, 1)
        self.assertIn("separate destinations", report)
        self.assertFalse(path.exists())

    def test_needs_full_history(self):
        for flag, message in (("--depth=1", "shallow"), ("--no-tags", "no release tags")):
            clone = self.scratch() / "c"
            subprocess.run(["git", "clone", "-q", flag, self.repo.as_uri(), str(clone)], check=True, capture_output=True)
            with self.assertRaises(SystemExit) as cm:
                self.run_main(repo=clone)
            self.assertIn(message, str(cm.exception.code))

    def test_offline_cache_too_old(self):
        for url, what in ((LATEST, "Zenodo index"), (RELEASES, "GitHub release list")):
            stale = self.scratch() / "cache"
            shutil.copytree(self.cache, stale)
            os.utime(Fetcher(stale).path(url), (0, 0))
            with self.assertRaises(SystemExit) as cm:
                self.run_main(cache=stale)
            self.assertIn("cached %s predates tag v1.1" % what, str(cm.exception.code))

    def test_refresh_after_deposit(self):
        cache, out = self.scratch() / "cache", self.scratch() / "q.bib"
        seed(cache, [(1, "1.0", git_out(self.repo, "rev-parse", "v1.0"))])
        with mock.patch("scripts.make_qmcpy_bib.download", side_effect=Fetcher(self.cache, offline=True).get) as download:
            doi = "https://doi.org/10.5281/zenodo.2}"
            for flags, link in (((), "tree/v1.1}"), (("--refresh",), doi), (("--offline",), doi)):
                self.assertEqual(self.run_main("--out", str(out), cache=cache, cache_flags=flags)[0], 0)
                self.assertIn(link, out.read_text(encoding="utf-8"))
                if not flags:
                    download.assert_not_called()
        release = Path(__file__).resolve().parents[1] / "docs/RELEASE.md"
        self.assertIn("make qmcpy_bib BIB_ARGS=--refresh", release.read_text(encoding="utf-8"))

    def test_group_refresh(self):
        d, people = self.scratch(), citation_approval(self.c3)
        people["decisions"]["software"]["*"].update(group="QMCPy", contributors=["Yuhan Ding"])
        cache, archive, zj, out = d / "cache", d / "archive", d / ".zenodo.json", d / "q.bib"
        cite, readme = d / "cite.bib", d / "README.md"
        readme.write_text(f"{README_START}\n{README_END}\n", encoding="utf-8")
        seed(cache, [])
        args = ("--out", str(out), "--cite-file", str(cite), "--readme", str(readme))
        self.assertEqual(self.run_main(*args, "--zenodo-json", str(zj), cache=cache, people=people)[0], 0)
        seed(archive, [(2, "1.1", self.c3)], json.loads(zj.read_text(encoding="utf-8")))
        with mock.patch("scripts.make_qmcpy_bib.download", side_effect=Fetcher(archive, offline=True).get):
            code, report = self.run_main(*args, "--strict", cache=cache, cache_flags=("--refresh",), people=people)
        self.assertEqual(code, 0, report)
        self.assertIn("author = {{QMCPy}}", cite.read_text(encoding="utf-8"))
        for path in (cite, readme):
            self.assertIn("https://doi.org/10.5281/zenodo.3964489", path.read_text(encoding="utf-8"))
        self.assertIn("https://doi.org/10.5281/zenodo.2}", out.read_text(encoding="utf-8"))

    def test_links_tagged_docs(self):
        folder = self.scratch() / "all"
        self.assertEqual(self.run_main("--release", "all", "--out", str(folder))[0], 0)
        self.assertIn("tree/v1.0/sphinx}", (folder / "qmcpy_v1.0.bib").read_text(encoding="utf-8"))
        self.assertIn(SITE + "/qmcpy/}", (folder / "qmcpy_v1.1.bib").read_text(encoding="utf-8"))
        self.assertIn("Candidate author lists", (folder / "qmcpy_v1.1.bib").read_text(encoding="utf-8"))

    @unittest.skipUnless(shutil.which("bibtex") and shutil.which("pdflatex"), "needs TeX")
    def test_combined_bib(self):
        d = self.scratch()
        args = ("--cite-file", str(d / "canonical.bib"), "--out", str(d / "release.bib"))
        self.assertEqual(self.run_main(*args, people=citation_approval(self.c3))[0], 0)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "cite_qmcpy.bib", d / "published.bib")
        latex = ["pdflatex", "-halt-on-error", "s.tex"]
        for sources in ("published", "canonical,release"):
            entries = "\n".join((d / (s + ".bib")).read_text(encoding="utf-8") for s in sources.split(","))
            package = r"\usepackage{url}" if r"\url{" in entries else ""
            (d / "s.tex").write_text("\\documentclass{article}\n%s\n\\begin{document}\\nocite{*}\\bibliographystyle{plain}"
                                     "\\bibliography{%s}\\end{document}\n" % (package, sources), encoding="utf-8")
            for command in (latex, ["bibtex", "s"], latex):
                subprocess.run(command, cwd=d, check=True, capture_output=True)
            self.assertNotIn("Warning", (d / "s.blg").read_text(encoding="utf-8"))
            self.assertEqual((d / "s.bbl").read_text(encoding="utf-8").count("\\bibitem"), len(bib_spans(entries)))
        self.assertIn(r"\usepackage{url}", CITE_NOTE)

    def test_zenodo_needs_approval(self):
        zj, out = self.scratch() / ".zenodo.json", self.scratch() / "q.bib"
        people = self.approval(self.c3, ["Sou-Cheng T. Choi", "Aleksei G. Sorokin"])
        unapproved = dict(people, decisions={})
        code, report = self.run_main("--zenodo-json", str(zj), "--out", str(out), people=unapproved)
        self.assertEqual((code, zj.exists(), out.exists()), (1, False, False))
        self.assertIn("record to approve", report)
        self.assertEqual(self.run_main("--zenodo-json", str(zj), "--all-contributors", "--out", str(out), people=people)[0], 0)
        names = [c["name"] for c in json.loads(zj.read_text(encoding="utf-8"))["creators"]]
        self.assertEqual(names, ["Choi, Sou-Cheng T.", "Sorokin, Aleksei G."])
        self.assertIn("Ding", out.read_text(encoding="utf-8"))

    def test_updates_cite_files(self):
        d = self.scratch()
        cite, readme = d / "cite.bib", d / "README.md"
        args = ("--cite-file", str(cite), "--readme", str(readme))
        cite.write_text(CITE, encoding="utf-8")
        readme.write_text("%s\n%s\n" % (README_START, README_END), encoding="utf-8")
        preview, people = d / "preview.bib", citation_approval(self.c3)
        software_only = dict(people, decisions={"software": people["decisions"]["software"]})
        for flag, target, pending in (("--cite-file", cite, software_only), ("--readme", readme, None)):
            with self.subTest(flag=flag):
                original = target.read_bytes()
                code, report = self.run_main(flag, str(target), "--out", str(preview), people=pending)
                self.assertEqual((code, target.read_bytes(), preview.exists()), (1, original, False))
                self.assertIn("not approved", report)
        self.assertEqual(self.run_main("--readme", str(readme), people=software_only)[0], 0)
        code, report = self.run_main(*args, "--all-contributors", people=people)
        text = cite.read_text(encoding="utf-8")
        self.assertEqual(code, 0)
        self.assertIn("@misc{QMCPy,\n  author = {Choi, Sou-Cheng T. and Sorokin, Aleksei G.}", text)
        self.assertIn(OTHER, text)
        self.assertIn(JOSS, text)
        self.assertIn(r"(versions 1.0 to 1.1)}," + "\n  howpublished = {Python software, Zenodo, \\url{https://doi.org/10.5281/zenodo.3964489}}", text)
        self.assertIn("\nSou-Cheng T. Choi and Aleksei G. Sorokin,\n", readme.read_text(encoding="utf-8"))
        self.assertNotIn("qmcpy_v1.1.bib", report)
        approved_readme = readme.read_bytes()
        self.assertEqual(self.run_main(*args, "--all-contributors", "--out", str(preview), people=people)[0], 0)
        self.assertEqual((cite.read_text(encoding="utf-8"), readme.read_bytes()), (text, approved_readme))
        self.assertIn("Ding, Yuhan", preview.read_text(encoding="utf-8").split("  title =", 1)[0])
        cite.write_text(CITE, encoding="utf-8")
        readme.write_text("no markers\n", encoding="utf-8")
        code, report = self.run_main(*args, people=people)
        self.assertEqual((code, cite.read_text(encoding="utf-8")), (1, CITE))
        with self.assertRaises(SystemExit):
            self.run_main("--release", "v1.0", "--cite-file", str(cite))

    def test_citation_drift(self):
        d = self.scratch()
        preview = self.scratch() / "preview.bib"
        cite, readme, zenodo = d / "cite.bib", d / "README.md", d / ".zenodo.json"
        cite.write_text(CITE, encoding="utf-8")
        readme.write_text(f"{README_START}\nold\n{README_END}\n", encoding="utf-8")
        before = cite.read_bytes(), readme.read_bytes()
        for change, why in (({"creators": ["Aleksei G. Sorokin", "Sou-Cheng T. Choi"]}, "creators differ"),
                            ({"commit": "0" * 40}, "not in this release's history"),
                            ({"commit": "HEAD"}, "full commit ID"), ({"commit": "v1.1"}, "full commit ID"),
                            ({"commit": self.c3[:8]}, "full commit ID")):
            people = citation_approval(self.c3)
            people["decisions"]["software"]["*"].update(change)
            for flags in (("--cite-file", str(cite)), ("--readme", str(readme)), ("--strict", "--out", str(preview)),
                          ("--zenodo-json", str(zenodo), "--out", str(d / "preview.bib"))):
                with self.subTest(change=change, flag=flags[0]):
                    preview.write_bytes(b"keep")
                    code, report = self.run_main(*flags, people=people)
                    self.assertEqual((code, cite.read_bytes(), readme.read_bytes()), (1, *before))
                    self.assertEqual(preview.read_bytes(), b"keep")
                    self.assertEqual(set(d.iterdir()), {cite, readme})
                    self.assertIn(why, report)

    def test_candidate_approval(self):
        clone = self.scratch() / "rc"
        subprocess.run(["git", "clone", "-q", self.repo.as_uri(), str(clone)], check=True, capture_output=True)
        rc = add_commit(clone, "Yuhan Ding", 4, {"b.py": "2"})
        people = self.approval(rc, ["Yuhan Ding", "Sou-Cheng T. Choi", "Aleksei G. Sorokin"])
        zj = clone / ".zenodo.json"
        args = ("--release", "HEAD", "--tag", "v1.2", "--zenodo-json", str(zj), "--out", str(self.scratch() / "q.bib"))
        self.assertEqual(self.run_main(*args, repo=clone, people=people)[0], 0)
        metadata = add_commit(clone, "Aleksei G. Sorokin", 5, {
            ".zenodo.json": zj.read_text(encoding="utf-8"), "cite_qmcpy.bib": "x", "README.md": "x"})
        # Merging into the older release branch must retain the approved source.
        for options, expected in ((("-s", "ours"), 1), ((), 0)):
            git_out(clone, "checkout", "-q", "--detach", self.c3)
            git_out(clone, "-c", "user.name=Release", "-c", "user.email=release@example.org", "-c", "commit.gpgsign=false",
                    "merge", "--no-ff", "-qm", "release", *options, metadata)
            self.assertEqual(self.run_main(*args, repo=clone, people=people)[0], expected)
        for day, value in ((6, "3"), (7, "2")):
            add_commit(clone, "Aleksei G. Sorokin", day, {"b.py": value})
            code, report = self.run_main(*args, repo=clone, people=people)
            self.assertEqual(code, 1)
            self.assertIn("change b.py", report)


if __name__ == "__main__":
    unittest.main()
