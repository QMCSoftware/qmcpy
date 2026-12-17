#!/usr/bin/env python3
"""Write BibTeX entries, with full author lists, for the QMCPy software, docs, blog, and website.

Run from a QMCPy checkout with its full history and tags (rules in docs/citing.md):

    make qmcpy_bib                                    # updates cite_qmcpy.bib and the README citation
    python scripts/make_qmcpy_bib.py                  # latest release, writes qmcpy_v2.4.bib
    python scripts/make_qmcpy_bib.py --release v2.3   # one release
    python scripts/make_qmcpy_bib.py --release all    # one file per release, in qmcpy_bib/
    python scripts/make_qmcpy_bib.py --release HEAD --tag v2.5 --zenodo-json .zenodo.json

The last form treats a commit as the release candidate for v2.5 and writes .zenodo.json only if
the people file holds the maintainers' approval of that commit and its creators.

Sources: the release's Zenodo version, the git history and package metadata of the release tag,
GitHub's release list, and the blog bylines at qmcsoftware.org. The people file
(scripts/qmcpy_people.json) names GitHub handles, merges duplicate accounts, and records the
maintainers' decisions, one record per product and release. Raw responses are cached, so runs
repeat and can run offline. Nothing is written unless every requested output passes its checks.
Standard library only.
"""
import argparse
import hashlib
import html
import http.client
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZENODO = "https://zenodo.org/api/records"
CONCEPT = "3964489"
LATEST = "%s/%s/versions/latest" % (ZENODO, CONCEPT)
GITHUB = "QMCSoftware/qmcpy"
RELEASES = "https://api.github.com/repos/%s/releases?per_page=100" % GITHUB
SITE = "https://qmcsoftware.org"
KEYS = {"software": "QMCPy2020a", "docs": "QMCPyDocs", "blog": "QMCBlog", "website": "QMCPyWebsite"}
CITE_KEYS = {p: "QMCPy" if p == "software" else key + "Canonical" for p, key in KEYS.items()}
FIRST_VERSION = "1.0"  # the cite file's software entry names versions 1.0 to the newest (maintainers' choice)
CITE_NOTE = ("% make qmcpy_bib uses the approvals in scripts/qmcpy_people.json (docs/citing.md).\n"
             r"% Load \usepackage{url} or hyperref for entries containing \url.")
JOSS = """@article{Sorokin2026,
  Author = {
    Aleksei G. Sorokin and
    Fred J. Hickernell and
    Sou-Cheng T. Choi and
    Jagadeeswaran Rathinavel and
    Pieterjan Robbe and
    Aadit Jain},
  Title = {{QMCPy}: A {P}ython {F}ramework for ({Q}uasi-){M}onte {C}arlo {A}lgorithms},
  Journal = {Journal of Open Source Software},
  Publisher = {The Open Journal},
  Volume = {11},
  Number = {117},
  Pages = {9705},
  Year = {2026},
  Doi = {10.21105/joss.09705},
  Url = {https://doi.org/10.21105/joss.09705},
}
"""
README_START = "<!-- software citation: written by make qmcpy_bib -->"
README_END = "<!-- end of software citation -->"
ENTRY = re.compile(r"^@\w+\s*\{\s*([^,\s]+)\s*,", re.M)
FIELDS = {"software": ("add", "contributors", "group"), "docs": ("add", "contributors", "group"),
          "blog": ("add", "contributors", "group", "count_editors"),
          "website": ("add", "contributors", "group", "webmasters")}
OPTIONAL = ("first", "commit", "creators", "approved_by")
LISTS = ("add", "contributors", "first", "creators", "approved_by")
APPROVAL_FILES = {".zenodo.json", "scripts/qmcpy_people.json", "cite_qmcpy.bib", "README.md"}
NOREPLY = re.compile(r"^(?:\d+\+)?([^@]+)@users\.noreply\.github\.com$", re.I)
VERSION = re.compile(r"(\d+(?:\.\d+)+(?:-[A-Za-z]+)?)")
TRAILER = re.compile(r"^\s*(.*?)\s*<([^>]*)>\s*$")
LOG_FORMAT = "%H%x1f%an%x1f%ae%x1f%(trailers:key=Co-authored-by,valueonly,separator=%x1e)%x1d"
TEX = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
       "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}


# ---- fetching ----

def download(url, tail=None):
    """Bytes at url (only the last `tail` bytes if given). Falls back to curl if urllib fails."""
    headers = {"User-Agent": "qmcpy-bib-script"}
    if tail:
        headers["Range"] = "bytes=-%d" % tail
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            return r.read()
    except (http.client.IncompleteRead, urllib.error.URLError, ConnectionError, TimeoutError):
        if not shutil.which("curl"):
            raise
        cmd = ["curl", "-sfL", "--max-time", "120", "-A", headers["User-Agent"]]
        if tail:
            cmd += ["-r", "-%d" % tail]
        return subprocess.run(cmd + [url], check=True, capture_output=True).stdout


class Fetcher:
    """Downloads through a cache folder, so that runs repeat and can run offline."""

    def __init__(self, cache=None, offline=False, refresh=False):
        self.cache, self.offline, self.refresh = cache, offline, refresh

    def path(self, url, tail=None):
        if not self.cache:
            return None
        return Path(self.cache) / hashlib.sha256(("%s %s" % (url, tail)).encode()).hexdigest()[:32]

    def cached_at(self, url):
        """When url's cached copy was saved (seconds since the epoch), or None."""
        p = self.path(url)
        return p.stat().st_mtime if p and p.exists() else None

    def get(self, url, tail=None, fresh=False):
        """url's bytes. `fresh` fetches again, when online, an index that a new release changes."""
        path = self.path(url, tail)
        if path and path.exists() and not self.refresh and not (fresh and not self.offline):
            return path.read_bytes()
        if self.offline:
            raise SystemExit("offline, and not in the cache: " + url)
        data = download(url, tail)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data

    def json(self, url, fresh=False):
        return json.loads(self.get(url, fresh=fresh))


# ---- names and people ----

def flip(name):
    """'Family, Given' to 'Given Family'."""
    name = name.strip()
    if "," in name:
        family, given = [x.strip() for x in name.split(",", 1)]
        return (given + " " + family).strip()
    return name


class People:
    """The people file: aliases, one person under several spellings, bots, approvers, and decisions."""

    def __init__(self, data):
        self.data = data
        self.aliases = {k.casefold(): v for k, v in data.get("aliases", {}).items()}
        self.same = {n.casefold(): g[0] for g in data.get("same_person", []) for n in g}
        self.bots = {n.casefold() for n in data.get("not_people", [])}
        self.webmasters = data.get("webmasters", [])
        self.approvers = data.get("approvers", {})
        self.decisions = data.get("decisions", {})
        self.family_names = data.get("family_names", {})
        self.unaliased = set()

    def is_bot(self, name, email=""):
        n = name.strip().casefold()
        return (n in self.bots or n.endswith("[bot]") or n.startswith("copilot")
                or "[bot]" in email or email.lower().endswith("@anthropic.com"))

    def name(self, raw, email=""):
        """Printed name for a git, Zenodo, or byline name, or None for a bot or AI tool."""
        if not raw.strip() or self.is_bot(raw, email):
            return None
        handle = NOREPLY.match(email or "")
        for cand in (raw.strip(), flip(raw), handle.group(1) if handle else ""):
            if cand and cand.casefold() in self.aliases:
                return self.aliases[cand.casefold()]
        printed = flip(raw)
        if " " not in printed:
            self.unaliased.add(printed)
        return printed

    def key(self, name):
        """One key per person, so that duplicates merge."""
        return self.same.get(name.casefold(), name).casefold()

    def family(self, name):
        return self.family_names.get(name) or name.split()[-1]

    def decision(self, product, tag):
        """The one record that decides a product for a release: the release's own, else the product's "*"."""
        table = self.decisions.get(product, {})
        return table[tag] if tag in table else table.get("*", {})

    def listed(self, product, tag, field):
        """Printed names under one field of the deciding record."""
        return dedupe([self.name(x) for x in self.decision(product, tag).get(field) or []], self)

    def check(self):
        """Problems with the shape of the approvers and decision records."""
        out = ["top-level %r is now a field of each record under decisions" % k
               for k in ("add", "contributors", "group") if k in self.data]
        out += ["approvers.%s must be a list" % p for p, v in self.approvers.items() if not isinstance(v, list)]
        for product, table in self.decisions.items():
            if product not in FIELDS:
                out.append("decisions.%s: unknown product" % product)
                continue
            for tag, rec in table.items():
                where = "decisions.%s.%s" % (product, tag)
                if not isinstance(rec, dict):
                    out.append(where + " must be a record")
                    continue
                for f, v in rec.items():
                    if f not in FIELDS[product] + OPTIONAL:
                        out.append("%s.%s: unknown field" % (where, f))
                    elif f in LISTS and not isinstance(v, list):
                        out.append("%s.%s must be a list" % (where, f))
                    elif f == "group" and v is not None and not isinstance(v, str):
                        out.append("%s.group must be a name or null" % where)
                    elif f in ("count_editors", "webmasters") and not isinstance(v, bool):
                        out.append("%s.%s must be true or false" % (where, f))
                    elif f == "commit" and not isinstance(v, str):
                        out.append("%s.commit must be a commit ID" % where)
        return out


def dedupe(names, people):
    seen, out = set(), []
    for n in names:
        if n and people.key(n) not in seen:
            seen.add(people.key(n))
            out.append(n)
    return out


def by_family(names, people):
    return sorted(names, key=lambda n: (people.family(n).casefold(), n.casefold()))


def by_commits(names, stats, people):
    return sorted(names, key=lambda n: (-stats.get(people.key(n), {}).get("commits", 0),
                                        people.family(n).casefold(), n.casefold()))


def split_byline(byline, count_editors=False):
    """Names in a byline: 'A, B, and C', 'A and B', 'A (with edits by B)'."""
    editors = re.findall(r"\(\s*with edits by\s+([^)]*)\)", byline, re.I)
    text = re.sub(r"\([^)]*\)", " ", byline)
    if count_editors:
        text = ", ".join([text] + editors)
    parts = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# ---- decisions and approval ----

def decision_problems(rec, product, approvers):
    """What a product's record still lacks: undecided fields, and approval by a named approver."""
    out = []
    missing = [f for f in FIELDS[product] if f not in rec]
    if missing:
        out.append("undecided " + ", ".join(missing))
    by = {h.casefold() for h in rec.get("approved_by") or []}
    allowed = {h.casefold() for h in approvers}
    if not by:
        out.append("not approved")
    elif not allowed:
        out.append("no approvers named")
    elif by - allowed:
        out.append("approved by %s, not named as approvers" % ", ".join(sorted(by - allowed)))
    return out


def approval_problems(rec, approvers, changed, names):
    """Why a software record does not approve publishing these names as creators from this release's commit.

    `changed` lists the files changed since the record's commit, or is None when that commit is
    missing or not in the release's history."""
    out = decision_problems(rec, "software", approvers)
    if not rec.get("commit"):
        out.append("no approved release-candidate commit")
    elif changed is None:
        out.append("approval requires a full commit ID (%s is invalid or not in this release's history)" % rec["commit"])
    elif set(changed) - APPROVAL_FILES:
        out.append("commits after the approved %s change %s" % (rec["commit"][:8], ", ".join(sorted(set(changed) - APPROVAL_FILES))))
    if rec.get("creators") != names:
        out.append("the approved creators differ from the list computed now")
    return out


def finish(names, people, product, tag):
    """Apply a record's contributors (moved out) and `first` (put in front, in that order)."""
    out = {people.key(n) for n in people.listed(product, tag, "contributors")}
    names = [n for n in dedupe(names, people) if people.key(n) not in out]
    first = [people.key(n) for n in people.listed(product, tag, "first")]
    head = [n for k in first for n in names if people.key(n) == k]
    return head + [n for n in names if people.key(n) not in set(first)]


# ---- git ----

def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo)] + list(args), check=True,
                          capture_output=True, text=True).stdout


def release_tags(repo):
    """Release tags, oldest first."""
    return [t for t in git(repo, "tag", "--list", "v*", "--sort=creatordate").split() if VERSION.search(t)]


def history_problem(repo, tags):
    """Why this checkout cannot give correct author counts, or None."""
    try:
        shallow = git(repo, "rev-parse", "--is-shallow-repository").strip() == "true"
    except subprocess.CalledProcessError:
        return "%s is not a git checkout" % repo
    if shallow:
        return "%s is a shallow clone, so commit counts would be short. Run: git fetch --unshallow --tags" % repo
    if not tags:
        return "%s has no release tags (v*). Run: git fetch --tags" % repo
    return None


def approved_base(repo, rec, head):
    """The commit whose history counts, and the files changed since the record's commit.

    With an approved commit that `head` extends only by APPROVAL_FILES, counting stops at that
    commit. The file list is None unless the record gives a full commit ID in head's history."""
    if not rec.get("commit"):
        return head, None
    try:
        approved = git(repo, "rev-parse", "--verify", rec["commit"] + "^{commit}").strip()
    except subprocess.CalledProcessError:
        return head, None
    if rec["commit"].lower() != approved:
        return head, None
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", approved, head],
                      capture_output=True, check=False).returncode:
        return head, None
    history = f"{approved}..{head}"
    changed = set(git(repo, "log", "--format=", "--name-only", "--no-renames", "-c", history).splitlines())
    # A merge may take a file verbatim from another parent. Compare its result to the approved tree.
    for merge in git(repo, "rev-list", "--ancestry-path", "--merges", history).splitlines():
        changed.update(git(repo, "diff", "--name-only", "--no-renames", approved, merge).splitlines())
    return (head if changed - APPROVAL_FILES else approved), sorted(changed)


def parse_log(text, people):
    """Commits per person: authored, co-authored (Co-authored-by), and both counted once."""
    stats = {}

    def credit(raw, email, sha, kind):
        n = people.name(raw, email)
        if n:
            s = stats.setdefault(people.key(n), {"name": n, "authored": set(), "coauthored": set()})
            s[kind].add(sha)

    for rec in text.split("\x1d"):
        fields = rec.strip("\n").split("\x1f")
        if len(fields) < 3 or not fields[0].strip():
            continue
        sha = fields[0].strip()
        credit(fields[1], fields[2], sha, "authored")
        for t in (fields[3] if len(fields) > 3 else "").split("\x1e"):
            m = TRAILER.match(t)
            if m:
                credit(m.group(1), m.group(2), sha, "coauthored")
    for s in stats.values():
        s["commits"] = len(s["authored"] | s["coauthored"])
    return stats


def package_authors(repo, ref):
    """Authors in the pyproject.toml at ref, or else in its setup.py."""
    for path, pattern in (("pyproject.toml", r"^authors\s*=\s*\[(.*?)\]"), ("setup.py", r"\bauthor\s*=\s*['\"]([^'\"]+)['\"]")):
        try:
            text = git(repo, "show", "%s:%s" % (ref, path))
        except subprocess.CalledProcessError:
            continue
        m = re.search(pattern, text, re.S | re.M)
        if m and path == "pyproject.toml":
            return re.findall(r'name\s*=\s*"([^"]+)"', m.group(1))
        if m:
            return [n for n in re.split(r"\s*,\s*|\s+and\s+", m.group(1)) if n]
    return []


# ---- Zenodo and GitHub ----

def zip_commit(tail):
    """Commit ID in a GitHub ZIP's archive comment, from the file's last bytes."""
    i = tail.rfind(b"PK\x05\x06")
    if i < 0 or len(tail) < i + 22:
        return None
    n = int.from_bytes(tail[i + 20:i + 22], "little")
    comment = tail[i + 22:i + 22 + n].decode("ascii", "replace").strip()
    return comment if re.fullmatch(r"[0-9a-f]{40}", comment) else None


def own_version(dep):
    md = dep["metadata"]
    m = VERSION.search(md.get("version") or "") or VERSION.search(md.get("title") or "")
    return m.group(1) if m else None


def primary_zip(dep):
    """The deposit's ZIP. With several, the one named for the deposit's own version."""
    zips = [f for f in dep.get("files", []) if f["key"].lower().endswith(".zip")]
    if len(zips) == 1:
        return zips[0]
    v = own_version(dep)
    named = [f for f in zips if v and re.search(r"(?<!\d)(?<!\d\.)%s(?!\.?\d)" % re.escape(v), Path(f["key"]).name)]
    return named[0] if len(named) == 1 else None


def labels(dep):
    """The versions that a deposit's ZIP name, version field, and title name."""
    f, md = primary_zip(dep), dep["metadata"]
    out = {}
    for what, text in (("ZIP", Path(f["key"]).name if f else ""), ("version field", md.get("version") or ""),
                       ("title", md.get("title") or "")):
        m = VERSION.search(text)
        if m:
            out[what] = m.group(1)
    return out


def stale_index(fetch, tag_times, url=LATEST):
    """The newest tag made after the cached copy of an index (Zenodo's by default) was saved, or None."""
    saved = fetch.cached_at(url)
    late = [t for t, when in tag_times.items() if saved is not None and when > saved]
    return max(late, key=tag_times.get) if late else None


def zenodo_deposits(fetch, fresh=False):
    latest = fetch.json(LATEST, fresh)
    deps, page = [], 1
    while True:
        d = fetch.json("%s/%s/versions?size=25&page=%d" % (ZENODO, latest["id"], page), fresh)
        total = d["hits"]["total"]
        total = total if isinstance(total, int) else total.get("value", 0)
        deps += d["hits"]["hits"]
        if not d["hits"]["hits"] or len(deps) >= total:
            break
        page += 1
    for dep in deps:
        f = primary_zip(dep)
        dep["_zip"] = Path(f["key"]).name if f else None
        if f:
            url = f.get("links", {}).get("self") or "%s/%s/files/%s/content" % (ZENODO, dep["id"], urllib.parse.quote(f["key"]))
            dep["_commit"] = zip_commit(fetch.get(url, tail=4096))
    return deps


def match_deposits(tags, commits, deps):
    """Deposits per tag (newest first), and the deposits left unmatched, with the reason.

    An archive commit decides, and every version that the ZIP name, version field, or title names
    must agree with it. Only a deposit whose ZIP has no commit ID matches by version field, then title."""
    found, unmatched = {t: [] for t in tags}, []
    for dep in deps:
        md, commit = dep["metadata"], dep.get("_commit")
        named = labels(dep)
        if commit:
            tagged = [t for t in tags if commits[t] == commit]
            hit = [t for t in tagged if all(t.lstrip("v") == v for v in named.values())]
            if hit:
                found[hit[0]].append((dep, "archive commit"))
            elif tagged:
                wrong = " and ".join("its %s names %s" % kv for kv in named.items() if kv[1] != tagged[0].lstrip("v"))
                unmatched.append((dep, "its archive commit %s is %s's, but %s" % (commit[:8], tagged[0], wrong)))
            else:
                unmatched.append((dep, "its archive commit %s is no release tag's commit" % commit[:8]))
            continue
        hit, how = [t for t in tags if md.get("version") in (t, t.lstrip("v"))], "version field"
        if not hit:
            hit = [t for t in tags if t.lstrip("v") == named.get("version field")]
        if not hit:
            hit, how = [t for t in tags if t.lstrip("v") == named.get("title")], "title"
        if not hit:
            unmatched.append((dep, "its ZIP has no commit ID, and neither its version field nor its title names a release tag"))
        for t in hit:
            found[t].append((dep, how))
    for t in found:
        found[t].sort(key=lambda p: p[0]["metadata"].get("publication_date", ""), reverse=True)
    return found, unmatched


def github_releases(fetch, fresh=False):
    try:
        data = fetch.json(RELEASES, fresh)
    except (SystemExit, OSError, ValueError, subprocess.CalledProcessError) as e:
        print("warning: no GitHub release list (%s)" % e, file=sys.stderr)
        return {}
    return {r["tag_name"]: r for r in data if isinstance(r, dict) and "tag_name" in r}


def blog_posts(fetch):
    listings = fetch.json(SITE + "/listings.json")
    items = next((L.get("items", []) for L in listings if L.get("listing") == "/blogs/index.html"), [])
    posts = []
    for path in items:
        page = fetch.get(SITE + path).decode("utf-8", "replace")
        bylines = [html.unescape(b) for b in re.findall(r'<meta\s+name="author"\s+content="([^"]*)"', page)]
        date = re.search(r'<meta\s+name="dcterms\.date"\s+content="([^"]*)"', page)
        posts.append({"path": path, "bylines": bylines, "date": date.group(1) if date else ""})
    return posts


# ---- author lists ----

def creators(dep, group=None):
    """A group deposit lists the individual names under contributors."""
    def names(field):
        return [c.get("name") or c.get("person_or_org", {}).get("name", "") for c in dep["metadata"].get(field, [])]
    listed = names("creators")
    if group and listed == [group]:
        return names("contributors") or None  # Use the release history if Zenodo lists only the group.
    return listed


def software_authors(rel, people, order="commits", all_contributors=False):
    stats, tag = rel["stats"], rel["tag"]
    contributors = by_commits([s["name"] for s in stats.values()], stats, people)
    group = people.decision("software", tag).get("group")
    listed = creators(rel["zenodo"], group) if rel["zenodo"] else None
    base = dedupe([people.name(c) for c in listed], people) if listed is not None else contributors
    extra = [people.name(a) for a in rel["package_authors"]] + people.listed("software", tag, "add")
    if all_contributors:
        extra += contributors
    names = dedupe(base + extra, people)
    if order == "commits":
        names = by_commits(names, stats, people)
    else:
        first = {people.key(n) for n in base}
        names = [n for n in names if people.key(n) in first] + by_family([n for n in names if people.key(n) not in first], people)
    return finish(names, people, "software", tag)


def docs_authors(rel, software, people):
    tag = rel["tag"]
    have = {people.key(n) for n in software}
    others = [s["name"] for s in rel["stats"].values()] + people.listed("docs", tag, "add")
    others = [n for n in dedupe(others, people) if people.key(n) not in have]
    return finish(software + by_family(others, people), people, "docs", tag)


def blog_authors(posts, people, count_editors=False, tag=None):
    counts, names = {}, {}
    for p in posts:
        here = [people.name(raw) for b in p["bylines"] for raw in split_byline(b, count_editors)]
        for n in dedupe(here, people):
            counts[people.key(n)] = counts.get(people.key(n), 0) + 1
            names.setdefault(people.key(n), n)
    for n in people.listed("blog", tag, "add"):
        counts.setdefault(people.key(n), 0)
        names.setdefault(people.key(n), n)
    order = sorted(names.values(), key=lambda n: (-counts[people.key(n)], people.family(n).casefold(), n.casefold()))
    return finish(order, people, "blog", tag), counts


def website_authors(docs, blog, people, tag=None):
    have = {people.key(n) for n in docs}
    rest = dedupe(by_family([n for n in blog + people.listed("website", tag, "add") if people.key(n) not in have], people), people)
    have |= {people.key(n) for n in rest}
    webmasters = []
    if people.decision("website", tag).get("webmasters", True):
        webmasters = dedupe([n for n in (people.name(w) for w in people.webmasters) if n and people.key(n) not in have], people)
    return finish(docs + rest + webmasters, people, "website", tag)


# ---- BibTeX ----

def tex(s):
    return "".join(TEX.get(c, c) for c in s)


def initials(given):
    """'Sou-Cheng T.' to 'S.-C. T.'."""
    return " ".join("-".join(p[0] + "." for p in w.split("-") if p) for w in given.split())


def bib_name(name, people, short=False, renames=None):
    if renames and name in renames:
        return renames[name]
    family = people.family(name)
    given = name[:-len(family)].strip() if name.endswith(family) else ""
    if short:
        given = initials(given)
    family = "{%s}" % tex(family) if " " in family else tex(family)
    return "%s, %s" % (family, tex(given)) if given else family


def bib_entry(key, authors, title, howpublished, year):
    fields = [("author", " and ".join(authors)), ("title", title), ("howpublished", howpublished), ("year", str(year))]
    return "@misc{%s,\n%s\n}\n" % (key, ",\n".join("  %s = {%s}" % f for f in fields))


def authors_field(entry, tag, names, people, args, renames):
    group = people.decision(entry, tag).get("group")
    if group:
        return ["{%s}" % tex(group)]
    return [bib_name(n, people, args.initials, renames) for n in names]


# ---- one release ----

def build_release(tag, repo, people, commits, found, gh, newest=None, is_tag=True):
    """A release's data. For a release candidate (is_tag False), `tag` is the tag it will get."""
    head = commits[tag]
    cut, changed = approved_base(repo, people.decision("software", tag), head)
    ref = tag if is_tag else head
    stats = parse_log(git(repo, "log", cut, "--no-merges", "--format=" + LOG_FORMAT), people)
    deps = found.get(tag, [])
    rel = {"tag": tag, "commit": head, "cut": cut, "changed": changed, "version": tag.lstrip("v"), "stats": stats,
           "package_authors": package_authors(repo, cut), "zenodo": deps[0][0] if deps else None,
           "how": deps[0][1] if deps else None, "others": [d for d, _ in deps[1:]], "github": gh.get(tag)}
    if rel["zenodo"]:
        rel["date"] = rel["zenodo"]["metadata"].get("publication_date", "")
        rel["link"] = "https://doi.org/" + rel["zenodo"]["doi"]
    elif rel["github"]:
        rel["date"] = (rel["github"].get("published_at") or "")[:10]
        rel["link"] = rel["github"].get("html_url")
    else:
        rel["date"] = git(repo, "log", "-1", "--format=%cs", head).strip()
        rel["link"] = "https://github.com/%s/tree/%s" % (GITHUB, ref)
    folder = next((d for d in ("docs", "sphinx") if d in git(repo, "ls-tree", "--name-only", cut).split()), "")
    rel["docs_link"] = (SITE + "/qmcpy/" if tag == newest
                        else ("https://github.com/%s/tree/%s/%s" % (GITHUB, ref, folder)).rstrip("/"))
    return rel


def render(rel, people, args, renames, posts=None):
    """Entry fields (authors, title, howpublished, year) by product, software authors, report lines, and open
    decisions for one release (blog and website only with posts)."""
    tag = rel["tag"]
    software = software_authors(rel, people, args.order, args.all_contributors)
    docs = docs_authors(rel, software, people)
    year = rel["date"][:4]
    where = "Zenodo, " if rel["zenodo"] else ""
    fields = {"software": (authors_field("software", tag, software, people, args, renames),
                           r"{QMCPy}: A Quasi-{M}onte {C}arlo {P}ython Library (version %s)" % tex(rel["version"]),
                           r"Python software, %s\url{%s}" % (where, rel["link"]), year),
              "docs": (authors_field("docs", tag, docs, people, args, renames),
                       r"{QMCPy} Documentation (version %s)" % tex(rel["version"]), r"\url{%s}" % rel["docs_link"], year)}
    report = report_release(rel, software, docs, people)
    if posts is not None:
        editors = args.count_editors or people.decision("blog", tag).get("count_editors", False)
        blog, counts = blog_authors(posts, people, editors, tag)
        website = website_authors(docs, blog, people, tag)
        last = max([p["date"][:4] for p in posts if p["date"]] or [year])
        fields["blog"] = (authors_field("blog", tag, blog, people, args, renames),
                          r"{QMCPy} Blogs", r"\url{%s/blogs/}" % SITE, last)
        fields["website"] = (authors_field("website", tag, website, people, args, renames),
                             r"{QMCPy} Website", r"\url{%s/}" % SITE, max(last, year))
        have = {people.key(n) for n in docs}
        report.append("  blog %d (from %d posts), website %d" % (len(blog), len(posts), len(website)))
        only = ["%s (%d post%s)" % (n, counts[people.key(n)], "" if counts[people.key(n)] == 1 else "s") for n in blog if people.key(n) not in have]
        if only:
            report.append("  blog authors who are not docs authors: " + ", ".join(only))
    open_ = {}
    for p in fields:
        why = decision_problems(people.decision(p, tag), p, people.approvers.get(p, []))
        if why:
            open_[p] = why
            report.append("  %s decisions for %s: %s" % (p, tag, ", ".join(why)))
    return fields, software, report, open_


# ---- cite_qmcpy.bib and README ----

def cite_entries(fields, rel, first):
    """The cite file's entries: the JOSS paper, then the products. The software entry, key QMCPy, cites the concept
    DOI for versions `first` to this one."""
    authors, _, _, year = fields["software"]
    fields = dict(fields, software=(authors, r"{QMCPy}: A Quasi-{M}onte {C}arlo {P}ython Library (versions %s to %s)"
                                    % (tex(first), tex(rel["version"])),
                                    r"Python software, Zenodo, \url{https://doi.org/10.5281/zenodo.%s}" % CONCEPT, year))
    return dict({"Sorokin2026": JOSS}, **{CITE_KEYS[p]: bib_entry(CITE_KEYS[p], *f) for p, f in fields.items()})


def bib_spans(text):
    """(key, start, end) of each entry in a .bib text, `end` just past its closing brace."""
    spans = []
    for m in ENTRY.finditer(text):
        depth, i = 0, text.index("{", m.start())
        for j in range(i, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                spans.append((m.group(1), m.start(), j + 1))
                break
        else:
            raise ValueError("entry %s has unbalanced braces" % m.group(1))
    return spans


def update_bib(text, entries):
    """Replace the entries whose keys are in `entries`, append the others, and keep the rest of `text` as it is."""
    left, parts, last = dict(entries), [], 0
    for key, start, end in bib_spans(text):
        if key in left:
            parts += [text[last:start], left.pop(key).rstrip("\n")]
            last = end
    body = ("".join(parts) + text[last:]).strip("\n")
    if CITE_NOTE not in body:
        body = CITE_NOTE + ("\n\n" + body if body else "")
    return body + "\n" + "".join("\n" + e for e in left.values())


def readme_citation(names, rel, first, year):
    who = " and ".join(names) if len(names) < 3 else "%s, and %s" % (", ".join(names[:-1]), names[-1])
    return ("~~~\n%s,\nQMCPy: A Quasi-Monte Carlo Python Library (versions %s to %s). Zenodo, %s.\n"
            "https://doi.org/10.5281/zenodo.%s\n~~~\n" % (who, first, rel["version"], year, CONCEPT))


def update_readme(text, citation):
    """Replace the lines between README_START and README_END."""
    start, end = text.find(README_START), text.find(README_END)
    if start < 0 or end < start:
        raise ValueError("it lacks the lines %s and %s" % (README_START, README_END))
    return text[:start + len(README_START)] + "\n" + citation + text[end:]


def report_release(rel, software, docs, people):
    z = rel["zenodo"]
    lines = ["%s (%s): %s" % (rel["tag"], rel["commit"][:8],
             "Zenodo %s, matched by %s%s" % (z["doi"], rel["how"], ", archive " + z["_zip"] if z.get("_zip") else "") if z
             else "no Zenodo version, so the authors come from the history (%s)" % rel["link"])]
    if rel["cut"] != rel["commit"]:
        lines.append("  commits counted up to the approved commit %s" % rel["cut"][:8])
    for d in rel["others"]:
        lines.append("  also %s (%s), not used" % (d["doi"], d["metadata"].get("publication_date", "")))
    if z:
        links = [r.get("identifier", "") for r in z["metadata"].get("related_identifiers", [])]
        wrong = [l for l in links if "/tree/" in l and not l.endswith("/tree/" + rel["tag"])]
        if wrong:
            lines.append("  its GitHub link names another tag: " + ", ".join(wrong))
        merged = {}
        for c in creators(z, people.decision("software", rel["tag"]).get("group")) or []:
            n = people.name(c)
            if n:
                merged.setdefault(people.key(n), (n, []))[1].append(c)
        for n, raws in merged.values():
            if len(raws) > 1 or raws[0] != n:
                lines.append("  merged: %s <- %s" % (n, ", ".join(raws)))
    lines.append("  software %d, docs %d" % (len(software), len(docs)))
    stats, have = rel["stats"], {people.key(n) for n in software}
    missing = ["%s (%d commit%s%s)" % (s["name"], s["commits"], "" if s["commits"] == 1 else "s",
               ", co-author only" if not s["authored"] else "") for k, s in stats.items() if k not in have]
    if missing:
        lines.append("  in the history but not software authors: " + ", ".join(sorted(missing)))
    none = [n for n in software if people.key(n) not in stats]
    if none:
        lines.append("  software authors with no commits: " + ", ".join(none))
    return lines


def zenodo_json(rec, people):
    """Zenodo metadata from an approved software record: its creators (or its group) and contributors."""
    def plain(n):
        return "%s, %s" % (people.family(n), n[:-len(people.family(n))].strip())
    named = list(rec["creators"])
    have = {people.key(n) for n in named}
    others = [n for n in dedupe([people.name(x) for x in rec.get("contributors") or []], people) if people.key(n) not in have]
    if rec.get("group"):
        return {"upload_type": "software", "creators": [{"name": rec["group"]}],
                "contributors": [{"name": plain(n), "type": "Other"} for n in named + others]}
    return {"upload_type": "software", "creators": [{"name": plain(n)} for n in named],
            "contributors": [{"name": plain(n), "type": "Other"} for n in others]}


def proposal(rec, rel, creators_):
    """A software record for the maintainers to approve: its decisions, the commit, and the creators computed now."""
    out = {f: rec.get(f, None if f == "group" else []) for f in FIELDS["software"]}
    if rec.get("first"):
        out["first"] = rec["first"]
    out.update(commit=rel["cut"], creators=creators_, approved_by=[])
    return out


def is_publication_path(path, publications):
    """Check for aliases even before either output exists."""
    path = path.resolve()
    if path in publications:
        return True
    if path.exists():
        return any(p.exists() and path.samefile(p) for p in publications)
    if not any(str(path).casefold() == str(p).casefold() for p in publications):
        return False
    # Only ambiguous new names need a case check on the destination filesystem.
    parent = next(p for p in path.parents if p.is_dir())
    try:
        with tempfile.NamedTemporaryFile(dir=parent, prefix=".qmcpy-") as tmp:
            probe = Path(tmp.name)
            return probe.with_name(probe.name.upper()).exists()
    except OSError:
        return True  # Do not risk overwriting a publication if the check fails.


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="Rules: docs/citing.md")
    ap.add_argument("--release", default="latest",
                    help="a release tag such as v2.4, latest (default), all, or a release-candidate commit (with --tag)")
    ap.add_argument("--tag", help="the tag that the release-candidate commit will get, such as v2.5")
    ap.add_argument("--out", help="output .bib file, or folder with --release all (default qmcpy_<tag>.bib, or qmcpy_bib/)")
    ap.add_argument("--repo", default=str(HERE.parent), help="QMCPy git checkout (default: the one with this script)")
    ap.add_argument("--people", default=str(HERE / "qmcpy_people.json"), help="people file")
    ap.add_argument("--cache", help="folder for raw responses (default <repo>/.cache/qmcpy_bib)")
    ap.add_argument("--offline", action="store_true", help="use only cached responses")
    ap.add_argument("--refresh", action="store_true", help="fetch again and update the cache")
    ap.add_argument("--order", choices=["commits", "zenodo"], default="commits",
                    help="software order: by commits in the tag (default), or Zenodo's order")
    ap.add_argument("--all-contributors", action="store_true", help="add every commit author and co-author of the tag to the software entry")
    ap.add_argument("--initials", action="store_true", help="abbreviate given names (S.-C. T. Choi)")
    ap.add_argument("--rename", action="append", default=[], metavar="OLD=NEW", help="print a name differently, e.g. as a macro")
    ap.add_argument("--count-editors", action="store_true", help='count "with edits by" in bylines as blog authors')
    ap.add_argument("--strict", action="store_true",
                    help="require approved decisions, commit and creator order, aliases for handles, and matched Zenodo versions")
    ap.add_argument("--zenodo-json", metavar="PATH",
                    help="also write the approved Zenodo creators of the newest requested release (.zenodo.json)")
    ap.add_argument("--cite-file", metavar="PATH",
                    help="update the approved entries for the newest release in cite_qmcpy.bib or another .bib file")
    ap.add_argument("--readme", metavar="PATH", help="update the software citation between the markers of this file (README.md)")
    args = ap.parse_args(argv)

    repo = Path(args.repo)
    people = People(json.loads(Path(args.people).read_text(encoding="utf-8")))
    bad = people.check()
    if bad:
        raise SystemExit("people file %s:\n  %s" % (args.people, "\n  ".join(bad)))
    renames = dict(r.split("=", 1) for r in args.rename)
    fetch = Fetcher(Path(args.cache) if args.cache else repo / ".cache" / "qmcpy_bib", args.offline, args.refresh)
    try:
        tags = release_tags(repo)
    except (subprocess.CalledProcessError, OSError):
        raise SystemExit("%s is not a git checkout" % repo) from None
    problem = history_problem(repo, tags)
    if problem:
        raise SystemExit(problem)
    commits = {t: git(repo, "rev-list", "-n1", t).strip() for t in tags}
    candidate = args.release not in ("latest", "all") and args.release not in tags
    if candidate and not args.tag:
        ap.error("%s is not a release tag. For a release candidate, give --tag. Tags: %s" % (args.release, ", ".join(tags)))
    if args.tag and (not candidate or args.tag in tags):
        ap.error("--tag names the new tag of a release-candidate commit, and %s must not exist yet" % args.tag)
    wanted = tags if args.release == "all" else [args.tag if candidate else tags[-1] if args.release == "latest" else args.release]
    if candidate:
        try:
            commits[args.tag] = git(repo, "rev-parse", "--verify", args.release + "^{commit}").strip()
        except subprocess.CalledProcessError:
            ap.error("unknown commit " + args.release)
    newest = args.tag if candidate else tags[-1]
    if (args.cite_file or args.readme) and wanted[-1] != newest:
        ap.error("--cite-file and --readme need the newest release, %s, or a release candidate" % newest)
    per_release = args.out or args.release == "all" or not (args.cite_file or args.readme)
    canonical_options = (ap.parse_args([]), {})
    author_options = (args, renames) if per_release else canonical_options
    when = dict(line.split() for line in git(repo, "for-each-ref", "--format=%(refname:short) %(creatordate:unix)", "refs/tags/").splitlines())
    times = {t: int(when[t]) for t in tags if t in when}
    late, late_gh = stale_index(fetch, times), stale_index(fetch, times, RELEASES)
    if (late or late_gh) and args.offline:
        raise SystemExit("the cached %s predates tag %s, so it may lack that release. Run once without --offline."
                         % (("Zenodo index", late) if late else ("GitHub release list", late_gh)))
    found, unmatched = match_deposits(tags, commits, zenodo_deposits(fetch, fresh=bool(late)))
    gh = github_releases(fetch, fresh=bool(late_gh))
    posts = blog_posts(fetch) if newest in wanted else None
    folder = Path(args.out or "qmcpy_bib") if args.release == "all" else None
    outputs, report, blocked = [], [], []
    publications = [Path(p).resolve() for p in (args.cite_file, args.readme, args.zenodo_json) if p]
    if any(is_publication_path(p, publications[:i]) for i, p in enumerate(publications)):
        blocked.append("choose separate destinations for the publication files")
    publications.extend((repo / name).resolve() for name in ("cite_qmcpy.bib", "README.md", ".zenodo.json"))
    first = FIRST_VERSION
    for tag in wanted:
        rel = build_release(tag, repo, people, commits, found, gh, newest, is_tag=not candidate)
        fields, software, lines, open_ = render(rel, people, *author_options, posts=posts if tag == newest else None)
        report += lines
        rec = people.decision("software", tag)
        publish = software_authors(rel, people) if args.all_contributors or args.order != "commits" else software
        why = approval_problems(rec, people.approvers.get("software", []), rel["changed"], publish)
        head = ("%% QMCPy citation candidates for %s (commit %s), written by scripts/make_qmcpy_bib.py.\n"
                "%% Rules in docs/citing.md. \\url needs the url or hyperref package.\n\n" % (tag, rel["commit"][:8]))
        if open_ or why or software != publish:
            head += "% Candidate author lists pending maintainer approval.\n\n"
            if args.strict:
                blocked.append("unapproved citation for " + tag)
                report.extend(why)
                if software != publish:
                    report.append("  preview creators differ from the software citation")
        if per_release:
            path = folder / ("qmcpy_%s.bib" % tag) if folder else Path(args.out or "qmcpy_%s.bib" % tag)
            if (folder and is_publication_path(folder, publications)) or is_publication_path(path, publications):
                blocked.append("%s: choose a preview destination separate from the publication files" % path)
            outputs.append((path, head + "\n".join(bib_entry(KEYS[p], *f) for p, f in fields.items())))
        if tag == newest and (args.cite_file or args.readme):
            if open_ and (args.cite_file or "software" in open_):
                blocked.append("citation author lists are not approved for " + tag)
            elif per_release:
                fields, software, _, _ = render(rel, people, *canonical_options, posts=posts)
        if tag == newest and args.cite_file:
            path = Path(args.cite_file)
            try:
                old = path.read_text(encoding="utf-8") if path.exists() else ""
                outputs.append((path, update_bib(old, cite_entries(fields, rel, first))))
            except (OSError, ValueError) as e:
                blocked.append("%s: %s" % (path, e))
        if tag == newest and args.readme:
            path, group = Path(args.readme), people.decision("software", tag).get("group")
            try:
                text = readme_citation([group] if group else software, rel, first, fields["software"][3])
                outputs.append((path, update_readme(path.read_text(encoding="utf-8"), text)))
            except (OSError, ValueError) as e:
                blocked.append("%s: %s" % (path, e))
        if tag == wanted[-1] and (args.zenodo_json or args.cite_file or args.readme):
            if why:
                target = args.zenodo_json or "software citation"
                blocked.append("%s is not approved for %s" % (target, tag))
                report.append("  %s not approved: %s" % (target, ", ".join(why)))
                report.append("  record to approve, under decisions.software in the people file:")
                report.append(json.dumps({tag: proposal(rec, rel, publish)}, indent=2, ensure_ascii=False))
            elif args.zenodo_json:
                outputs.append((Path(args.zenodo_json), json.dumps(zenodo_json(rec, people), indent=2, ensure_ascii=False) + "\n"))
    for dep, why in unmatched:
        report.append("Zenodo %s left unmatched: %s" % (dep["doi"], why))
    if args.strict and unmatched:
        blocked.append("Zenodo versions left unmatched")
    matched = {t for t in tags if found[t]}
    report.append("tags without a Zenodo version: " + (", ".join(t for t in tags if t not in matched) or "none"))
    if people.unaliased:
        report.append("names that look like GitHub handles (add aliases): " + ", ".join(sorted(people.unaliased)))
        if args.strict:
            blocked.append("GitHub handles without aliases")
    if blocked:
        report.append("nothing written: " + ", ".join(blocked))
    else:
        for path, text in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            report.append("wrote " + str(path))
    print("\n".join(report), file=sys.stderr)
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
