# Citing QMCPy

This page explains who is listed as an author of the QMCPy citation entries for the software, documentation, blog, and website, and in what order. `cite_qmcpy.bib` holds these four entries and the Journal of Open Source Software (JOSS) paper (key `Sorokin2026`), which the script always writes as published. The README's Citation section prints the JOSS paper and the software entry.

## Entries

| Entry | Key | Authors |
|---|---|---|
| Software | `QMCPy2020a` | The creators of the release's Zenodo version and the package authors in `pyproject.toml` |
| Documentation | `QMCPyDocs` | The software authors, then the release's other contributors. The newest release links to the website, older ones to their tagged `docs/` or `sphinx/` folder |
| Blog | `QMCBlog` | Everyone named in a post byline at <https://qmcsoftware.org/blogs/> |
| Website | `QMCPyWebsite` | The documentation authors, then the other blog authors and webmasters |

In `cite_qmcpy.bib`, the software entry has the key `QMCPy` and cites the concept DOI [10.5281/zenodo.3964489](https://doi.org/10.5281/zenodo.3964489), which opens the newest version. Its title names versions 1.0 to the newest. The files written for one release use the key `QMCPy2020a` and cite that release's own DOI.

## Who Is Listed

1. **Software.** Zenodo archives each GitHub release and names its creators. Its GitHub integration takes at most 30 contributors, ranked by commits, and keeps only user accounts, so bots drop out. The entry adds the package authors in the release's `pyproject.toml`, such as an author with no commits. A Zenodo version belongs to the release whose commit ID is in its ZIP. If its ZIP name, version field, or title names another version, or the commit is no release's, the version is reported and left unmatched, and the authors come from the release's history. A ZIP without a commit ID matches by its version field, then its title, and is reported if neither names a release.
2. **Documentation.** The documentation lives in the same repository, so the software authors come first. The release's other commit authors and co-authors follow, such as accounts ranked below the cap of 30 and co-authors of squash-merged pull requests, whom GitHub's contributor list does not count.
3. **Blog.** Everyone named in a post byline. Editors ("with edits by") are not counted.
4. **Website.** The documentation authors, then the blog authors and webmasters not already listed.

Maintainers approve each list (see Maintainers' Decisions). To be listed differently, or to be added, open an issue.

## Duplicates

Each person appears once in each entry. GitHub handles, git names, and name variants map to one printed name, so the accounts `schoi32`, `sou-cheng-choi`, and `schoikc` give one author. A commit counts once per person, even when the person is both its author and a co-author.

## Order

Ties at every step go by family name, then given name.

1. **Software.** By commits in the release, most first, counting the commits that a person wrote or co-wrote under any of their accounts (merges left out). This puts first the authors who have worked on QMCPy from its start to now.
2. **Documentation.** The software authors in their order, then the other contributors by family name.
3. **Blog.** Sorokin, Choi, and Hickernell first, as in the software entry, then by the number of posts with the person's byline, most first.
4. **Website.** The documentation authors in their order, then the other blog authors by family name, then the webmasters not yet listed.

## Maintainers' Decisions

The people file holds one decision record per product (`software`, `docs`, `blog`, `website`) and release, under `decisions`. A record for a release tag replaces the product's `"*"` record, so each list is decided once, by one record. A record states every decision, even when empty:

1. `add`: people to list who would not be.
2. `contributors`: people to leave out of the entry and credit as Zenodo contributors, like R's `ctb` role.
3. `group`: a team name printed instead of the names, or `null`.
4. `count_editors` (blog): whether "with edits by" credits count.
5. `webmasters` (website): whether webmasters are listed.

`first` optionally names people to put first, in that order. The blog's names Sorokin, Choi, and Hickernell. `approved_by` names the GitHub handles of the maintainers who approved the record, who must be listed under `approvers` for that product. The script reports every record that is missing a decision or an approval.

## Zenodo Metadata

Zenodo reads `.zenodo.json` from the tagged commit of each release, before `CITATION.cff`, so the file is committed only after the maintainers approve its creators and the release-candidate commit. The release lead follows these steps during each release ([Release Manual](RELEASE.md)):

1. For the next release, run `python scripts/make_qmcpy_bib.py --release <candidate commit> --tag <new tag> --zenodo-json .zenodo.json`, for example with `--tag v2.5`. Without an approved record, it writes nothing and prints a record to approve: the decisions, the candidate commit, and the creators computed from that commit's history.
2. The maintainers who approve the software list add their GitHub handles under `approvers.software` in the people file. Until they do, no `.zenodo.json` can be written. They settle the decisions in a pull request that adds the record to the people file, and the approvers add their handles to `approved_by`.
3. Run the command again. It writes `.zenodo.json` with the approved creators only if the record is complete and approved, its creators match the list computed now, and the candidate differs from the approved commit only in the files that this process writes: `.zenodo.json`, the people file, `cite_qmcpy.bib`, and `README.md`. Commits are counted up to the approved commit.
4. Commit only the `.zenodo.json`, `cite_qmcpy.bib`, and `README.md` that step 3 wrote, then tag the release. Delete any other copy, such as an untracked one from an earlier version of the script, with `rm -f .zenodo.json`. A later code change voids the approval, and the script prints a new record to approve.

Options such as `--all-contributors` change only the `.bib` file, never `.zenodo.json`.

Zenodo reads `.zenodo.json` only when it archives a new release, so the file cannot change the record of a published release such as v2.4. For a published release, the printed record is only a guide for editing its Zenodo record by hand. Without an approved record, a run with `--zenodo-json` writes no file at all, not even the `.bib` file, and exits with an error. To update only the citation files, run `make qmcpy_bib` without `--zenodo-json`.

## Regenerating the Entries

`scripts/make_qmcpy_bib.py` writes the four entries from Zenodo, the release tag's git history, and the blog. `scripts/qmcpy_people.json` names GitHub handles, merges duplicate accounts, and records the maintainers' decisions. From the repository root:

```bash
make qmcpy_bib                                        # latest release, updates cite_qmcpy.bib and README.md
python scripts/make_qmcpy_bib.py                      # latest release, writes qmcpy_v2.4.bib
python scripts/make_qmcpy_bib.py --release v2.3       # one release
python scripts/make_qmcpy_bib.py --release all        # one file per release, in qmcpy_bib/
python scripts/make_qmcpy_bib.py --help               # all options
```

`make qmcpy_bib` writes the JOSS paper and the four generated entries into `cite_qmcpy.bib`, keeps any other entries as they are, and rewrites the software citation between the two marker comments in `README.md`. Change these authors through the people file, not by hand. `cite_qmcpy.bib` and the files for one release share the keys `QMCPyDocs`, `QMCBlog`, and `QMCPyWebsite`, so a document loads one of them, not both.

The script needs the full history and tags (`git fetch --unshallow --tags`) and stops on a shallow clone or a checkout without release tags. Online, it fetches Zenodo's and GitHub's release lists again when a tag is newer than their cached copies. Offline, it stops instead. It prints a report of merged accounts, of people that one source credits and another omits, and of open decisions. When it names a GitHub handle without an alias, add the alias to the people file and run it again. With `--strict`, a handle without an alias, an open decision, or an unmatched Zenodo version makes it write nothing. Every requested file is checked before any is written.
