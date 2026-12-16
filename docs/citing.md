# Citing QMCPy

The software citation in `cite_qmcpy.bib` and the README stays as published until maintainers approve the credit rules. The table gives the proposed rules for each product. The Journal of Open Source Software (JOSS) paper (`Sorokin2026`) is always cited as published.

## Entries

| Entry | Key | Authors |
|---|---|---|
| Software | `QMCPy2020a` | The creators of the release's Zenodo version and the package authors in `pyproject.toml` |
| Documentation | `QMCPyDocs` | The software authors, then the release's other contributors. The newest release links to the website, older ones to their tagged `docs/` or `sphinx/` folder |
| Blog | `QMCBlog` | Everyone named in a post byline at <https://qmcsoftware.org/blogs/> |
| Website | `QMCPyWebsite` | The documentation authors, then the other blog authors and webmasters |

In `cite_qmcpy.bib`, `QMCPy` cites the [concept DOI](https://doi.org/10.5281/zenodo.3964489) for all versions. Its generated title covers versions 1.0 through the newest. Release files use the keys above, with blog and website entries only for the newest release. The software entry cites the version DOI when available and otherwise links to GitHub. The canonical file appends `Canonical` to the other three keys, so it can be loaded alongside any one release file. Release files share keys.

## Candidate Author Lists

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

Zenodo reads `.zenodo.json` from the tagged commit before `CITATION.cff`. Without software approval, `--zenodo-json` exits with an error, writes nothing, and prints the proposed decisions, commit, and creators. Follow the approval and tagging steps in the [Release Manual](RELEASE.md#citations-and-zenodo-metadata).

Before updating the canonical BibTeX, README, or Zenodo metadata, the script checks the approved candidate commit and ordered list of software creators. Save the candidate's full Git commit ID in the approval record, even when using `--release HEAD`. The script counts contributions through that commit. Later commits may touch only `.zenodo.json`, `scripts/qmcpy_people.json`, `cite_qmcpy.bib`, and `README.md`. Editing any other file requires fresh approval, even if the edit is later reverted. Author options such as `--all-contributors` apply only to per-release candidate files.

For an already published release such as v2.4, use the printed record to edit the Zenodo deposit by hand. To update only the local citations, run `make qmcpy_bib` without `--zenodo-json`.

## Regenerating the Entries

`scripts/make_qmcpy_bib.py` reads Zenodo metadata, the release tag's Git history, and blog bylines. `scripts/qmcpy_people.json` records name variants and the maintainers' credit decisions. Run these previews from the repository root.

```bash
python scripts/make_qmcpy_bib.py                                # latest tag, default filename
python scripts/make_qmcpy_bib.py --refresh --out preview.bib
python scripts/make_qmcpy_bib.py --offline --out preview.bib
python scripts/make_qmcpy_bib.py --release v2.3                 # writes qmcpy_v2.3.bib
python scripts/make_qmcpy_bib.py --release HEAD --tag v2.5 --out v2.5-preview.bib
python scripts/make_qmcpy_bib.py --release all --out qmcpy_bib/ # one file per release
python scripts/make_qmcpy_bib.py --help
```

The default is the latest local release tag and a file named `qmcpy_<tag>.bib`. `--refresh` fetches fresh metadata and updates the cache. `--offline` reuses a complete, current cache. For one release, `--out` creates or replaces a preview file. With `--release all`, it names the output directory (default `qmcpy_bib/`). Use `--release HEAD --tag v2.5` to inspect the current commit before that tag exists. Previews can be written while approvals are pending. Choose a preview path separate from the canonical bibliography, README, and Zenodo metadata.

`make qmcpy_bib` updates the approved entries in `cite_qmcpy.bib` and the marked citation in `README.md`. It requires approved decisions for all four products. To refresh those files and also write a preview, use `make qmcpy_bib BIB_ARGS="--refresh --out preview.bib"`. Quote the whole multiword value. After Zenodo archives a release, `make qmcpy_bib BIB_ARGS=--refresh` refreshes the metadata. The software citations in `cite_qmcpy.bib` and `README.md` retain the concept DOI. Release-specific BibTeX files use the version DOI when available. [Release Manual](RELEASE.md#citations-and-zenodo-metadata)

Generated entries put links in `howpublished` so BibTeX's `plain` style prints them. Load `\usepackage{url}` or `\usepackage{hyperref}` for those entries.

The script needs the full history and tags (`git fetch --unshallow --tags`) and stops on a shallow clone or a checkout without release tags. Online, it fetches Zenodo's and GitHub's release lists again when a tag is newer than their cached copies. Offline, it stops instead. It prints a report of merged accounts, of people that one source credits and another omits, and of open decisions. When it names a GitHub handle without an alias, add the alias to the people file and run it again. With `--strict`, a handle without an alias, an open decision, or an unmatched Zenodo version makes it write nothing. Every requested file is checked before any is written.
