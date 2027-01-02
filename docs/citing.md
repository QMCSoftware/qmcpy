# Citing QMCPy

Please cite the [Journal of Open Source Software (JOSS) paper](https://doi.org/10.21105/joss.09705) by Sorokin et al. (2026). Copy the BibTeX entry from the README or use `Sorokin2026` in [`cite_qmcpy.bib`](https://github.com/QMCSoftware/qmcpy/blob/master/cite_qmcpy.bib).

For reproducibility, report the version you used. The `QMCPy` entry in `cite_qmcpy.bib` uses the [Zenodo concept DOI](https://doi.org/10.5281/zenodo.3964489) for all versions. Release-specific BibTeX files use the version DOI when available and otherwise link to GitHub.

## Release Credit

For each release, `scripts/make_qmcpy_bib.py` proposes author lists for maintainer review. Release credits do not change the published JOSS byline.

| Entry | Release BibTeX key | Proposed authors in order |
|---|---|---|
| Software | `QMCPy2020a` | Zenodo creators (or Git contributors if no matching record) and package authors, ordered by commit count |
| Documentation | `QMCPyDocs` | Software authors, then other commit authors and co-authors by family name |
| Blog | `QMCBlog` | Sorokin, Choi, and Hickernell first, then other authors by number of posts |
| Website | `QMCPyWebsite` | Documentation authors, then other blog authors by family name, then webmasters |

The script merges aliases, counts each non-merge commit once per author or co-author, and breaks ties by family name, then given name. Blog and website entries appear only for the latest release.

**Future work.** The current entry covers the whole blog. We propose generating a BibTeX entry at the end of each post from its byline, title, publication date, and URL.

## Regenerating the Entries

Run these previews from a checkout with full history and tags. They work before approval and leave the published files unchanged.

```bash
python scripts/make_qmcpy_bib.py --refresh --out preview.bib   # latest tag, refresh the cache
python scripts/make_qmcpy_bib.py --offline --out preview.bib   # reuse a current cache
python scripts/make_qmcpy_bib.py --release v2.3                # one release
python scripts/make_qmcpy_bib.py --release HEAD --tag v2.5 --out v2.5-preview.bib
python scripts/make_qmcpy_bib.py --release all --out qmcpy_bib/
python scripts/make_qmcpy_bib.py --help
```

Use `--strict` to stop before writing if approvals or aliases are missing or a Zenodo version is unmatched. For entries containing `\url`, load `url` or `hyperref` in LaTeX.

## Approving a Release

In `scripts/qmcpy_people.json`, a release tag under `decisions` overrides the product's `"*"` record. Use `add` for additional authors, `contributors` for contributor-only credit, `group` for a team name, and `first` to set the leading authors. The blog and website records also specify `count_editors` and `webmasters`, respectively.

Record approvals in `approved_by` using handles listed under `approvers`. For software, the full candidate commit ID and ordered creators must match the approved record. Follow the [Release Manual](RELEASE.md#citations-and-zenodo-metadata) to generate `.zenodo.json` with the approved creators and contributors before tagging.

After all four lists are approved, `make qmcpy_bib` updates `cite_qmcpy.bib` and keeps the README citation in sync with the JOSS paper. To refresh the metadata and also write a preview, quote the full argument list.

```bash
make qmcpy_bib BIB_ARGS="--refresh --out preview.bib"
```
