# QMCPy: Quasi-Monte Carlo Community Software in Python

<p>
<a href="https://qmcpy.org/"><img src="https://img.shields.io/badge/qmcpy.org-15bfa9" alt="" align="middle"></a> <a href="https://qmcsoftware.org/qmcpy/"><img src="https://github.com/QMCSoftware/qmcpy/actions/workflows/docs.yml/badge.svg?branch=master" alt="Docs" align="middle"></a> <a href="https://doi.org/10.21105/joss.09705"><img src="https://joss.theoj.org/papers/10.21105/joss.09705/status.svg" alt="DOI" align="middle"></a> <a href="https://doi.org/10.5281/zenodo.3964489"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.3964489-007ec6.svg" alt="DOI" align="middle"></a> <a href="https://pypi.org/project/qmcpy/"><img src="https://img.shields.io/pypi/v/qmcpy?label=PyPI&amp;color=0073b7" alt="PyPI version" align="middle"></a> <a href="https://github.com/QMCSoftware/qmcpy"><img src="https://img.shields.io/github/stars/QMCSoftware/qmcpy?style=flat&amp;label=Stars&amp;color=b66508" alt="GitHub stars" align="middle"></a><br>
<a href="https://github.com/QMCSoftware/qmcpy/tree/master"><img src="https://raw.githubusercontent.com/QMCSoftware/qmcpy/1b2b77e7ec88238029eaa0eb927976ab1af56cc3/docs/assets/branch-master.svg" alt="master" align="middle"></a> <a href="https://github.com/QMCSoftware/qmcpy/actions/workflows/unittests.yml?query=branch%3Amaster+event%3Apush"><img src="https://github.com/QMCSoftware/qmcpy/actions/workflows/unittests.yml/badge.svg?branch=master&amp;event=push" alt="Unit Tests on master" align="middle"></a> <a href="https://github.com/QMCSoftware/qmcpy/actions/workflows/alltests.yml?query=branch%3Amaster+event%3Apush"><img src="https://github.com/QMCSoftware/qmcpy/actions/workflows/alltests.yml/badge.svg?branch=master&amp;event=push" alt="All Tests on master" align="middle"></a> <a href="https://app.codecov.io/github/QMCSoftware/qmcpy/tree/master"><img src="https://codecov.io/gh/QMCSoftware/qmcpy/branch/master/graph/badge.svg" alt="Coverage on master" align="middle"></a> <a href="https://github.com/QMCSoftware/qmcpy/actions/workflows/pep8.yml?query=branch%3Amaster+event%3Apush"><img src="https://raw.githubusercontent.com/QMCSoftware/qmcpy/master/docs/assets/pep8-badge.svg" alt="Pylint on master" align="middle"></a><br>
<a href="https://github.com/QMCSoftware/qmcpy/tree/develop"><img src="https://raw.githubusercontent.com/QMCSoftware/qmcpy/1b2b77e7ec88238029eaa0eb927976ab1af56cc3/docs/assets/branch-develop.svg" alt="develop" align="middle"></a> <a href="https://github.com/QMCSoftware/qmcpy/actions/workflows/unittests.yml?query=branch%3Adevelop+event%3Apush"><img src="https://github.com/QMCSoftware/qmcpy/actions/workflows/unittests.yml/badge.svg?branch=develop&amp;event=push" alt="Unit Tests on develop" align="middle"></a> <a href="https://github.com/QMCSoftware/qmcpy/actions/workflows/alltests.yml?query=branch%3Adevelop+event%3Apush"><img src="https://github.com/QMCSoftware/qmcpy/actions/workflows/alltests.yml/badge.svg?branch=develop&amp;event=push" alt="All Tests on develop" align="middle"></a> <a href="https://app.codecov.io/github/QMCSoftware/qmcpy/tree/develop"><img src="https://codecov.io/gh/QMCSoftware/qmcpy/branch/develop/graph/badge.svg" alt="Coverage on develop" align="middle"></a> <a href="https://github.com/QMCSoftware/qmcpy/actions/workflows/pep8.yml?query=branch%3Adevelop+event%3Apush"><img src="https://raw.githubusercontent.com/QMCSoftware/qmcpy/develop/docs/assets/pep8-badge.svg" alt="Pylint on develop" align="middle"></a>
</p>

Quasi-Monte Carlo (QMC) methods are used to approximate multivariate integrals. They have four main components: a discrete distribution, a true measure of randomness, an integrand, and a stopping criterion. Information about the integrand is obtained as a sequence of values of the function sampled at the data-sites of the discrete distribution. The stopping criterion tells the algorithm when the user-specified error tolerance has been satisfied. We are developing a framework that allows collaborators in the QMC community to develop plug-and-play modules in an effort to produce more efficient and portable QMC software. Each of the above four components is an abstract class. Abstract classes specify the common properties and methods of all subclasses. The ways in which the four kinds of classes interact with each other are also specified. Subclasses then flesh out different integrands, sampling schemes, and stopping criteria. Besides providing developers a way to link their new ideas with those implemented by the rest of the QMC community, we also aim to provide practitioners with state-of-the-art QMC software for their applications.

## Resources

The [QMCPy documentation](https://qmcsoftware.org/qmcpy/) contains a detailed **package reference** documenting functions and classes including thorough doctests. A number of example notebook **demos** are also rendered into the documentation from `demos/`. We recommend the following resources to start learning more about QMCPy:

- [Mathematical description of QMCPy software and components](https://qmcsoftware.org/qmcpy/components/).
- [Aleksei Sorokin's 2023 PyData Chicago video tutorial](https://www.youtube.com/watch?v=bRcKiLA2yBQ) and [corresponding notebook](https://qmcsoftware.org/qmcpy/demos/talk_paper_demos/pydata_chi_2023/)
- [Fred Hickernell's 2020 MCQMC video tutorial](https://www.youtube.com/watch?v=gL8M_7c-YUE) and [corresponding notebook](https://qmcsoftware.org/qmcpy/demos/talk_paper_demos/MCQMC_Tutorial_2020/MCQMC_2020_QMC_Software_Tutorial/)
- The QMCPy [introduction notebook](https://qmcsoftware.org/qmcpy/demos/qmcpy_intro/) and [quickstart notebook](https://qmcsoftware.org/qmcpy/demos/quickstart/)

## Installation

```bash
pip install qmcpy
```

Requires Python >= 3.9. Contributing code, running tests, or building the documentation requires Python >= 3.10 — see the [Minimum Python Version by Role](https://qmcsoftware.org/qmcpy/CONTRIBUTING/#minimum-python-version-by-role) table in the contributing guidelines for the full breakdown.

To install from source, please see the [contributing guidelines](https://qmcsoftware.org/qmcpy/CONTRIBUTING/).

## Citation

If you use QMCPy in your work, please cite our [Journal of Open Source Software (JOSS) paper](https://doi.org/10.21105/joss.09705).

<!-- software citation: written by make qmcpy_bib -->
```bibtex
@article{Sorokin2026,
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
```

For reproducibility, report the version you used. [Zenodo](https://doi.org/10.5281/zenodo.3964489) lists the archived releases.
<!-- end of software citation -->

We maintain a list of [publications on the development and use of QMCPy](https://qmcpy.org/publications/) as well as a [list of select references upon which QMCPy was built](https://qmcsoftware.org/qmcpy/community/#select-references).

### Package usage stats

PyPI download statistics are tracked automatically in [stats/pypi_downloads.md](https://github.com/QMCSoftware/qmcpy/blob/pypi-stats/stats/pypi_downloads.md) (in the pypi-stats branch).

### Other quasi-Monte Carlo software
A page listing other QMC software is available in this branch at [`docs/qmc-software.md`](docs/qmc-software.md).

The page content is generated automatically from [`data/qmc-software.yml`](https://github.com/QMCSoftware/qmcpy/blob/develop/data/qmc-software.yml).

## Development

Want to contribute to QMCPy? Please see our [guidelines for contributors](https://qmcsoftware.org/qmcpy/CONTRIBUTING/) which includes instructions on installation for developers, running tests, and compiling documentation.

This software would not be possible without the efforts of the [QMCPy community](https://qmcsoftware.org/qmcpy/community/) including our steering council, collaborators, contributors, and sponsors.

QMCPy is distributed under an [Apache 2.0 license from the Illinois Institute of Technology](https://github.com/QMCSoftware/qmcpy/blob/master/LICENSE).
