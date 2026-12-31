# QMCPy: Quasi-Monte Carlo Community Software in Python

[![](https://img.shields.io/badge/qmcpy.org-15bfa9)](https://qmcpy.org/)
[![Docs](https://github.com/QMCSoftware/QMCSoftware/actions/workflows/docs.yml/badge.svg?branch=master)](https://qmcsoftware.github.io/QMCSoftware/)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.09705/status.svg)](https://doi.org/10.21105/joss.09705)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.3964489-007ec6.svg)](https://doi.org/10.5281/zenodo.3964489)
[![](https://img.shields.io/badge/PyPI-fc7303)](https://pypi.org/project/qmcpy/)
[![GitHub stars](https://img.shields.io/github/stars/QMCSoftware/QMCSoftware?style=social)](https://github.com/QMCSoftware/QMCSoftware)
[![Tests](https://github.com/QMCSoftware/QMCSoftware/actions/workflows/alltests.yml/badge.svg)](https://github.com/QMCSoftware/QMCSoftware/actions/workflows/alltests.yml)
[![codecov on Unit Tests](https://github.com/QMCSoftware/QMCSoftware/actions/workflows/unittests.yml/badge.svg)](https://github.com/QMCSoftware/QMCSoftware/actions/workflows/unittests.yml)
[![codecov on All Tests](https://codecov.io/github/QMCSoftware/QMCSoftware/graph/badge.svg?token=Gqf0grDPQt)](https://codecov.io/github/QMCSoftware/QMCSoftware)
[![PEP8 score](docs/assets/pep8-badge.svg)](https://github.com/QMCSoftware/QMCSoftware/actions/workflows/pep8.yml)

Workflow badges pinned to [`master`](https://github.com/QMCSoftware/qmcpy/actions?query=branch%3Amaster) show its status even when you view this README on another branch. For your changes, filter [Actions](https://github.com/QMCSoftware/qmcpy/actions) by branch or open the **Checks** tab on your pull request.

Quasi-Monte Carlo (QMC) methods are used to approximate multivariate integrals. They have four main components: a discrete distribution, a true measure of randomness, an integrand, and a stopping criterion. Information about the integrand is obtained as a sequence of values of the function sampled at the data-sites of the discrete distribution. The stopping criterion tells the algorithm when the user-specified error tolerance has been satisfied. We are developing a framework that allows collaborators in the QMC community to develop plug-and-play modules in an effort to produce more efficient and portable QMC software. Each of the above four components is an abstract class. Abstract classes specify the common properties and methods of all subclasses. The ways in which the four kinds of classes interact with each other are also specified. Subclasses then flesh out different integrands, sampling schemes, and stopping criteria. Besides providing developers a way to link their new ideas with those implemented by the rest of the QMC community, we also aim to provide practitioners with state-of-the-art QMC software for their applications.

## Resources

The [QMCPy documentation](https://QMCSoftware.github.io/QMCSoftware/) contains a detailed **package reference** documenting functions and classes including thorough doctests. A number of example notebook **demos** are also rendered into the documentation from `QMCSoftware/demos/`. We recommend the following resources to start learning more about QMCPy:

- [Mathematical description of QMCPy software and components](https://qmcsoftware.github.io/QMCSoftware/components).
- [Aleksei Sorokin's 2023 PyData Chicago video tutorial](https://www.youtube.com/watch?v=bRcKiLA2yBQ) and [corresponding notebook](https://qmcsoftware.github.io/QMCSoftware/demos/talk_paper_demos/pydata_chi_2023/)
- [Fred Hickernell's 2020 MCQMC video tutorial](https://www.youtube.com/watch?v=gL8M_7c-YUE) and [corresponding notebook](https://qmcsoftware.github.io/QMCSoftware/demos/talk_paper_demos/MCQMC_Tutorial_2020/MCQMC_2020_QMC_Software_Tutorial/)
- The QMCPy [introduction notebook](https://qmcsoftware.github.io/QMCSoftware/demos/qmcpy_intro) and [quickstart notebook](https://qmcsoftware.github.io/QMCSoftware/demos/quickstart)

## Installation

```bash
pip install qmcpy
```

Requires Python >= 3.9. Contributing code, running tests, or building the documentation requires Python >= 3.10 — see the [Minimum Python Version by Role](https://qmcsoftware.github.io/QMCSoftware/CONTRIBUTING/#minimum-python-version-by-role) table in the contributing guidelines for the full breakdown.

To install from source, please see the [contributing guidelines](https://qmcsoftware.github.io/QMCSoftware/CONTRIBUTING/).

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

We maintain a list of [publications on the development and use of QMCPy](https://qmcpy.org/publications/) as well as a [list of select references upon which QMCPy was built](https://qmcsoftware.github.io/QMCSoftware/community/#select-references).

### Package usage stats

PyPI download statistics are tracked automatically in [stats/pypi_downloads.md](https://github.com/QMCSoftware/QMCSoftware/blob/pypi-stats/stats/pypi_downloads.md) (in the pypi-stats branch).

### Other quasi-Monte Carlo software
A page listing other QMC software is available in this branch at [`docs/qmc-software.md`](docs/qmc-software.md).

The page content is generated automatically from [`data/qmc-software.yml`](https://github.com/QMCSoftware/QMCSoftware/blob/develop/data/qmc-software.yml).

## Development

Want to contribute to QMCPy? Please see our [guidelines for contributors](https://qmcsoftware.github.io/QMCSoftware/CONTRIBUTING/) which includes instructions on installation for developers, running tests, and compiling documentation.

This software would not be possible without the efforts of the [QMCPy community](https://qmcsoftware.github.io/QMCSoftware/community) including our steering council, collaborators, contributors, and sponsors.

QMCPy is distributed under an [Apache 2.0 license from the Illinois Institute of Technology](https://github.com/QMCSoftware/QMCSoftware/blob/master/LICENSE).
