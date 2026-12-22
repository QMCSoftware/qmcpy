# Community

This document outlines a few key roles within the QMCPy Community. The purpose of this document is to provide guidance and clarity to community members on their responsibilities and the roles they play in the development and maintenance of the software. The key roles are the Steering Council, Collaborators, and Contributors. By working together, the community can ensure that the software continues to evolve and meet the needs of the scientific community.

## Steering Council

The Steering Council is responsible for the overall direction and governance of the software. This includes defining the vision and goals of the software project, establishing policies and procedures, and ensuring that the community operates in a transparent and democratic manner. Their responsibilities include the following:

* Provide leadership and guidance to the community
* Set priorities and allocate resources
* Ensure that the community operates in an ethical and transparent manner
* Foster collaboration and communication between community members
* Represent the community to external stakeholders

The current council members are as follows (listed in alphabetical order of last names):

* Sou-Cheng T. Choi
* Fred J. Hickernell
* Michael McCourt
* Jagadeeswaran Rathinavel
* Aleksei Sorokin

## Collaborators

Collaborators play a key role in the development of QMCPy by contributing their expertise in scientific research. They provide valuable insights, support, and feedback on the software’s functionality and ensure that it meets the needs of the scientific community. Their responsibilities include the following:

* Offer suggestions for new features and enhancements based on their research and knowledge domain
* Provide feedback on the software’s functionality and design
* Act as a liaison between the software community and the academic community

The following are our collaborators (listed in alphabetical order of last names):

* Yuhan Ding
* Adrian Ebert
* Mike Giles
* Marius Hofert
* Lan Jiang
* Sergei Kucherenko
* Pierre L’Ecuyer
* Christiane Lemieux
* Dirk Nuyens
* Onyekachi Osisiogu
* Art Owen
* Pieterjan Robbe
* Xuan Zhou

## Contributors

Contributors are individuals who actively participate in the development of the software. They may contribute code, documentation, bug reports, and other forms of support.  Their responsibilities include the following:

* Participate in the development of the software
* Resolve bugs and suggest improvements
* Develop tests and documentation
* Provide support to other community members
* Participate in community discussions and decision-making processes

The contributors to our GitHub are:

<a href="https://github.com/QMCSoftware/QMCSoftware/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=QMCSoftware/QMCSoftware" width=600/>
</a>

For a list of contributors to [QMCPY.org](https://qmcpy.org), please refer to [https://qmcpy.org/contributors/](https://qmcpy.org/contributors/).

### Credit for non-commit contributions

A review, issue report, or discussion can earn release credit. The examples below are proposals for v2.5. Maintainers will publish the agreed thresholds here and name the approvers for each form of credit in the [release issue](https://github.com/QMCSoftware/qmcpy/issues/662).

| Form of credit | Example for discussion |
| --- | --- |
| Release-note acknowledgment | A reproducible issue report or review finding leads to a fix in the release. |
| Zenodo contributor | A reviewer independently validates a feature and supplies results the team uses to decide whether to release it. |
| Software citation author (Zenodo creator) | A participant develops a method or design adopted in the release and takes responsibility for that contribution. |

Once the thresholds and approvers are in place, anyone may nominate themselves or someone else in the release issue. Describe the contribution and its outcome, with a link or a summary of an offline discussion. The approvers record the decision and reason, and confirm the person's preferred name and consent. Request corrections in the same issue. [Zenodo contributor guide](https://help.zenodo.org/docs/deposit/describe-records/contributors/)

## Sponsors

- **[Illinois Tech](https://www.iit.edu)**

  <img src="https://raw.githubusercontent.com/QMCSoftware/QMCSoftware/refs/heads/gh-pages/assets/logos/illinois-institute-of-technology-vector-logo.jpg?raw=true" width="300" height="150">

- **[Kamakura Corporation](http://www.kamakuraco.com), acquired by [SAS Institute Inc.](https://www.sas.com) in June 2022**

  <img src="https://raw.githubusercontent.com/QMCSoftware/QMCSoftware/refs/heads/gh-pages/assets/logos/kamakura-corporation-vector-logo.png?raw=true" width="300" height="150"/>

- **[SigOpt, Inc.](https://sigopt.com)**

  <img src="https://raw.githubusercontent.com/QMCSoftware/QMCSoftware/refs/heads/gh-pages/assets/logos/SigOpt_Logo_Files/Horz/Blue/SigoOpt-Horz-Blue.jpg?raw=true" width="300" height="100"/>

## Reading Guide

**REMARK.** For additional references, see Owen on Monte Carlo methods [30] and Fang and Wang on number-theoretic methods [7], also listed as [10].

- **Error control.** See [2] and [8] for Monte Carlo guarantees, [9] for adaptive lattice rules, [11] for digital sequences, and [28] for control variates.
- **Point generation.** Compare randomized generators [12, 17], Sobol' constructions [13, 21, 22, 24, 25], and multiple recursive generators [20]. For tools to construct point sets, see [19] and [26].
- **Examples and applications.** See [18] and [29] for test integrals, [27] for bounded distributions, [1] for elliptic PDEs, and [14, 15, 16] for multilevel path simulation.
- **Scientific software.** See [3] for GAIL, [23] for PyTorch, and [4, 5, 6] for software reliability, reproducibility, and sustainability.

## Select References

[1] F. Y. Kuo and D. Nuyens, "Application of quasi-Monte Carlo methods to elliptic PDEs with random diffusion coefficients: a survey of analysis and implementation," *Foundations of Computational Mathematics*, vol. 16, no. 6, pp. 1631-1696, 2016. [Online]. Available: [https://link.springer.com/article/10.1007/s10208-016-9329-5](https://link.springer.com/article/10.1007/s10208-016-9329-5), [https://arxiv.org/abs/1606.06613](https://arxiv.org/abs/1606.06613)

[2] F. J. Hickernell, L. Jiang, Y. Liu, and A. B. Owen, "Guaranteed conservative fixed width confidence intervals via Monte Carlo sampling," in *Monte Carlo and Quasi-Monte Carlo Methods 2012*, J. Dick, F. Y. Kuo, G. W. Peters, and I. H. Sloan, Eds. Berlin: Springer-Verlag, 2014, pp. 105-128. doi: 10.1007/978-3-642-41095-6_5

[3] S.-C. T. Choi, Y. Ding, F. J. Hickernell, L. Jiang, Ll. A. Jimenez Rugama, D. Li, J. Rathinavel, X. Tong, K. Zhang, Y. Zhang, and X. Zhou, "GAIL: Guaranteed Automatic Integration Library," MATLAB software, Version 2.3.1, 2020. [Online]. Available: [http://gailgithub.github.io/GAIL_Dev/](http://gailgithub.github.io/GAIL_Dev/)

[4] S.-C. T. Choi, "MINRES-QLP Pack and reliable reproducible research via supportable scientific software," *Journal of Open Research Software*, vol. 2, no. 1, art. e22, pp. 1-7, 2014.

[5] S.-C. T. Choi and F. J. Hickernell, "IIT MATH-573 reliable mathematical software," course slides, Illinois Institute of Technology, Chicago, IL, 2013. [Online]. Available: [http://gailgithub.github.io/GAIL_Dev/](http://gailgithub.github.io/GAIL_Dev/)

[6] D. S. Katz, S.-C. T. Choi, H. Lapp, K. Maheshwari, F. Loffler, M. Turk, M. D. Hanwell, N. Wilkins-Diehr, J. Hetherington, J. Howison, S. Swenson, G. D. Allen, A. C. Elster, B. Berriman, and C. Venters, "Summary of the first workshop on sustainable software for science: practice and experiences (WSSSPE1)," *Journal of Open Research Software*, vol. 2, no. 1, art. e6, pp. 1-21, 2014.

[7] K.-T. Fang and Y. Wang, *Number-Theoretic Methods in Statistics*. London, UK: Chapman & Hall, 1994.

[8] L. Jiang, "Guaranteed adaptive Monte Carlo methods for estimating means of random variables," Ph.D. dissertation, Illinois Institute of Technology, 2016.

[9] Ll. A. Jimenez Rugama and F. J. Hickernell, "Adaptive multidimensional integration based on rank-1 lattices," in *Monte Carlo and Quasi-Monte Carlo Methods: MCQMC, Leuven, Belgium, April 2014*, R. Cools and D. Nuyens, Eds., Springer Proceedings in Mathematics and Statistics, vol. 163. Berlin: Springer-Verlag, 2016, pp. 407-422, arXiv:1411.1966.

[10] K.-T. Fang and Y. Wang, *Number-Theoretic Methods in Statistics*. London: Chapman & Hall, 1994.

[11] F. J. Hickernell and Ll. A. Jimenez Rugama, "Reliable adaptive cubature using digital sequences," in *Monte Carlo and Quasi-Monte Carlo Methods: MCQMC, Leuven, Belgium, April 2014*, R. Cools and D. Nuyens, Eds., Springer Proceedings in Mathematics and Statistics, vol. 163. Berlin: Springer-Verlag, 2016, pp. 367-383, arXiv:1410.8615.

[12] M. Hofert and C. Lemieux, "QRNG: (Randomized) Quasi-Random Number Generators," R package version 0.0-7, 2019. [Online]. Available: [https://CRAN.R-project.org/package=qrng](https://CRAN.R-project.org/package=qrng)

[13] H. Faure and C. Lemieux, "Implementation of irreducible Sobol' sequences in prime power bases," *Mathematics and Computers in Simulation*, vol. 161, pp. 13-22, 2019.

[14] M. B. Giles, "Multi-level Monte Carlo path simulation," *Operations Research*, vol. 56, no. 3, pp. 607-617, 2008. [Online]. Available: [http://people.maths.ox.ac.uk/~gilesm/files/OPRE_2008.pdf](http://people.maths.ox.ac.uk/~gilesm/files/OPRE_2008.pdf)

[15] M. B. Giles, "Improved multilevel Monte Carlo convergence using the Milstein scheme," in *Monte Carlo and Quasi-Monte Carlo Methods 2006*. Springer, 2008, pp. 343-358. [Online]. Available: [http://people.maths.ox.ac.uk/~gilesm/files/mcqmc06.pdf](http://people.maths.ox.ac.uk/~gilesm/files/mcqmc06.pdf)

[16] M. B. Giles and B. J. Waterhouse, "Multilevel quasi-Monte Carlo path simulation," in *Advanced Financial Modelling*, Radon Series on Computational and Applied Mathematics. de Gruyter, 2009, pp. 165-181. [Online]. Available: [http://people.maths.ox.ac.uk/~gilesm/files/radon.pdf](http://people.maths.ox.ac.uk/~gilesm/files/radon.pdf)

[17] A. B. Owen, "A randomized Halton algorithm in R," arXiv preprint arXiv:1706.02808, 2017.

[18] B. D. Keister, "Multidimensional quadrature algorithms," *Computers in Physics*, vol. 10, pp. 119-122, 1996.

[19] P. L'Ecuyer and D. Munger, "LatticeBuilder: A general software tool for constructing rank-1 lattice rules," *ACM Transactions on Mathematical Software*, vol. 42, 2015. doi: 10.1145/2754929

[20] G. Fischer, Z. Carmon, G. Zauberman, and P. L'Ecuyer, "Good parameters and implementations for combined multiple recursive random number generators," *Operations Research*, vol. 47, pp. 159-164, 1999. doi: 10.1287/opre.47.1.159

[21] I. M. Sobol', V. I. Turchaninov, Yu. L. Levitan, and B. V. Shukhman, "Quasi-random sequence generators," Keldysh Institute of Applied Mathematics, Russian Academy of Sciences, Moscow, 1992.

[22] I. Sobol, D. Asotsky, A. Kreinin, and S. Kucherenko, "Construction and comparison of high-dimensional Sobol' generators," *Wilmott*, vol. 2011, no. 56, 2011. doi: 10.1002/wilm.10056

[23] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, et al., "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems 32*, H. Wallach, H. Larochelle, A. Beygelzimer, F. d'Alche-Buc, E. Fox, and R. Garnett, Eds. Curran Associates, Inc., 2019, pp. 8024-8035.

[24] S. Joe and F. Y. Kuo, "Constructing Sobol sequences with better two-dimensional projections," *SIAM Journal on Scientific Computing*, vol. 30, pp. 2635-2654, 2008.

[25] P. Bratley and B. L. Fox, "Algorithm 659: Implementing Sobol's quasirandom sequence generator," *ACM Transactions on Mathematical Software*, vol. 14, no. 1, pp. 88-100, 1988. doi: 10.1145/42288.214372

[26] P. L'Ecuyer, P. Marion, M. Godin, and F. Puchhammer, "A tool for custom construction of QMC and RQMC point sets," in *Monte Carlo and Quasi-Monte Carlo Methods 2020*.

[27] P. Kumaraswamy, "A generalized probability density function for double-bounded random processes," *Journal of Hydrology*, vol. 46, pp. 79-88, 1980.

[28] D. Li, "Reliable quasi-Monte Carlo with control variates," Master's thesis, Illinois Institute of Technology, 2016.

[29] D. H. Bailey, J. M. Borwein, and R. E. Crandall, "Box integrals," *Journal of Computational and Applied Mathematics*, vol. 206, no. 1, pp. 196-208, 2007. doi: 10.1016/j.cam.2006.06.010

[30] A. B. Owen, "Monte Carlo theory, methods and examples," 2013.
