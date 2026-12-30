from typing import Union, Callable

import numpy as np

from .abstract_true_measure import AbstractTrueMeasure
from ..util import ParameterError


class Density(AbstractTrueMeasure):
    r"""
    True measure for distributions with no closed form inverse cdf function.
    The measure cannot be directly used for sampling, but can be used in conjunction
    with other sampling and integration methods like acceptance rejection and
    importance sampling.
    """

    def __init__(self, d: int,
                       pdf: Union[None, Callable[[np.ndarray], np.ndarray]]=None,
                       logpdf: Union[None, Callable[[np.ndarray], np.ndarray]]=None,
                       domain: Union[None, np.ndarray]=None,
                       normalized: bool=False) -> None:
        """
        Initialize Density TrueMeasure. 

        Args:
            d (int): Dimensionality of measure domain.
            pdf (Union[None, Callable[[np.ndarray], np.ndarray]]): Callable returning numpy array
                of pdf for every sample. Inputs have shape [...,d] and outputs shape [...]
            logpdf (Union[None, Callable[[np.ndarray], np.ndarray]]): Callable returning numpy array
                of logpdf for every sample. Inputs have shape [...,d] and outputs shape [...]
            domain (Union[None, np.ndarray]): Measure domain. Shape [d,2] of stacked [lower_bound, upper_bound]. Defaults to R^d
            normalized (bool): If True, mark the density as normalized so that its integral is one. Default False.
        """
        # providing both pdf and logpdf enables future extension to provide logpdf as weight.
        # Also often logpdf is directly available and more convenient
        # as is more numerically stable
        self.pdf = pdf
        self.logpdf = logpdf
        self.d = d
        self.transform = self # mark as non wrapper
        self.normalized = normalized

        self.range = np.stack([-np.full(d, np.inf), np.full(d, np.inf)], axis=1)
        if domain is None:
            self.domain = np.stack([-np.full(d, np.inf), np.full(d, np.inf)], axis=1)
        else:
            self.domain = domain
        if self.domain.shape != (d, 2):
            raise ParameterError(f"specified domain has shape {self.domain.shape} but has to be {(d,2)} ndarray of domain lower bounds (first col) and upper bounds (second col)")
        preamble = "Density true measure requires"
        if self.pdf is None and self.logpdf is None:
            raise ParameterError(preamble+" at least one of pdf or logpdf, but none provided")
        if self.pdf is not None and not callable(self.pdf):
            raise ParameterError(preamble+f" pdf to be callable but got {type(pdf)}")
        if self.logpdf is not None and not callable(self.logpdf):
            raise ParameterError(preamble+f" logpdf to be callable but got {type(logpdf)}")
        super().__init__()

    def _weight(self, x: np.ndarray) -> np.ndarray:
        result = None
        if self.logpdf is not None:
            result = np.exp(self.logpdf(x))
        elif self.pdf is not None:
            result = self.pdf(x)
        assert result is not None # covered by initialization already but here for type inference
        return result

    # this must be defined to be able to use inside ImportanceSampling
    def _map_effective_range(self, input_range):
        return self.range
