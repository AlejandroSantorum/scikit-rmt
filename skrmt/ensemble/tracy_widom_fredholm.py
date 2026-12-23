"""Tracy-Widom distribution from Fredholm determinants

This module evaluates the Tracy-Widom distribution functions for beta = 1, 2 and 4 with
Bornemann's method. The CDFs are given by Fredholm determinants of one symmetric integral
operator on the half-line (0, inf), built from the Airy function Ai:

    V_s(x,y) = Ai(s + (x+y)/2) / 2

    F_1(s) = det(I - V_s)
    F_2(s) = det(I - V_s) det(I + V_s)
    F_4(s) = (det(I - V_r) + det(I + V_r)) / 2,  r = sqrt(2) s

Gauss-Legendre quadrature (Nystrom method) turns the operator into a small symmetric matrix.
Its eigenvalues l_i give both determinants, det(I - V_s) = exp(a - b) and
det(I + V_s) = exp(a + b), with

    a = sum_i log(1 - l_i^2) / 2,  b = sum_i atanh(l_i)

so F_1 = exp(a - b), F_2 = exp(2a) and F_4 = exp(a) cosh(b), with a and b at r for F_4. The
survival functions are then computed without subtracting F from 1, so they keep their relative
accuracy in the right tail, where F rounds to 1:

    1 - F_1 = -expm1(a - b),  1 - F_2 = -expm1(2a),  1 - F_4 = -expm1(a) - 2 exp(a) sinh(b/2)^2

The PDFs use the derivatives of the eigenvalues, dl_i/ds = v_i^T (dV_s/ds) v_i, where v_i is
the eigenvector of l_i.

References:
    - Bornemann, F.
        "On the numerical evaluation of Fredholm determinants".
        Mathematics of Computation. 79 (2010): 871-915.
    - Bornemann, F.
        "On the numerical evaluation of distributions in random matrix theory: a review".
        Markov Processes and Related Fields. 16 (2010): 803-866.
    - Ferrari, P.L. and Spohn, H.
        "A determinantal formula for the GOE Tracy-Widom distribution".
        Journal of Physics A: Mathematical and General. 38 (2005): L557-L561.

"""

from typing import Tuple, Union
import numpy as np
from scipy.special import airy


# Number of Gauss-Legendre nodes. The error stops decreasing at about 40 nodes.
_NUM_NODES = 40
# The half-line is cut at a length x where V_s(x,0)^2 is below exp(-4/3 * 31) ~ 1e-18, relative
# to V_s(0,0)^2 if s > 0.
_DECAY = 31.0


class TW_Fredholm:
    """Provide the Tracy-Widom distribution functions for beta = 1, 2, or 4, computed from
    Fredholm determinants.

    The relative error of the CDF, the survival function and the PDF is below 1e-10 for x >= -5,
    including the right tail. The error of the CDF and the PDF grows further left, where both are
    close to 0: at x = -8 it is about 1e-7 for beta = 1 and 2, and 1e-3 for beta = 4. Each value
    takes 1 to 2 ms.

    References:
        - Bornemann, F.
            "On the numerical evaluation of Fredholm determinants".
            Mathematics of Computation. 79 (2010): 871-915.
        - Bornemann, F.
            "On the numerical evaluation of distributions in random matrix theory: a review".
            Markov Processes and Related Fields. 16 (2010): 803-866.
        - Ferrari, P.L. and Spohn, H.
            "A determinantal formula for the GOE Tracy-Widom distribution".
            Journal of Physics A: Mathematical and General. 38 (2005): L557-L561.
    """

    def __init__(self, beta: int = 1) -> None:
        """Construct a TW_Fredholm class for a given beta.

        Args:
            beta (int, default=1): The beta value of the Tracy-Widom distribution.
                Can only be 1, 2, or 4; otherwise a ValueError will raise.
        """
        if beta not in [1,2,4]:
            raise ValueError(f"Error: invalid beta. It has to be 1,2 or 4. Provided beta = {beta}.")

        self.beta = beta
        nodes, weights = np.polynomial.legendre.leggauss(_NUM_NODES)
        self.__nodes = (nodes + 1) / 2          # nodes and weights on (0, 1)
        self.__sqrt_weights = np.sqrt(weights / 2)
        self.__upper = np.triu_indices(_NUM_NODES)

    def __eigvals(self, s: float) -> Tuple[np.ndarray, np.ndarray]:
        """Computes the eigenvalues of V_s and their derivatives with respect to s."""
        length = 2 * ((max(s, 0.0)**1.5 + _DECAY)**(2/3) - s)
        x = length * self.__nodes
        sqrt_w = np.sqrt(length) * self.__sqrt_weights

        i, j = self.__upper
        airy_s, dairy_s = airy(s + (x[i] + x[j]) / 2)[:2]
        kernel, dkernel = np.empty((2, _NUM_NODES, _NUM_NODES))
        kernel[i, j] = kernel[j, i] = sqrt_w[i] * sqrt_w[j] * airy_s / 2
        dkernel[i, j] = dkernel[j, i] = sqrt_w[i] * sqrt_w[j] * dairy_s / 2

        eigvals, eigvecs = np.linalg.eigh(kernel)
        return eigvals, np.sum(eigvecs * (dkernel @ eigvecs), axis=0)

    def __cdf_sf_pdf(self, s: float) -> Tuple[float, float, float]:
        """Computes F(s), 1 - F(s) and the derivative of F(s)."""
        if np.isnan(s):
            return np.nan, np.nan, np.nan

        scale = np.sqrt(2) if self.beta == 4 else 1.0
        # F underflows below -100 and 1 - F underflows above 200
        eigvals, deigvals = self.__eigvals(min(max(scale * s, -100.0), 200.0))
        # far in the left tail, where F(s) is below 1e-22, the eigenvalues round to 1
        if np.max(np.abs(eigvals)) >= 1.0:
            return 0.0, 1.0, 0.0

        a, b = np.sum(np.log1p(-eigvals**2)) / 2, np.sum(np.arctanh(eigvals))
        deigvals = scale * deigvals / (1.0 - eigvals**2)
        da, db = -np.sum(eigvals * deigvals), np.sum(deigvals)

        if self.beta == 4:
            cdf = np.exp(a) * np.cosh(b)
            sf = -np.expm1(a) - 2 * np.exp(a) * np.sinh(b / 2)**2
            pdf = np.exp(a) * (da * np.cosh(b) + db * np.sinh(b))
        else:
            log_cdf, dlog_cdf = (a - b, da - db) if self.beta == 1 else (2 * a, 2 * da)
            cdf = np.exp(log_cdf)
            sf = -np.expm1(log_cdf)
            pdf = cdf * dlog_cdf

        # rounding can make them slightly negative far in the tails
        return cdf, max(0.0, sf), max(0.0, pdf)

    def __evaluate(self, x: Union[float, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes the CDF, the survival function and the PDF at every value of x."""
        return np.vectorize(self.__cdf_sf_pdf, otypes=[float, float, float])(x)

    def cdf(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        r"""Return the cumulative distribution function at x.
        :math:`cdf(x) = \mathbb{P}(TW < x)`.

        Args:
            x (float or array-like): value to evaluate the cdf.

        Returns:
            y (float or array-like): result of y = cdf(x).
        """
        return self.__evaluate(x)[0][()]

    def sf(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        r"""Return the survival function at x.
        :math:`sf(x) = 1 - cdf(x) = \mathbb{P}(TW > x)`.

        Args:
            x (float or array-like): value to evaluate the survival function.

        Returns:
            y (float or array-like): result of y = sf(x).
        """
        return self.__evaluate(x)[1][()]

    def pdf(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        r"""Return the probability distribution function at x.
        :math:`pdf(x) = {\frac{d}{dx}} \mathbb{P}(TW < x)`.

        Args:
            x (float or array-like): value to evaluate the pdf.

        Returns:
            y (float or array-like): result of y = pdf(x).
        """
        return self.__evaluate(x)[2][()]
