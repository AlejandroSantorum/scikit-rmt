'''Tracy-Widom distribution approximator Test module

Testing module that checks Tracy-Widom distribution approximator.
'''

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal

from skrmt.ensemble.tracy_widom_approximator import TW_Approximator, _derivative
from skrmt.ensemble.tracy_widom_approximator import _f, _dlnf_dx, _find_u_v
from skrmt.ensemble.tracy_widom_approximator import _para_n, _para_p, _ends_n, _ends_p
from skrmt.ensemble.tracy_widom_fredholm import TW_Fredholm


# The ends of the table, where the tail expansions take over
_TABLE_ENDS = {1: (-3.88, 3.58), 2: (-3.88, 2.48), 4: (-3.98, 0.68)}


def test_cdf_approximation():
    """Testing the approximation of the CDF.
    
    The PDF is not tested since it is the derivative of the CDF.
    """
    tw = TW_Approximator(beta=2)

    assert_almost_equal(tw.cdf(0.1), 0.9754704606594619, decimal=5)

    assert_almost_equal(tw.cdf(-1.0), 0.8072142419992853, decimal=5)
    assert_almost_equal(tw.cdf(-2.0), 0.41322414250512257, decimal=4)
    assert_almost_equal(tw.cdf(-3.0), 0.08031955293933454, decimal=4)
    assert_almost_equal(tw.cdf(-4.0), 0.0035445535955092003, decimal=4)
    assert_almost_equal(tw.cdf(-5.0), 2.135996984741116e-5, decimal=4)
    assert_almost_equal(tw.cdf(-6.0), 1.062254674124451e-8, decimal=4)
    assert_almost_equal(tw.cdf(-7.0), 2.639614767246062e-13, decimal=4)
    assert_almost_equal(tw.cdf(-8.0), 1.9859004257636574e-19, decimal=4)

    assert_almost_equal(tw.cdf(1.0), 0.9975054381493893, decimal=4)
    assert_almost_equal(tw.cdf(2.0), 0.9998875536983092, decimal=4)
    assert_almost_equal(tw.cdf(3.0), 0.9999970059566077, decimal=5)
    assert_almost_equal(tw.cdf(4.0), 0.9999999504208784, decimal=6)
    assert_almost_equal(tw.cdf(5.0), 0.9999999994682207, decimal=7)
    assert_almost_equal(tw.cdf(6.0), 0.9999999999961827, decimal=8)
    assert_almost_equal(tw.cdf(7.0), 0.9999999999999811, decimal=9)
    assert_almost_equal(tw.cdf(8.0), 0.9999999999999999, decimal=10)


@pytest.mark.parametrize("order", [5, 7])
def test_derivative_exact_on_polynomials(order):
    """Testing that the central differences are exact for polynomials of degree < order.
    """
    poly = np.polynomial.Polynomial(np.arange(1.0, order + 1.0))
    x = np.linspace(0.5, 2.0, 4)
    assert_allclose(_derivative(poly, x, dx=0.1, order=order), poly.deriv()(x), rtol=1e-12)


@pytest.mark.parametrize("beta", [1, 2, 4])
def test_tail_constants(beta):
    """Testing the values and slopes at the ends of the table, which the tail expansions are
    fitted to, against the CDF and the PDF computed from Fredholm determinants.
    """
    ib = [1, 2, 4].index(beta)
    tw = TW_Fredholm(beta=beta)
    x0, x1 = _TABLE_ENDS[beta]

    assert_allclose(_ends_n[ib], [tw.cdf(x0), -tw.pdf(x0)/tw.cdf(x0)], rtol=1e-10)
    if beta != 4:
        assert_allclose(_ends_p[ib], [tw.sf(x1), -tw.pdf(x1)/tw.sf(x1)], rtol=1e-10)


def test_find_u_v():
    """Testing that the fitted tail expansions have the given values and slopes.
    """
    left = [(-ends[0], _para_n[ib], _ends_n[ib]) for ib, ends in enumerate(_TABLE_ENDS.values())]
    right = [(_TABLE_ENDS[beta][1], _para_p[ib], _ends_p[ib]) for ib, beta in enumerate([1, 2])]

    for x, para, (f, dlnf) in left + right:
        para = list(para) + list(_find_u_v(x, f, dlnf, *para))
        assert_allclose(_f(x, *para), f, rtol=1e-12)
        assert_allclose(_dlnf_dx(x, *para), dlnf, rtol=1e-12)
