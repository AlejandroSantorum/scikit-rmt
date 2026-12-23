'''Tracy-Widom distribution from Fredholm determinants Test module

Testing module that checks the Tracy-Widom distribution functions computed with
Bornemann's method.
'''

import pytest
import numpy as np
from numpy.testing import assert_allclose

from skrmt.ensemble.tracy_widom_fredholm import TW_Fredholm


# (s, cdf(s), 1 - cdf(s), pdf(s)) for each beta, from Fredholm determinants in 400-bit
# arithmetic (python-flint) with 160 quadrature nodes and the PDF as a central difference.
REFERENCE_VALUES = {
    1: [
        (-4.0, 0.007567678598796401, 0.9924323214012036, 0.02059585111570425),
        (-2.0, 0.27432019790921786, 0.7256798020907821, 0.28138843090267285),
        (0.0, 0.8319080662029519, 0.16809193379704807, 0.18141957122133473),
        (2.0, 0.989597571084827, 0.010402428915173009, 0.017470054197675004),
        (4.0, 0.999779655512567, 0.00022034448743299864, 0.00047578427958227474),
        (6.0, 0.9999980591859273, 1.940814072646217e-06, 4.9738473145200656e-06),
        (10.0, 0.9999999999829179, 1.708215869527107e-11, 5.523766276450017e-11),
    ],
    2: [
        (-4.0, 0.0035445535955092003, 0.9964554464044908, 0.014291400601748643),
        (-2.0, 0.41322414250512257, 0.5867758574948775, 0.4413818018617784),
        (0.0, 0.9693728283552626, 0.03062717164473733, 0.06697530713277931),
        (2.0, 0.9998875536983092, 0.00011244630169082708, 0.0003791991116936173),
        (4.0, 0.9999999504208784, 4.957912153331047e-08, 2.1437932013537332e-07),
        (6.0, 0.9999999999961827, 3.817232659009459e-12, 1.95754121952574e-11),
        (10.0, 1.0, 2.938427133604718e-22, 1.9006393505261616e-21),
    ],
    4: [
        (-4.0, 0.006319555940356642, 0.9936804440596434, 0.02835687246681454),
        (-2.0, 0.6735086715586112, 0.3264913284413888, 0.4898927686851134),
        (0.0, 0.9985741973581685, 0.0014258026418314598, 0.005526846546652941),
        (2.0, 0.9999999166662101, 8.333378986727914e-08, 4.831018366413093e-07),
        (4.0, 0.9999999999998463, 1.5367931003100101e-13, 1.1309579105745255e-12),
        (6.0, 1.0, 1.595671686527928e-20, 1.3866583065971498e-19),
        (10.0, 1.0, 1.2644439639811044e-37, 1.3809584125187171e-36),
    ],
}


@pytest.mark.parametrize("beta", [1, 2, 4])
def test_reference_values(beta):
    """Testing the CDF, the survival function and the PDF against high-precision values.
    """
    s, cdf, sf, pdf = np.array(REFERENCE_VALUES[beta]).T
    tw = TW_Fredholm(beta=beta)

    assert_allclose(tw.cdf(s), cdf, rtol=1e-10)
    assert_allclose(tw.sf(s), sf, rtol=1e-10)
    assert_allclose(tw.pdf(s), pdf, rtol=1e-10)


@pytest.mark.parametrize("beta, mean, var, skew, kurt", [
    (1, -1.2065335745820, 1.607781034581, 0.29346452408, 0.1652429384),
    (2, -1.771086807411, 0.8131947928329, 0.224084203610, 0.0934480876),
    (4, -2.306884893241, 0.5177237207726, 0.16550949435, 0.0491951565),
])
def test_moments(beta, mean, var, skew, kurt):
    """Testing the moments of the PDF against the values published by Bornemann (2010),
    Markov Processes and Related Fields 16, Example 9.4.1.
    """
    x, weights = np.polynomial.legendre.leggauss(80)
    x, weights = 12*x, 12*weights   # integration on (-12, 12)
    prob = weights * TW_Fredholm(beta=beta).pdf(x)

    assert_allclose(np.sum(prob), 1.0, rtol=1e-10)
    tw_mean = np.sum(prob * x)
    tw_var = np.sum(prob * (x-tw_mean)**2)
    assert_allclose(tw_mean, mean, rtol=1e-10)
    assert_allclose(tw_var, var, rtol=1e-10)
    assert_allclose(np.sum(prob * (x-tw_mean)**3) / tw_var**1.5, skew, rtol=1e-8)
    assert_allclose(np.sum(prob * (x-tw_mean)**4) / tw_var**2 - 3, kurt, rtol=1e-8)


@pytest.mark.parametrize("beta, underflow", [(1, 103.1), (2, 67.2), (4, 47.3)])
def test_far_tails(beta, underflow):
    """Testing that the functions stay within their range far in the tails, also where the
    survival function underflows.
    """
    tw = TW_Fredholm(beta=beta)
    x = np.concatenate([np.linspace(-50, -8, 8), np.linspace(underflow-0.2, underflow+0.2, 41)])

    for values in (tw.cdf(x), tw.sf(x)):
        assert np.all((values >= 0.0) & (values <= 1.0))
    assert np.all(tw.pdf(x) >= 0.0)

    limits = np.array([-np.inf, -1e10, 1e10, np.inf, np.nan])
    assert_allclose(tw.cdf(limits), [0.0, 0.0, 1.0, 1.0, np.nan])
    assert_allclose(tw.sf(limits), [1.0, 1.0, 0.0, 0.0, np.nan])
    assert_allclose(tw.pdf(limits), [0.0, 0.0, 0.0, 0.0, np.nan])


def test_output_shape():
    """Testing that the output has the shape of the input.
    """
    tw = TW_Fredholm(beta=2)

    assert np.ndim(tw.cdf(0.0)) == 0
    assert tw.sf([-1.0, 1.0]).shape == (2,)
    assert tw.pdf(np.zeros((2, 3))).shape == (2, 3)


def test_init_raise():
    """Testing that beta values other than 1, 2 and 4 raise an exception.
    """
    with pytest.raises(ValueError):
        _ = TW_Fredholm(beta=3)
