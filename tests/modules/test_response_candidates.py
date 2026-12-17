import numpy as np
import pytest
from pcr.response_model import ResponseModel
from pcr.reconstruction import reconstruct


def test_response_causal_fit():
    rng = np.random.default_rng(4)
    m = ResponseModel(window=32, min_samples=8)
    y = np.zeros(3)
    assert m.predict(y) is None
    for _ in range(40):
        c = rng.normal(size=3)
        y = .4*y + .6*c
        m.observe(c, y)
    np.testing.assert_allclose(m.params, [.4, .6], atol=.002)
    c = np.ones(3)
    np.testing.assert_allclose(m.predict(c), .4*y+.6*c, atol=.002)
    assert not m.observe(c, y, eligible=False)
    assert m.predict(c) is None


def test_no_excitation():
    m = ResponseModel()
    for _ in range(40):
        assert not m.observe(np.zeros(3), np.zeros(3))
    assert m.params is None


def test_reconstruction_and_bounds():
    b = np.array([1., -1., 3.])
    r = np.array([2., 2., 2.])
    y = np.array([.5, .5, .5])
    z = reconstruct(b, r, y, (.4, .6), lower=-1, upper=1)
    expected = np.clip((.6*(r-.4*y)+b)/1.36, -1, 1)
    np.testing.assert_allclose(z, expected)
    np.testing.assert_allclose(reconstruct(b, lower=-1, upper=1), np.clip(b,-1,1))
    np.testing.assert_allclose(reconstruct(b, previous_command=np.zeros(3), max_change=.2), [.2,-.2,.2])


def test_infeasible_bounds():
    with pytest.raises(ValueError):
        reconstruct(np.zeros(3), previous_command=np.ones(3)*10, max_change=.1)
