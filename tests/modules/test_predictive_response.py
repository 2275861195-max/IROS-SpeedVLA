import numpy as np
import pytest
from pcr.predictive_response import SecondOrderResponse, response_map, solve_preview
from pcr.methods import make_retimer


def test_second_order_causal_fit():
    m = SecondOrderResponse()
    rng = np.random.default_rng(8)
    p = q = np.zeros(3)
    for _ in range(80):
        c = rng.normal(size=3)
        y = .55*p - .15*q + .60*c
        m.observe(c, y)
        q, p = p, y
    np.testing.assert_allclose(m.theta, [.55, -.15, .60], atol=.003)
    assert not m.observe(np.zeros(3), np.zeros(3), eligible=False)
    assert m.theta is None


def test_unexcited_model_rejected():
    m = SecondOrderResponse()
    for _ in range(60):
        assert not m.observe(np.zeros(3), np.zeros(3))
    assert m.theta is None


def test_lifted_response_matches_recurrence():
    theta = np.array([.5, -.1, .6])
    rng = np.random.default_rng(2)
    p, q, c = rng.normal(size=3), rng.normal(size=3), rng.normal(size=(4,3))
    G, d = response_map(theta, [p,q], 4)
    expected = []
    for cmd in c:
        y = theta[0]*p + theta[1]*q + theta[2]*cmd
        expected.append(y)
        q,p = p,y
    np.testing.assert_allclose(G@c+d, expected, atol=1e-12)


def test_qp_limits_and_fallback():
    n = np.array([[.5,1.,0.],[1.,0.,.2],[1.,-1.,.1]])
    y = np.zeros(3)
    z, info = solve_preview(n,n,[.5,-.1,.6],[y,y],y,limit=1.,trust=.3)
    assert info["converged"], info
    assert np.max(np.abs(z)) <= 1.
    assert np.max(np.abs(z-n)) <= .3+1e-12
    z, info = solve_preview(n,n,[1.2,.1,.6],[y,y],y,limit=1.)
    assert not info["converged"]
    np.testing.assert_array_equal(z,np.clip(n,-1,1))


def test_fw11_and_candidate_cursor_parity():
    a = np.zeros((10,7))
    a[:,0] = np.arange(1,11)*.1
    a[:,6] = -1
    old, new = make_retimer("fw11@3"), make_retimer("predictive@3")
    for chunk in range(4):
        a[:,6] = -1 if chunk == 0 else 1
        for rt in (old,new):
            rt.new_chunk(a)
        while not old.needs_query():
            x,y = old.step(),new.step()
            assert (x.u0,x.u1,x.row,x.e_left)==(y.u0,y.u1,y.row,y.e_left)
            np.testing.assert_array_equal(x.action,y.action)
            for rt,r in ((old,x),(new,y)):
                rt.executed(r.action[-1])
        assert new.needs_query()


def test_identified_preview_keeps_gripper_and_protected_step():
    rt=make_retimer("predictive@3")
    rt.response.model.theta=np.array([.5,-.1,.6])
    rt.response.model.history=[np.zeros(3),np.zeros(3)]
    a=np.ones((10,7))*.2
    a[:,6]=1
    rt.new_chunk(a)
    r=rt.step()
    assert r.action[6]==1 and r.u1==3
    assert rt.response.last["horizon"]==1
    rt.executed(r.action[6])
    r=rt.step()
    assert r.u1-r.u0==1
    np.testing.assert_allclose(r.action[:6],a[3,:6],atol=1e-7)


@pytest.mark.parametrize("rates", ["2/3", "3/2", "2.5/3"])
def test_fixed_tve_composition_preserves_cursor_and_windows(rates):
    plain = make_retimer("tve@"+rates)
    combined = make_retimer("tve_predictive@"+rates)
    combined.response.model.theta = np.array([.5,-.1,.6])
    combined.response.model.history = [np.zeros(3),np.zeros(3)]
    for chunk in range(6):
        a = np.zeros((10,7))
        a[:,:3] = .18
        a[:,6] = -1 if chunk in (0,4,5) else 1
        for rt in (plain,combined):
            rt.new_chunk(a)
        while not plain.needs_query():
            x,y = plain.step(),combined.step()
            assert (x.u0,x.u1,x.row,x.e_left,x.v)==(y.u0,y.u1,y.row,y.e_left,y.v)
            assert x.action[6]==y.action[6]
            if x.u1-x.u0 <= 1.+1e-9:
                np.testing.assert_array_equal(x.action,y.action)
            for rt,r in ((plain,x),(combined,y)):
                rt.executed(r.action[-1])
        assert combined.needs_query()
    assert [d["rate"] for d in plain.decisions]==[d["rate"] for d in combined.decisions]
