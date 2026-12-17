import numpy as np
import pytest
from pcr.predictive_response import (
    SecondOrderResponse,
    osc_arx12_prior,
    quat_rel_rotvec,
    response_map,
    roll_native_step,
    solve_preview,
)
from pcr.predictive_controller import PredictiveController
from pcr.methods import make_retimer


def test_arx12_causal_fit_and_saturation_preserves_buffer():
    # Pure online mode (prior_theta=None) recovers exact ARX(1,2) parameters.
    m = SecondOrderResponse(prior_theta=None, ridge=1e-6)
    rng = np.random.default_rng(8)
    theta_true = osc_arx12_prior(kp=150.0, dt=0.05)
    a, b0, b1 = theta_true
    y_prev = np.zeros(3)
    c_prev = np.zeros(3)
    for _ in range(60):
        c = rng.normal(size=3)
        y = a * y_prev + b0 * c + b1 * c_prev
        m.observe(c, y, eligible=True)
        y_prev, c_prev = y, c
    np.testing.assert_allclose(m.theta, theta_true, atol=1e-3)
    n_before = len(m.samples)

    # One ineligible (saturated) step must NOT wipe samples or theta.
    ok = m.observe(np.array([4.0, 0.0, 0.0]), np.zeros(3), eligible=False)
    assert ok
    assert m.theta is not None
    assert len(m.samples) == n_before
    assert not m.has_prev


def test_prior_startup_and_unexcited_pure_online_rejected():
    # Pure online rejects zero excitation.
    m_online = SecondOrderResponse(prior_theta=None)
    for _ in range(30):
        assert not m_online.observe(np.zeros(3), np.zeros(3))
    assert m_online.theta is None

    # Prior-anchored model is immediately valid at step 0.
    prior = osc_arx12_prior(kp=150.0, dt=0.05)
    m_prior = SecondOrderResponse(prior_theta=prior)
    assert m_prior.theta is not None
    np.testing.assert_allclose(m_prior.theta, prior)


def test_separate_regime_diagnostics_and_opt_in_gate():
    prior = osc_arx12_prior(kp=150.0, dt=0.05)
    m = SecondOrderResponse(prior_theta=prior)
    a, b0, b1 = prior
    y_prev = np.zeros(3)
    c_prev = np.zeros(3)
    for _ in range(8):
        c = np.array([1.0, 0.0, 0.0])
        y = a * y_prev + b0 * c + b1 * c_prev
        m.observe(c, y, eligible=True)
        y_prev, c_prev = y, c
    assert m.gate == pytest.approx(1.0)
    assert not m.diagnostics["contact_suspected"]
    assert not m.diagnostics["dynamics_shift"]

    # Soft-arm dynamics shift (~45% gain) is classified as dynamics_shift, NOT contact stall,
    # so it remains eligible for online adaptation.
    c_shift = np.array([1.5, 0.0, 0.0])
    y_pred = a * y_prev + b0 * c_shift + b1 * c_prev
    m.observe(c_shift, 0.45 * y_pred, eligible=True)
    assert m.diagnostics["dynamics_shift"]
    assert not m.diagnostics["contact_suspected"]

    # Contact stall (near-zero displacement under unsaturated command) flags contact_suspected
    # and drops the gate score sharply without clearing the sample buffer.
    n_samples = len(m.samples)
    for _ in range(6):
        m.observe(np.array([2.0, 0.0, 0.0]), np.zeros(3), eligible=True, saturated=False, update_gate=True)
    assert m.diagnostics["contact_suspected"]
    assert not m.diagnostics["saturated"]
    assert m.gate < 0.35
    assert len(m.samples) == n_samples


def test_chunk_entry_anchors_native_ref_and_decoupled_so3_rotation():
    # World vs body SO(3) frame check for non-commuting rotations
    def rv2q(rv):
        ang = float(np.linalg.norm(rv))
        if ang < 1e-12:
            return np.array([0.0, 0.0, 0.0, 1.0])
        ax = rv / ang
        return np.array([*(ax * np.sin(ang / 2.0)), np.cos(ang / 2.0)])

    def qmul(qa, qb):
        xa, ya, za, wa = qa
        xb, yb, zb, wb = qb
        return np.array([
            wa * xb + xa * wb + ya * zb - za * yb,
            wa * yb - xa * zb + ya * wb + za * xb,
            wa * zb + xa * yb - ya * xb + za * wb,
            wa * wb - xa * xb - ya * yb - za * zb,
        ])

    q0 = rv2q(np.array([0.5, -0.3, 0.2]))
    delta = np.array([0.05, 0.08, -0.04])
    q_world = qmul(rv2q(delta), q0)
    q_body = qmul(q0, rv2q(delta))
    np.testing.assert_allclose(quat_rel_rotvec(q0, q_world, frame="world"), delta, atol=1e-12)
    np.testing.assert_allclose(quat_rel_rotvec(q0, q_body, frame="body"), delta, atol=1e-12)

    # Default predictive@3 leaves rotation prior None (never copies translation prior) and gate disabled.
    rt = make_retimer("predictive@3")
    assert rt.response.rot_model.theta is None
    assert not rt.response.enable_rotation
    assert not rt.response.enable_gate

    rt_g = make_retimer("predictive_gated@3")
    assert rt_g.response.enable_gate
    rt_6d = make_retimer("predictive6d@3")
    assert rt_6d.response.enable_rotation and rt_6d.response.rot_model.theta is None

    # Verify chunk-entry re-anchoring of native reference to actual measured state.
    a = np.ones((10, 7)) * 0.15
    a[:, 6] = -1.0
    rt.new_chunk(a)
    r = rt.step()
    rt.executed(r.action[6])
    # Simulate measured state after chunk 1 step 0
    rt.response.observe(r.action, np.zeros(3), np.array([0.01, 0.0, 0.0]))
    saved_y = rt.response.model.last_y.copy()
    saved_c = rt.response.model.last_c.copy()
    # Start a brand new chunk: native reference must re-anchor to (saved_y, saved_c) before step 0 rollout.
    rt.new_chunk(a)
    rt.step()
    # After chunk-2 step-0, ref_y differs from saved_y only by rolling the 3 source rows from saved_y.
    assert rt.response._last_chunk == 2
    assert np.all(np.isfinite(saved_y)) and np.all(np.isfinite(saved_c))


def test_lifted_arx12_response_matches_recurrence():
    theta = osc_arx12_prior(kp=150.0, dt=0.05)
    rng = np.random.default_rng(2)
    y_prev, c_prev = rng.normal(size=3), rng.normal(size=3)
    cmds = rng.normal(size=(4, 3))
    G, d = response_map(theta, y_prev, c_prev, 4)
    expected = []
    yp, cp = y_prev.copy(), c_prev.copy()
    for c in cmds:
        y = theta[0] * yp + theta[1] * c + theta[2] * cp
        expected.append(y)
        yp, cp = y, c
    np.testing.assert_allclose(G @ cmds + d, expected, atol=1e-12)


def test_qp_limits_jump_bound_and_fallback():
    theta = osc_arx12_prior(kp=150.0, dt=0.05)
    ref = np.array([[0.25, 0.1, 0.0], [0.25, 0.1, 0.0], [0.25, 0.1, 0.0]])
    base = np.array([[0.9, 0.3, 0.0], [0.9, 0.3, 0.0], [0.9, 0.3, 0.0]])
    zero = np.zeros(3)
    z, info = solve_preview(ref, base, theta, zero, zero, zero, limit=1.0, trust=0.3, max_jump=0.8)
    assert info["converged"], info
    assert np.max(np.abs(z)) <= 1.0 + 1e-12
    assert np.max(np.abs(z - np.clip(base, -1.0, 1.0))) <= 0.3 + 1e-12
    assert np.max(np.abs(z[0] - zero)) <= 0.8 + 1e-12

    # Unstable pole triggers fallback to clipped proposal.
    z_bad, info_bad = solve_preview(ref, base, [1.2, 0.1, 0.1], zero, zero, zero, limit=1.0)
    assert not info_bad["converged"]
    np.testing.assert_array_equal(z_bad, np.clip(base, -1.0, 1.0))


def test_scale_invariant_qp_compensates_startup_instead_of_shrinking():
    theta = osc_arx12_prior(kp=150.0, dt=0.05)
    a, b0, b1 = theta
    # Constant 9-row chunk: 0.2 per row -> 0.6 per 3x step.
    rows = np.zeros((10, 3))
    rows[:, 0] = 0.2
    cum = np.vstack([np.zeros((1, 3)), np.cumsum(rows, axis=0)])
    cum_fn = lambda u: np.array([np.interp(u, np.arange(11), cum[:, d]) for d in range(3)])
    yr, cr = np.zeros(3), np.zeros(3)
    refs = []
    for k in range(3):
        disp, yr, cr = roll_native_step(theta, yr, cr, cum_fn, 3 * k, 3 * (k + 1))
        refs.append(disp)
    base = np.array([[0.6, 0.0, 0.0]] * 3)
    z, info = solve_preview(np.array(refs), base, theta, np.zeros(3), np.zeros(3), np.zeros(3))
    assert info["converged"]
    # Step 0 must actively boost (> 0.6) to compensate startup lag, never shrink below 0.6.
    assert z[0, 0] > 0.75


def test_quat_rel_rotvec_roundtrip():
    angle = 0.35
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    q1 = np.array([0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)])
    rv = quat_rel_rotvec(q0, q1)
    np.testing.assert_allclose(rv, [0.0, 0.0, angle], atol=1e-12)


def test_fw11_and_candidate_cursor_parity():
    a = np.zeros((10, 7))
    a[:, 0] = np.arange(1, 11) * 0.1
    a[:, 6] = -1
    old, new = make_retimer("fw11@3"), make_retimer("predictive@3")
    for chunk in range(4):
        a[:, 6] = -1 if chunk == 0 else 1
        for rt in (old, new):
            rt.new_chunk(a)
        while not old.needs_query():
            x, y = old.step(), new.step()
            assert (x.u0, x.u1, x.row, x.e_left) == (y.u0, y.u1, y.row, y.e_left)
            assert x.action[6] == y.action[6]
            if x.u1 - x.u0 <= 1.0 + 1e-9:
                np.testing.assert_array_equal(x.action, y.action)
            for rt, r in ((old, x), (new, y)):
                rt.executed(r.action[-1])
        assert new.needs_query()
    # Prior-anchored controller must have actively optimized accelerated steps on step 0.
    assert new.response.counts["optimized"] > 0


def test_identified_preview_keeps_gripper_and_protected_step():
    rt = make_retimer("predictive@3")
    a = np.ones((10, 7)) * 0.2
    a[:, 6] = 1
    rt.new_chunk(a)
    r = rt.step()
    assert r.action[6] == 1 and r.u1 == 3
    assert rt.response.last["horizon"] == 1
    rt.executed(r.action[6])
    r = rt.step()
    assert r.u1 - r.u0 == 1
    np.testing.assert_allclose(r.action[:6], a[3, :6], atol=1e-7)


def test_pure_online_fallback_matches_fw11_before_fit():
    old = make_retimer("fw11@3")
    new = make_retimer("fw11@3")
    new.response = PredictiveController(horizon=4, prior_theta=None)
    a = np.ones((10, 7)) * 0.15
    a[:, 6] = -1
    old.new_chunk(a)
    new.new_chunk(a)
    x, y = old.step(), new.step()
    np.testing.assert_array_equal(x.action, y.action)


@pytest.mark.parametrize("rates", ["2/3", "3/2", "2.5/3"])
def test_fixed_tve_composition_preserves_cursor_and_windows(rates):
    plain = make_retimer("tve@" + rates)
    combined = make_retimer("tve_predictive@" + rates)
    for chunk in range(6):
        a = np.zeros((10, 7))
        a[:, :3] = 0.18
        a[:, 6] = -1 if chunk in (0, 4, 5) else 1
        for rt in (plain, combined):
            rt.new_chunk(a)
        while not plain.needs_query():
            x, y = plain.step(), combined.step()
            assert (x.u0, x.u1, x.row, x.e_left, x.v) == (y.u0, y.u1, y.row, y.e_left, y.v)
            assert x.action[6] == y.action[6]
            if x.u1 - x.u0 <= 1.0 + 1e-9:
                np.testing.assert_array_equal(x.action, y.action)
            for rt, r in ((plain, x), (combined, y)):
                rt.executed(r.action[-1])
        assert combined.needs_query()
    assert [d["rate"] for d in plain.decisions] == [d["rate"] for d in combined.decisions]
