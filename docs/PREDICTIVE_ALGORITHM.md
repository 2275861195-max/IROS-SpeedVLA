# Predictive Response-Aware Reconstruction (Public Candidate)

## Research question and boundaries
Physical execution response does not scale linearly with action progression. Under the same gripper protection schedule (`FW-11`), can a causal second-order discrete response model (`ARX(1,2)`), explicit regime telemetry, and a scale-invariant finite-horizon convex QP match native-pace physical execution from the same chunk-initial physical state? This is an experimental hypothesis awaiting real-policy GPU verification.

This public module is an independent candidate implementation. It does **not** include any unpublished private formula, uses **no** simulator rollback or future policy queries at deployment, and preserves all `FW-11` cursor, coverage, and gripper-window invariants.

## M2: Prior-Anchored `ARX(1,2)` Response Identification & Regime Telemetry

For a critically damped second-order operational-space controller (OSC) in normalized delta-command units (`0.05 m` translation, `0.5 rad` rotation on LIBERO), eliminating internal velocity yields the **exact** discrete recurrence:
$$y_t = a\, y_{t-1} + b_0\, c_t + b_1\, c_{t-1}$$
where $c_t \in \mathbb{R}^3$ is the applied normalized command (after the shared `[-4, 4]` input limit) and $y_t \in \mathbb{R}^3$ is the normalized displacement (`(p_after - p_before)/0.05` for translation; `quat_rel_rotvec(q_before, q_after, frame)/0.5` on $SO(3)$ for rotation).

Key design invariants:
- **Strict separation of saturation, contact, spikes, and dynamics shift**:
  - Saturated steps (`|raw| >= limit`) and gripper protection windows (`u1 - u0 <= 1`) break only the 1-step free-motion fit link; they **never** discard the 48-sample historical buffer or valid `theta`.
  - Every step logs four distinct diagnostic signals in `model.diagnostics`: `saturated`, `contact_suspected` (near-zero motion ratio `< 0.20` under non-trivial unsaturated prediction), `residual_spike` (`rel_err > 0.50`), and `dynamics_shift` (consistent non-zero gain ratio outside `[0.75, 1.35]`, indicating online adaptation is needed rather than shutdown).
  - **Empirical residual gating is opt-in, not silently assumed**: `predictive@s` runs with `enable_gate=False` while logging the gate score and regime flags so GPU traces can verify which regimes truly require attenuation versus online update; `predictive_gated@s` enables residual attenuation as a controlled ablation.
- **Independent $SO(3)$ rotation handling (never copied from translation)**:
  - Translation (`0.05 m`) and rotation (`0.5 rad`) maintain separate `SecondOrderResponse` models, histories, and priors.
  - Relative rotation is computed directly on $SO(3)$ (`quat_rel_rotvec`), supporting both world-frame left-multiplication (`q_after * conj(q_before)`, LIBERO/robosuite `OSC_POSE` convention) and body-frame right-multiplication (`conj(q_before) * q_after`).
  - `rot_prior_theta` defaults to `None` (never blindly copies translation's prior). Default `predictive@s` compensates 3D translation while passively observing and fitting `rot_model` in traces; `predictive6d@s` activates decoupled 6-DoF compensation once rotation is independently identified or calibrated.

## M3: Strict Chunk-Start Native Reference & Scale-Invariant Convex QP

1. **Strict causal native-pace reference (identical initial state, no simulator rollback)**:
   - At episode start and whenever exiting a `1x` gripper protection window (where actual physical velocity equals native-pace velocity), the virtual native-pace (`1x`) rollout state `(y_ref, c_ref)` is anchored to the **exact same measured physical state** `(model.last_y, model.last_c)` as the real robot.
   - Across consecutive accelerated chunks and steps within a chunk, `(y_ref, c_ref)` advances strictly by rolling the already-generated raw source rows at `1x` pace through the same `ARX(1,2)` model (never overwritten with `3x/4x` accelerated velocity at chunk boundaries, so the QP cancels excess high-speed exit momentum instead of accumulating coasting drift), with zero simulator rollback.
2. **Scale-invariant strongly convex QP**:
   - Over up to $K \le 4$ future stride intervals inside the current chunk (stopping before the chunk boundary or protected steps after a predicted executed gripper transition), minimize:
     $$\min_{C} \; \|W^{1/2}(S(GC + d) - S R)\|_F^2 + \lambda_{\text{eff}} \|C - B\|_F^2 + \mu_{\text{eff}} \|D C - b_0\|_F^2$$
     subject to `-limit <= C <= limit` and optional step-0 jump bound `|C_0 - c_{prev}| <= max_jump`, with $\lambda_{\text{eff}} = \text{reg\_rel} \cdot \mathrm{tr}(H_{\text{track}})/K$ and $\mu_{\text{eff}} = \text{smooth\_rel} \cdot \mathrm{tr}(H_{\text{track}})/K$.
   - Uses an exact closed-form interior solve first (`0` iterations), falling back to Nesterov-accelerated projected gradient (FISTA with adaptive restart) when box or jump constraints are active.

## Files and CLI
- `src/pcr/predictive_response.py`: `osc_arx12_prior`, `quat_rel_rotvec`, `SecondOrderResponse`, `response_map`, `roll_native_step`, `solve_preview`.
- `src/pcr/predictive_controller.py`: `PredictiveController` (chunk-entry native reference, regime logging, opt-in gating, decoupled $SO(3)$ rotation).
- `src/pcr/methods.py`: `predictive1@s` (`horizon=1`), `predictive@s` (`horizon=4`), `predictive_gated@s` (opt-in gate ablation), `predictive6d@s` (decoupled 6-DoF ablation), plus optional fixed-TVE combinations `tve_predictive1@O/C`, `tve_predictive@O/C`.
