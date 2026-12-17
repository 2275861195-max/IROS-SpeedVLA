# Response-aware candidates: M2 / M3

Status: first-order primitives below remain ablations. Second-order and horizon optimization now have an opt-in LIBERO integration, not yet validated on real policy. See REPRESENTATIVE_TASKS.md and PREDICTIVE_ALGORITHM.md. Keep existing FW-11/TVE untouched. No private LM implementation or scores are included.

## M2: causal response identification

For a calibrated translational OSC channel, define y_t=(p_after-p_before)/position_unit_m and c_t=actual applied normalized translational command. Fit y_t = alpha*y_(t-1) + beta*c_t + residual, with one shared pair of scalar coefficients initially. This is a hypothesis about local response, not a universal dynamics model. The model is updated only after observing step t. Before step t, use state from t-1; never use the actual future response. Ridge regression on a bounded rolling window is the simplest identification candidate. Report rank/condition of the unregularized design, sample count, residual, coefficients and coverage. Ridge must not disguise lack of excitation. Reject nonfinite or physically implausible fits; fall back to the matched baseline on missing data, poor fit, contact/saturation or uncalibrated units. Contact flags, if used, must be deployment-observable; oracle object states are diagnostics only.

The implementation returns a one-step estimate and coefficients, not an adaptive LM parameter. Do NOT equate alpha or beta with L without deriving and validating the mapping against the private LM reference. Compare held-out prediction error versus command-only, constant-parameter and no-history baselines. Calibrate per controller on independent data; rotation requires separate SO(3) validation. Do not infer absolute pose from normalized increments without calibration.

## M3: minimal bounded reconstruction

Input a baseline proposal b_t and desired response r_t (constructed from currently available reference only; do not use simulated future native trajectories online). With valid M2, minimize

    ||alpha*y_prev + beta*c - r_t||^2 + lambda*||c-b_t||^2

under component-wise actuator bounds and an optional per-step command change bound. For scalar beta and positive lambda, this is a separable convex quadratic. The unconstrained minimizer is

    c_star = (beta*(r_t-alpha*y_prev)+lambda*b_t)/(beta^2+lambda)

then project to the intersection of the actuator and rate boxes. This is exact for this objective, not for a coupled dynamics model. Empty intersection is a configuration error, not silently relaxed. With no model, use the same projection on the baseline proposal. Compare against ordinary clipping and rate-limit alone. This projection is intentionally simpler than multi-step QP. Add multi-step preview only if diagnostics show genuine remaining benefit under identical time budget, and use only already available actions/predictions, not oracle rollout.

Neither module changes source cursor, coverage, gripper command, protection window or query schedule. Disabled means exactly original baseline. A protected step must bypass candidate correction; any required common actuator clipping is identical across arms. For absolute pose, rotation or mobile base do not activate without representation-specific validation. Reset state once per episode; do not reset at chunk boundaries without a separate ablation. Log proposal, applied command and actual response. Measure computation separately from policy inference.

## Integration gate

1. Run tests/modules/test_response_candidates.py. CPU toy tests validate algebra, not task SR.
2. Obtain the original private LM code, golden trace and checksum. Compare every action in the same dtype, cursor and limit convention. Keep it outside this public branch.
3. Add an optional hook in Retimer.step after float64 nominal computation and before float32 cast. No hook means identical existing outputs. Do not use rounded StepResult.action as the reference for exact parity.
4. In LIBERO adapter capture pre/post pose and actual post-limit command every step; update M2 after execution. Do not reuse TVE's segment-only measurement cadence. Confirm position unit and coordinate convention empirically. Initial candidate only translation, other channels retain baseline.
5. Define the desired response causally and compare native-reference oracle separately; no future policy calls, simulator rollback or privileged state in deployment methods.
6. Run old golden tests plus exact private LM parity, reset/chunk/window/fractional/clipping tests and true policy smoke before enabling new CLI methods. Existing CLI now supports the independent second-order predictive1/predictive candidates; private LM nested variants remain unimplemented.
7. Then follow RESPONSE_EXPERIMENT_RUNBOOK.md P3/P4. Do not present candidate as final until independently measured gains.
