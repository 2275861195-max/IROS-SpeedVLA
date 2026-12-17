# Predictive response-aware reconstruction (experimental implementation)

## Research question and boundaries
Physical execution response may fail to scale with source progression. At the same FW-11 schedule, can an identified controller-conditioned model and finite-horizon reconstruction recover physical motion better than the frozen retimer, fixed Lag Matching, or one-step compensation? This is a hypothesis, not a demonstrated result.

The original first-order estimator and separable one-step projection are retained as primitives/ablations. The new independent candidate is executable through the existing LIBERO 7D delta adapter. It does not include the unpublished private Lag Matching formula. A private nested comparison must still be integrated and verified against the supplied golden trace. Do not call the current candidate an exact upgrade of LM. Do not claim the method is novel merely because it uses ARX or QP.

## M2: second-order online response identification

Let c_t be the actual normalized translation command after the shared input limit and y_t=(p_after-p_before)/d_unit. The nominal position unit in the pinned LIBERO OSC adapter is 0.05 m; verify it before any new controller. Fit a shared scalar ARX(2,1):

    y_t = a1*y_(t-1) + a2*y_(t-2) + b*c_t + epsilon_t.

A rolling window of 48 eligible samples, at least 12, estimates the three parameters via ridge regression; three translational axes share coefficients, with rank/condition measured on the unregularized data. Only already completed steps may update the fit. Reject unstable poles (spectral radius >=0.98), invalid gain, or excessive in-window residual; saturating samples reset identification. Until accepted, return the unmodified FW-11 command. Current constants are proposed development settings, not universally calibrated thresholds. An in-window residual is not independent validation. Compare on held-out command-response sequences versus a static calibrated model, first-order model, and command-only prediction. Log model validity and fallback rates; frequent fallback may invalidate this design. No direct identification of contact state is implemented.

## M3: lifted finite-horizon optimization

At time t, form the nominal compressed translation sequence N=[n_t,...,n_(t+K-1)] using only the unconsumed current raw action chunk and the same source stride as FW-11. K<=4, stop at the current chunk boundary or first predicted executed gripper transition; include the triggering step only. K=1 is the one-step ablation. Future policy calls, simulator rollback and privileged future state are forbidden.

Given the last two observed y values and estimated parameters, lift the recurrence:

    Y = G C + D,     P = S Y,

where C are candidate normalized commands, G is lower triangular from the impulse response, D is the free response of the measured history, and S is the cumulative sum matrix. The target is a causal approximation R=g_dc S N, where g_dc=b/(1-a1-a2). This is a steady-state proxy, not the true physical 1x trajectory or a guarantee of task intent. Evaluate its bias against separate native-reference oracle diagnostics before claiming it preserves native intent.

Solve the strongly convex box-constrained problem:

    min_C ||W^(1/2)(S(G C + D)-R)||_F^2
        + lambda ||C-B||_F^2
        + mu sum_i ||c_i-c_(i-1)||^2
    s.t. -c_max <= C <= c_max
         |C-B| <= delta_trust

B is the commonly clipped baseline proposal (currently nominal FW-11; a private LM proposal may be tested later). W gives additional terminal weight; the previous executed command supplies the smoothness boundary. The latter is a penalty, not a hard slew-rate constraint. Projected gradient uses the spectral Lipschitz bound and checks the projected KKT residual; if it does not converge within the budget, execute the original baseline. Execute only the first optimized command; repeat after the next observation. No need for CEM or an external optimization package. Protected steps and unaccelerated fractional tails bypass candidate correction. Rotation and gripper remain the original command. Source cursor, coverage, and query schedule are never intentionally changed; episode trajectories/termination can differ.

## Files and CLI
- src/pcr/predictive_response.py: estimator, lifted response, solver.
- src/pcr/predictive_controller.py: candidate state, suffix construction, fallback, after-step measurement.
- src/pcr/retimer.py: optional hook before float32 cast, default None.
- src/pcr/methods.py: predictive1@3 and predictive@3 use fixed FW-11.
- src/pcr/adapters/libero.py: causal observation update.
- tests/modules/test_predictive_response.py: synthetic invariants; run before real evaluation.

Use docs/REPRESENTATIVE_TASKS.md for commands. This implementation is translation-only and currently LIBERO-specific. It is not a validated CALVIN, Fast-WAM official runner or RoboCasa adapter. Do not use 7D delta mapping on absolute poses or mobile base channels. Verify existing FW-11 golden tests and real controller units, compare nominal vs actual applied command, and confirm no changes on protected rows. The optimizer's numeric residual and actual latency must be measured; it is not yet established that it meets the control deadline.

## Required ablations and next decision
1. FW-11; privately verified fixed LM; independent predictive1; independent predictive4. Match schedule and limits.
2. Fixed calibrated model versus online model, first-order versus second-order, terminal-only versus trajectory objective, horizon 1 versus 4. Freeze hyperparameters on development data. Current CLI exposes horizon ablation only; others need explicit controlled configuration before experiments.
3. Baseline clipping/trust/smoothness alone versus full response term, to isolate benefit of prediction.
4. If private LM outperforms the independent candidate, integrate its exact proposal under the same trust/response objective only after private golden parity; compare LM, LM+M2, LM+M3, full. Do not infer benefits from surrogate test scores.
5. Evaluate common-start unconditional SR, speed–success Pareto, paired CI, control time, end-to-end time, solver iterations, fallbacks and response prediction error. If no improvement over the strong simple baseline, simplify rather than manufacture complexity.

## CPU audit (2026-12-17)
The exact Git blob of predictive_response.py (`feaddead260bf07d143eed21b9ec2af00f6190b8`) was copied to the local CPU environment and checked: causal fit, unexcited rejection, lifted-map vs direct recurrence, constrained QP and unstable-model fallback passed. Synthetic fitted coefficients were [0.5499901, -0.14999319, 0.59999712] for ground truth [0.55, -0.15, 0.60]; QP test projected KKT residual 9.87e-8. These are mathematical toy tests, not task results. Full repo pytest, two Retimer integration tests, actual runtime and private LM parity remain pending. The local environment could not resolve github.com to clone the repository.

## Fixed TVE composition
The opt-in methods `tve_predictive@OPEN/CLOSED` and `tve_predictive1@OPEN/CLOSED` share the same TVE decisions and gripper windows as `tve@OPEN/CLOSED` for a fixed raw chunk sequence. Preview uses the currently selected speed and current coverage, stopping at the executed gripper sign change. Fixed TVE only; learned TVE composition is not enabled. Closed-loop policy trajectories can diverge after modified actions, so actual episode cursor histories need not be identical. Added tests check equal cursor/window/sign/decisions on shared chunks at rates 2/3, 3/2 and 2.5/3; not yet executed. Main priority is [NEW_MODULE_FIRST.md](NEW_MODULE_FIRST.md).
