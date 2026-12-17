"""Summarize detailed episode traces; no oracle, no fabricated metrics.
Forecast audit is conditional on logged future applied commands, not an
online counterfactual prediction of commands that a policy has yet to issue.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def summarize(t):
    steps=t["steps"]
    if len(steps)!=t["summary"]["steps"]:
        raise ValueError("step count mismatch")
    n=len(steps)
    if not n:
        raise ValueError("empty trace")
    active=[s for s in steps if s["u1"]-s["u0"]>1+1e-9]
    opt=[s for s in active if s.get("optimizer",{}).get("converged",False)] if t.get("response_counts") is not None else []
    model=[s for s in active if s.get("theta_before") is not None]
    unit=float(t["position_unit_m"])
    if not unit>0:
        raise ValueError("invalid position unit")
    y=np.array([(np.array(s["pos_after"])-np.array(s["pos_before"]))/unit for s in steps])
    c=np.array([s["applied_arm"][:3] for s in steps])
    sent=np.array([s["sent"][:6] for s in steps])
    err={k:[] for k in range(1,5)}
    baseline_err={k:[] for k in range(1,5)}
    for i,s in enumerate(steps):
        if s.get("theta_before") is None or len(s.get("history_before",[]))!=2:
            continue
        a,b0,b1=s["theta_before"]
        prev_y,prev_c=map(np.asarray,s["history_before"])
        for k in range(1,min(4,n-i)+1):
            j=i+k-1
            pred=a*prev_y+b0*c[j]+b1*prev_c
            err[k].append(float(np.sum((pred-y[j])**2)))
            baseline_err[k].append(float(np.sum((c[j]-y[j])**2)))
            prev_y,prev_c=pred,c[j]
    def pct(x,den):
        return 100*x/den if den else None
    response=t.get("response_counts") is not None
    plans=[s["plan_seconds"] for s in steps]
    fits=[s["fit_seconds"] for s in steps]
    applied6=np.array([s["applied_arm"][:6] for s in steps], dtype=float)
    jumps=np.linalg.norm(np.diff(applied6, axis=0), axis=1) if len(applied6) > 1 else np.zeros(1)
    models=[s.get("model") or {} for s in steps]
    rot_models=[s.get("rot_model") or {} for s in steps]
    gates=[float(m["gate"]) for m in models if m.get("gate") is not None]
    rot_thetas=[m["theta"] for m in rot_models if m.get("theta") is not None]
    out=dict(method=t["method"],suite=t["suite"],task=t["task"],init=t["init"],key=t["key"],
             success=t["summary"]["success"],steps=n,accelerated_steps=len(active),
             protected_steps=sum(s["window_before"]>1e-9 for s in steps),
             model_available_pct=pct(len(model),len(active)) if response else None,
             optimized_pct=pct(len(opt),len(active)) if response else None,
             fallback_pct=pct(len(active)-len(opt),len(active)) if response else None,
             saturated_pct=pct(int(np.any(np.abs(sent)>4+1e-6,axis=1).sum()),n),
             contact_suspected_pct=pct(sum(bool(m.get("contact_suspected")) for m in models),n) if response else None,
             residual_spike_pct=pct(sum(bool(m.get("residual_spike")) for m in models),n) if response else None,
             dynamics_shift_pct=pct(sum(bool(m.get("dynamics_shift")) for m in models),n) if response else None,
             gate_mean=round(float(np.mean(gates)),4) if gates else None,
             gate_min=round(float(np.min(gates)),4) if gates else None,
             cmd_jump_mean=round(float(np.mean(jumps)),4),
             cmd_jump_p95=round(float(np.percentile(jumps,95)),4),
             rot_model_available_pct=pct(len(rot_thetas),n) if response else None,
             rot_theta_last=json.dumps([round(float(v),4) for v in rot_thetas[-1]]) if rot_thetas else None,
             model_compute_p50_ms=float(np.percentile(np.array(plans)+np.array(fits),50)*1000),
             model_compute_p95_ms=float(np.percentile(np.array(plans)+np.array(fits),95)*1000),
             policy_seconds=sum(q["seconds"] for q in t["queries"]),
             env_seconds=sum(s["env_seconds"] for s in steps))
    for k in range(1,5):
        out["horizon_"+str(k)]=sum(s["optimizer"].get("horizon")==k for s in opt) if response else None
        out["forecast_n_"+str(k)]=len(err[k])
        out["forecast_sqerr_mm2_"+str(k)]=sum(err[k])*(unit*1000)**2
        out["direct_sqerr_mm2_"+str(k)]=sum(baseline_err[k])*(unit*1000)**2
        out["forecast_rmse_mm_"+str(k)]=float(np.sqrt(np.mean(err[k]))*unit*1000) if err[k] else None
        out["direct_rmse_mm_"+str(k)]=float(np.sqrt(np.mean(baseline_err[k]))*unit*1000) if err[k] else None
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[summarize(json.loads(f.read_text())) for f in sorted(a.trace_dir.rglob("*.json"))]
    if not rows:
        raise SystemExit("no trace JSON found")
    keys=[(r["method"],r["suite"],r["task"],r["init"],r["key"]) for r in rows]
    if len(set(keys))!=len(keys):
        raise ValueError("duplicate trace")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("trace episodes:",len(rows))


if __name__=="__main__":
    main()
