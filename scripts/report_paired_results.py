"""One policy/benchmark at a time: strict episode matching and paired metrics.
Input CSVs use run_libero.py columns. Explicitly select planned method names.
No silently dropped duplicates, absent pairs, or mismatched task populations.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

KEY = ("suite","task","init","key")


def read(paths, methods, scope=None):
    by = {m:{} for m in methods}
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["method"] not in by:
                    continue
                k = tuple(r[x] for x in KEY)
                if scope is not None and k not in scope:
                    continue
                e = by[r["method"]]
                if k in e:
                    raise ValueError("duplicate episode %s %s" % (r["method"], k))
                s, t = int(r["success"]), int(r["steps"])
                if s not in (0,1) or t <= 0:
                    raise ValueError("invalid episode %s" % (k,))
                e[k] = dict(success=s, steps=t, queries=int(r["queries"]),
                            seconds=float(r["seconds"]) if r.get("seconds") else None)
    return by


def ratio(a, b, field):
    if not a or any(x[field] is None for x in a+b):
        return None
    den = sum(x[field] for x in b)
    return float(sum(x[field] for x in a)/den) if den > 0 else None


def mean(rows, field):
    v = [x[field] for x in rows if x[field] is not None]
    return float(np.mean(v)) if v and len(v)==len(rows) else None


def compare(by, reference, boot=2000, scope=None):
    common = sorted(set.intersection(*(set(e) for e in by.values())))
    if not common:
        raise ValueError("no all-method common starts: check archived seed/task coverage")
    success_common = [k for k in common if all(e[k]["success"] for e in by.values())]
    report, pairs = [], []
    for m,e in by.items():
        a = [by[reference][k] for k in common]
        b = [e[k] for k in common]
        delta = np.array([y["success"]-x["success"] for x,y in zip(a,b)])
        joint = [(x,y) for x,y in zip(a,b) if x["success"] and y["success"]]
        jx,jy = [x for x,y in joint],[y for x,y in joint]
        groups = [np.array([i for i,k in enumerate(common) if k[:2]==task])
                  for task in sorted({k[:2] for k in common})]
        rng = np.random.default_rng(0)
        ci = None
        if len(groups)>1 and boot>0:
            ds = [100*float(delta[np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])].mean()) for _ in range(boot)]
            ci = [float(x) for x in np.percentile(ds,[2.5,97.5])]
        successes = sum(x["success"] for x in b)
        report.append(dict(method=m, recorded=len(e), common_starts=len(common),
             outside_common=len(e)-len(common), tasks=len(groups), success_count=successes,
             sr_pct=100*successes/len(b), reference_sr_pct=100*sum(x["success"] for x in a)/len(a),
             delta_sr_pp=100*float(delta.mean()), delta_sr_ci=ci,
             wins=int((delta>0).sum()), losses=int((delta<0).sum()),
             pair_joint_success=len(joint), rs_pair=ratio(jx,jy,"steps"),
             all_methods_joint_success=len(success_common),
             rs_all_success=ratio([by[reference][k] for k in success_common],[e[k] for k in success_common],"steps"),
             wall_speedup_pair=ratio(jx,jy,"seconds"), mean_steps=mean(b,"steps"),
             mean_queries=mean(b,"queries"), mean_wall_seconds=mean(b,"seconds"),
             steps_per_success=sum(x["steps"] for x in b)/successes if successes else None,
             wall_seconds_per_success=sum(x["seconds"] for x in b)/successes if successes and all(x["seconds"] is not None for x in b) else None))
    for k in common:
        for m,e in by.items():
            pairs.append(dict(zip(KEY,k), method=m, **e[k]))
    union=scope if scope is not None else set.union(*(set(e) for e in by.values()))
    missing=[dict(zip(KEY,k),method=m) for m,e in by.items() for k in sorted(union-set(e))]
    return report,pairs,missing


def write_csv(path, rows, fields=None):
    with open(path,"w",newline="") as f:
        if fields is None:
            fields=list(rows[0]) if rows else []
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",nargs="+",required=True)
    p.add_argument("--methods",nargs="+",required=True)
    p.add_argument("--reference",default="native")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scope",type=Path,required=True,help="CSV of exact planned suite,task,init,key; excludes out-of-scope archive rows")
    a=p.parse_args()
    if a.reference not in a.methods or len(set(a.methods))!=len(a.methods):
        p.error("reference must occur once in methods")
    a.out.mkdir(parents=True,exist_ok=True)
    with a.scope.open(newline="") as f:
        raw_scope=[tuple(r[x] for x in KEY) for r in csv.DictReader(f)]
    scope=set(raw_scope)
    if not scope or len(scope)!=len(raw_scope):
        p.error("scope must contain unique planned starts")
    report,pairs,missing=compare(read(a.csv,a.methods,scope),a.reference,scope=scope)
    write_csv(a.out/"summary.csv",report)
    write_csv(a.out/"paired_episodes.csv",pairs)
    write_csv(a.out/"missing_pairs.csv",missing,list(KEY)+["method"])
    observed=report[0]["common_starts"]
    status=dict(reference=a.reference,expected_starts=len(scope),common_starts=observed,
                missing_pairs=len(missing),complete=observed==len(scope) and not missing)
    (a.out/"audit.json").write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2))
    if not status["complete"]:
        raise SystemExit("INCOMPLETE: provisional summaries only, check missing/extra starts")


if __name__=="__main__":
    main()
