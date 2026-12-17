"""Print reproducible LIBERO command shards; never starts experiments itself."""
import argparse
import csv
from pathlib import Path
import shlex
import yaml

BASE = ["native","uniform@3","fw11@2","fw11@2.5","fw11@3","fw11@4"]
PREDICTIVE = ["native","uniform@3","fw11@3","predictive1@3","predictive@3"]
# Historical native/FW-11 results are reused after provenance audit.
# Fixed TVE is decoupled by default (pass --include-tve or explicit --methods if needed).
MODULES = ["predictive1@3","predictive@3","predictive@4"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["pilot","confirm-baseline","predictive-dev","predictive-confirm","module-pilot","module-dev","module-confirm","module-full40","module-full40-extra"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="localhost")
    p.add_argument("--key", type=int, default=None, help="match audited historical seed key")
    p.add_argument("--inits", default=None, help="override only with predeclared common archive-matched starts")
    p.add_argument("--include-controls", action="store_true", help="for module phases only; explicit missing-baseline rerun")
    p.add_argument("--methods", nargs="+", default=None, help="explicit agreed method subset; include TVE-only only for missing archive controls")
    p.add_argument("--scope-out",type=Path,default=None,help="write exact planned episode keys for result audit")
    a = p.parse_args()
    config = yaml.safe_load((Path(__file__).resolve().parent.parent/"configs/representative_tasks.yaml").read_text())["libero"]
    pilot = a.phase == "pilot"
    module = a.phase.startswith("module-")
    dev = pilot or a.phase.endswith("-dev") or a.phase=="module-pilot"
    methods = MODULES if module else PREDICTIVE if a.phase.startswith("predictive-") else BASE
    if a.phase in ("module-full40","module-full40-extra") and a.methods is None:
        p.error("full-suite expansion requires explicit frozen --methods")
    if a.methods is not None:
        if not module or len(set(a.methods))!=len(a.methods):
            p.error("--methods requires a module phase and unique names")
        methods = a.methods
    if a.include_controls:
        if not module:
            p.error("--include-controls is only for module phases")
        methods = list(dict.fromkeys(["native","fw11@3","fw11@4"] + methods))
    split = config["dev" if dev else "test"]
    # The historical main table uses key 0. Confirm is disjoint by init.
    key = a.key if a.key is not None else (0 if module else split["key"])
    inits = a.inits or ("10-29" if module and not dev else split["init"])
    print("set -eu")
    selected = (
        {"libero_spatial": [0], "libero_object": [0], "libero_goal": [2], "libero_10": [3]}
        if a.phase == "module-pilot"
        else config["pilot" if pilot else "representative"]
    )
    if a.phase in ("module-full40","module-full40-extra"):
        selected = {suite: [i for i in range(10) if a.phase=="module-full40" or i not in tasks]
                    for suite,tasks in config["representative"].items()}
    if a.scope_out is not None:
        starts=[]
        for part in inits.split(","):
            lo,_,hi=part.partition("-")
            starts.extend(range(int(lo),int(hi or lo)+1))
        if len(starts)!=len(set(starts)):
            p.error("duplicate starts")
        a.scope_out.parent.mkdir(parents=True,exist_ok=True)
        with a.scope_out.open("w",newline="") as f:
            w=csv.writer(f); w.writerow(["suite","task","init","key"])
            w.writerows((suite,task,i,key) for suite,tasks in selected.items() for task in tasks for i in starts)
    for suite, tasks in selected.items():
        args = ["python","scripts/run_libero.py","--methods",*methods,
                "--suites",suite,"--tasks",",".join(map(str,tasks)),
                "--inits",inits,"--key",str(key),
                "--seeded","--host",a.host,"--port",str(a.port),"--out",a.out.rstrip("/")+"/"+suite+".csv"]
        if module or a.phase.startswith('predictive-'):
            args += ['--trace-dir', a.out.rstrip('/')+'/traces/'+suite]
        print(" ".join(shlex.quote(x) for x in args))


if __name__ == "__main__":
    main()
