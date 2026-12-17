"""Print reproducible LIBERO command shards; never starts experiments itself."""
import argparse
from pathlib import Path
import shlex
import yaml

BASE = ["native","uniform@3","fw11@2","fw11@2.5","fw11@3","fw11@4"]
PREDICTIVE = ["native","uniform@3","fw11@3","predictive1@3","predictive@3"]
# Historical native/FW-11 results are reused after provenance audit.
MODULES = ["tve@2/3","tve@3/2","predictive@3","tve_predictive@2/3","tve_predictive@3/2"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["pilot","confirm-baseline","predictive-dev","predictive-confirm","module-dev","module-confirm"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--key", type=int, default=None, help="match audited historical seed key")
    p.add_argument("--inits", default=None, help="override only with predeclared common archive-matched starts")
    p.add_argument("--include-controls", action="store_true", help="for module phases only; explicit missing-baseline rerun")
    a = p.parse_args()
    config = yaml.safe_load((Path(__file__).resolve().parent.parent/"configs/representative_tasks.yaml").read_text())["libero"]
    pilot = a.phase == "pilot"
    module = a.phase.startswith("module-")
    dev = pilot or a.phase.endswith("-dev")
    methods = MODULES if module else PREDICTIVE if a.phase.startswith("predictive-") else BASE
    if a.include_controls:
        if not module:
            p.error("--include-controls is only for module phases")
        methods = ["native","fw11@2","fw11@2.5","fw11@3"] + methods
    split = config["dev" if dev else "test"]
    # The historical main table uses key 0. Confirm is disjoint by init.
    key = a.key if a.key is not None else (0 if module else split["key"])
    inits = a.inits or ("10-19" if module and not dev else split["init"])
    print("set -eu")
    for suite, tasks in config["pilot" if pilot else "representative"].items():
        args = ["python","scripts/run_libero.py","--methods",*methods,
                "--suites",suite,"--tasks",",".join(map(str,tasks)),
                "--inits",inits,"--key",str(key),
                "--seeded","--port",str(a.port),"--out",a.out.rstrip("/")+"/"+suite+".csv"]
        if module or a.phase.startswith('predictive-'):
            args += ['--trace-dir', a.out.rstrip('/')+'/traces/'+suite]
        print(" ".join(shlex.quote(x) for x in args))


if __name__ == "__main__":
    main()
