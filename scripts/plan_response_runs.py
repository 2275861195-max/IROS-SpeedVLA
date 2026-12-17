"""Print reproducible LIBERO command shards; never starts experiments itself."""
import argparse
from pathlib import Path
import shlex
import yaml

BASE = ["native","uniform@3","fw11@2","fw11@2.5","fw11@3","fw11@4"]
PREDICTIVE = ["native","uniform@3","fw11@3","predictive1@3","predictive@3"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["pilot","confirm-baseline","predictive-dev","predictive-confirm"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    config = yaml.safe_load((Path(__file__).resolve().parent.parent/"configs/representative_tasks.yaml").read_text())["libero"]
    pilot = a.phase == "pilot"
    dev = pilot or a.phase == "predictive-dev"
    methods = PREDICTIVE if a.phase.startswith("predictive-") else BASE
    split = config["dev" if dev else "test"]
    print("set -eu")
    for suite, tasks in config["pilot" if pilot else "representative"].items():
        args = ["python","scripts/run_libero.py","--methods",*methods,
                "--suites",suite,"--tasks",",".join(map(str,tasks)),
                "--inits",split["init"],"--key",str(split["key"]),
                "--seeded","--port",str(a.port),"--out",a.out.rstrip("/")+"/"+suite+".csv"]
        if a.phase.startswith('predictive-'):
            args += ['--trace-dir', a.out.rstrip('/')+'/traces/'+suite]
        print(" ".join(shlex.quote(x) for x in args))


if __name__ == "__main__":
    main()
