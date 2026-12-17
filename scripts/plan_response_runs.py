"""Print existing LIBERO baseline commands; does not launch simulations."""
import argparse
import shlex

PILOT = {"libero_spatial":"0,3", "libero_object":"0,5",
         "libero_goal":"2,6", "libero_10":"0,4"}
METHODS = ["native","uniform@3","fw11@2","fw11@2.5","fw11@3","fw11@4"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["pilot","confirm-baseline"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    print("set -eu")
    pilot = a.phase == "pilot"
    for suite, tasks in PILOT.items():
        args = ["python","scripts/run_libero.py","--methods",*METHODS,
                "--suites",suite,"--tasks",tasks if pilot else "0-9",
                "--inits","0-9" if pilot else "10-29","--key","0" if pilot else "1",
                "--seeded","--port",str(a.port),"--out",a.out.rstrip("/")+"/"+suite+".csv"]
        print(" ".join(shlex.quote(x) for x in args))


if __name__ == "__main__":
    main()
