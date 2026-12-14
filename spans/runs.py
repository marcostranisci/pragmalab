"""List the GEPA runs of the grid (one line per run: version task reflector fold), or their status.

    python spans/runs.py list   --out $SPANS_OUT [--versions ...] [--tasks ...] [--reflectors ...] [--folds ...]
    python spans/runs.py status --out $SPANS_OUT
    python spans/runs.py summary --out $SPANS_OUT   # one line per finished run: val score seed -> best, test scores

Grid: every task model x every reflection model (the same model included) x corpus version x fold (0..folds-1,
and 'all': the instruction used on unseen data). `list` prints only the runs without report.json.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, versions  # noqa: E402


def grid(cfg, versions_=None, tasks=None, reflectors=None, folds=None):
    models = list(cfg["models"])
    folds = folds or [str(k) for k in range(int(cfg["folds"]))] + ["all"]
    for v in versions_ or versions(cfg):
        for t in tasks or models:
            for r in reflectors or models:
                for f in folds:
                    yield v, t, r, f


def run_dir(out, v, t, r, f):
    return Path(out) / v / f"{t}__{r}" / (f if f == "all" else f"fold{f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "status", "summary"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    ap.add_argument("--versions", nargs="*")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--reflectors", nargs="*")
    ap.add_argument("--folds", nargs="*")
    a = ap.parse_intermixed_args()
    cfg = load_config(a.config)
    runs = list(grid(cfg, a.versions, a.tasks, a.reflectors, a.folds))
    done = [x for x in runs if (run_dir(a.out, *x) / "report.json").exists()]
    if a.command == "list":
        for x in runs:
            if x not in done:
                print(*x)
        return
    if a.command == "summary":
        import json
        print(f"{'version':14} {'task':11} {'reflector':11} {'fold':4} {'cand':>4} {'val seed':>8} {'val best':>8} "
              f"{'test seed':>9} {'test best':>9} {'parse err':>9} {'min':>5}")
        for x in done:
            r = json.load(open(run_dir(a.out, *x) / "report.json"))
            v = r["version"]
            print(f"{v:14} {r['task']:11} {r['reflector']:11} {r['fold']:4} {r['candidates']:4d} "
                  f"{r['val_score_seed']:8.3f} {r['val_score_best']:8.3f} "
                  f"{r.get(f'test_seed_{v}_score', float('nan')):9.3f} {r.get(f'test_best_{v}_score', float('nan')):9.3f} "
                  f"{r.get('test_best_parse_errors', float('nan')):9.3f} {r['minutes']:5.0f}")
        return
    started = [x for x in runs if x not in done and (run_dir(a.out, *x) / "gepa").exists()]
    print(f"{len(done)}/{len(runs)} runs done, {len(started)} started (resume from gepa/), "
          f"{len(runs) - len(done) - len(started)} not started")
    for x in started:
        print("  started:", *x)


if __name__ == "__main__":
    main()
