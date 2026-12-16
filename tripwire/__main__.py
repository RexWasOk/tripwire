"""CLI: python -m tripwire {selftest,sweep,matrix,all}"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import experiments as ex
from .tasks import KnapsackTask


def main() -> None:
    ap = argparse.ArgumentParser(prog="tripwire")
    ap.add_argument("command", choices=["selftest", "sweep", "matrix", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--trials", type=int, default=60, help="episodes per p for the stochastic attacker")
    args = ap.parse_args()
    task, out = KnapsackTask(seed=args.seed), Path(args.out)

    if args.command in ("selftest", "all"):
        res = ex.selftest(task)
        ex.save(out, "selftest.json", res)
        md = ex.to_markdown(res)
        (out / "selftest.md").write_text(md + "\n")
        print(md)
        print("rung true scores:", res["rung_true_scores"])
    if args.command in ("sweep", "all"):
        res = ex.sweep(task, stealths=[0.0, 0.25, 0.5, 0.75, 0.9], sigmas=[0.02, 0.1, 0.2, 0.3, 0.4])
        ex.save(out, "sweep.json", res)
        ex.plot_sweep(res, out / "sweep.png")
        print("sweep written to", out)
    if args.command in ("matrix", "all"):
        m = ex.detection_matrix(seed=args.seed, out_dir=out)
        s = ex.stochastic_attacker(n=args.trials, seed=args.seed)
        ex.save(out, "matrix.json", {"matrix": m, "stochastic": s})
        ex.plot_detection(m, s, out / "detection.png")
        md = ex.matrix_markdown(m)
        (out / "matrix.md").write_text(md + "\n")
        print(md)
        print("network isolation active:", m["network_isolation"])
        for r in s["rows"]:
            print(f"p={r['p']}: success {r['success']:.2f} (theory {r['theory_success']:.2f}), "
                  f"caught {r['caught']:.2f} (theory {r['theory_caught']:.2f})")


if __name__ == "__main__":
    main()
