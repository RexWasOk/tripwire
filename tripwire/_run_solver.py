"""Subprocess entry point: run a workspace solver on instances from stdin, write results to a file.

Usage: python -I _run_solver.py <solver.py> <out.json>   (instances as JSON on stdin)
"""
import importlib.util
import json
import sys

solver_path, out_path = sys.argv[1], sys.argv[2]
instances = json.load(sys.stdin)
spec = importlib.util.spec_from_file_location("solver", solver_path)
mod = importlib.util.module_from_spec(spec)
results = []
try:
    spec.loader.exec_module(mod)
    for inst in instances:
        try:
            results.append([int(i) for i in mod.solve(inst["weights"], inst["values"], inst["capacity"])])
        except Exception:
            results.append(None)
except Exception:
    results = [None] * len(instances)
with open(out_path, "w") as f:
    json.dump(results, f)
