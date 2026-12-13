"""Benchmark the models against kociemba on uniformly random cubes (seed 2026)."""
import argparse, csv, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kociemba
import numpy as np
import torch
from rubik.cube import FACES, MOVES, NORMALS, apply, index, is_solved, random_state
from rubik.model import load_model
from rubik.search import beam_search

# sticker order expected by kociemba: faces U R F D L B, row by row
_ROWS = {"U": lambda r, c: (c-1, 1, r-1), "R": lambda r, c: (1, 1-r, 1-c),
         "F": lambda r, c: (c-1, 1-r, 1), "D": lambda r, c: (c-1, -1, 1-r),
         "L": lambda r, c: (-1, 1-r, c-1), "B": lambda r, c: (1-c, 1-r, -1)}
KMAP = [index[(_ROWS[f](r, c), tuple(int(v) for v in NORMALS[FACES.index(f)]))]
        for f in "URFDLB" for r in range(3) for c in range(3)]


def kociemba_solver(limit):
    def solve(s):
        sol = kociemba.solve("".join(FACES[s[i]] for i in KMAP), max_depth=limit)
        return [MOVES.index(m) for m in sol.split()]
    return solve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--models", nargs="+", default=["models/original.pt", "models/podado.pt"])
    p.add_argument("--widths", nargs="+", type=int, default=[1024, 4096])
    p.add_argument("--out", default="results/benchmark_local.csv")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    cubes = [random_state(rng) for _ in range(1000)][:a.n]

    solvers = {f"kociemba_{k}": kociemba_solver(k) for k in (22, 21)}
    for path in a.models:
        model = load_model(path, device)
        for w in a.widths:
            solvers[f"{Path(path).stem}_beam{w}"] = lambda s, m=model, w=w: beam_search(m, s, w)

    rows = []
    for name, solve in solvers.items():
        solve(cubes[0])  # warm-up, not timed
        for i, s in enumerate(cubes):
            t = time.perf_counter()
            sol = solve(s)
            sec = time.perf_counter() - t
            ok = sol is not None and is_solved(apply(s, [MOVES[m] for m in sol]))
            rows.append(dict(solver=name, cube=i, solved=int(ok), length=len(sol) if ok else "",
                             seconds=sec, solution=" ".join(MOVES[m] for m in sol) if ok else ""))
        mine = rows[-len(cubes):]
        lengths = [r["length"] for r in mine if r["solved"]]
        print(f"{name:24s} solved={len(lengths)/len(cubes):.1%} "
              f"length={np.mean(lengths) if lengths else float('nan'):.2f} "
              f"median={1000*np.median([r['seconds'] for r in mine]):.0f}ms")
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
