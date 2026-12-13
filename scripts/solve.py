"""Solve a scramble: python scripts/solve.py "R U2 F' L D" --model models/original.pt"""
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from rubik.cube import MOVES, SOLVED, apply, is_solved
from rubik.model import load_model
from rubik.search import beam_search

p = argparse.ArgumentParser()
p.add_argument("scramble", help="moves such as \"R U2 F'\"")
p.add_argument("--model", default="models/original.pt")
p.add_argument("--width", type=int, default=1024)
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
state = apply(SOLVED, a.scramble)
model = load_model(a.model, device)
t = time.perf_counter()
sol = beam_search(model, state, a.width)
if sol is None:
    sys.exit("Not solved; try a larger --width")
names = [MOVES[m] for m in sol]
assert is_solved(apply(state, names))
print(f"{len(names)} moves in {time.perf_counter() - t:.2f}s:", " ".join(names))
