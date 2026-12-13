# Rubik's Cube solver with a compact Transformer

A 0.71M-parameter Transformer trained only on random scrambles generated from the solved cube,
combined with beam search.

![Benchmark](results/benchmark.png)

## Results
1,000 uniformly random cubes, half-turn metric.

| Solver | Solved | Mean moves | Median time | Hardware |
|---|---|---|---|---|
| Kociemba, limit 22 | 100% | 20.79 | 16 ms | CPU |
| Kociemba, limit 21 | 100% | 20.59 | 15 ms | CPU |
| Model, beam 1024 | 100% | 21.37 | 205 ms | T4 GPU |
| **Model, beam 4096** | 100% | **20.18** | 668 ms | T4 GPU |
| Pruned, beam 1024 | 99.9% | 22.00 | 204 ms | T4 GPU |
| Pruned (-38% params), beam 4096 | 100% | 20.63 | 689 ms | T4 GPU |
| Random scores, beam 4096 (50 cubes) | 0% | - | 55 ms | T4 GPU |

With beam 4096 the model's solutions are 0.41 moves shorter than Kociemba-21 (95% CI 0.32-0.50),
but it is about 45x slower and needs a GPU. This compares against length-limited Kociemba, not its
best achievable solutions, and uses a single training seed.

## Quick start
```bash
pip install -r requirements.txt
# copy original.pt and podado.pt into models/ (see models/README.md)
python scripts/solve.py "R U2 F' L D B2" --model models/original.pt
python scripts/benchmark.py --n 100
pytest
```

## What we learned
- Encoding the cube as 20 pieces helped the Transformer a lot and the MLP very little.
- Imitating Kociemba solutions did not help.
- Structured pruning removed 38% of parameters at a cost of about half a move, with no speed gain.

## Layout
| Path | Content |
|---|---|
| `rubik/` | Simulator, model and beam search |
| `scripts/` | Solve a scramble, run the benchmark |
| `notebooks/` | Full experiment record with outputs (in Spanish) |
| `results/` | Result tables extracted from the notebooks |
| `paper/` | Detailed write-up (LaTeX and PDF) |

The notebook is a historical record run across Google Colab and Kaggle; it uses platform paths and
is not meant to be executed top to bottom. The `rubik/` package is a cleaned-up version of its
inference code.

## Acknowledgements
The approach follows Takano's EfficientCube (arXiv:2106.03157). An AI assistant (Claude, by
Anthropic) helped design the experiments, write the code and draft the documentation; the
experiments were run by the author.
