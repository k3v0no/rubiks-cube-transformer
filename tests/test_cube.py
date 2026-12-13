import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from rubik.cube import FACES, SOLVED, apply, is_solved, random_state
from rubik.model import Transformer, encode_cubies


def test_moves_have_the_right_order():
    for f in FACES:
        assert is_solved(apply(SOLVED, [f] * 4))
        assert is_solved(apply(SOLVED, [f, f + "'"]))
        assert (apply(SOLVED, f + "2") == apply(SOLVED, [f, f])).all()


def test_known_identity():
    assert is_solved(apply(SOLVED, ["R", "U", "R'", "U'"] * 6))


def test_model_shapes_and_parameters():
    s = torch.as_tensor(np.stack([random_state(np.random.default_rng(i)) for i in range(4)]))
    assert (encode_cubies(s).sum(-1) == 1).all()
    model = Transformer()
    assert model(s).shape == (4, 18)
    assert sum(p.numel() for p in model.parameters()) == 708_786
