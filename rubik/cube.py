"""Exact cube simulator (half-turn metric). State: 54 sticker colours, faces U D R L F B."""
import numpy as np
import torch

FACES = "UDRLFB"
NORMALS = np.array([(0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)])
MOVES = [f + s for f in FACES for s in ("", "'", "2")]

stickers = []  # (piece position, sticker normal)
for n in NORMALS:
    axis = int(np.argmax(np.abs(n)))
    a, b = [i for i in range(3) if i != axis]
    for u in (-1, 0, 1):
        for v in (-1, 0, 1):
            p = n.copy(); p[a] = u; p[b] = v
            stickers.append((tuple(int(x) for x in p), tuple(int(x) for x in n)))
index = {s: i for i, s in enumerate(stickers)}


def _quarter(face, prime):
    n = NORMALS[face]
    rot = lambda v: tuple(int(x) for x in n * np.dot(n, v) + (1 if prime else -1) * np.cross(n, v))
    perm = np.arange(54)
    for src, (p, sn) in enumerate(stickers):
        if np.dot(p, n) == 1:
            perm[index[(rot(p), rot(sn))]] = src
    return perm


PERM = np.stack([p for f in range(6)
                 for p in (_quarter(f, 0), _quarter(f, 1), _quarter(f, 0)[_quarter(f, 0)])])
SOLVED = np.repeat(np.arange(6), 9)

pieces = {}
for i, (p, n) in enumerate(stickers):
    pieces.setdefault(p, []).append(i)


def _chiral(ids):
    ids = sorted(ids, key=lambda i: stickers[i][1][1] == 0)
    if np.linalg.det(np.array([stickers[i][1] for i in ids])) < 0:
        ids[1], ids[2] = ids[2], ids[1]
    return ids


CORNERS = [_chiral(v) for v in pieces.values() if len(v) == 3]
EDGES = [v for v in pieces.values() if len(v) == 2]


def apply(state, moves):
    """Apply a list of move names (or a space-separated string) to a state."""
    if isinstance(moves, str):
        moves = moves.split()
    for m in moves:
        state = state[PERM[MOVES.index(m)]]
    return state


def is_solved(state):
    return bool((state == SOLVED).all())


def random_state(rng):
    """Uniformly random solvable cube (same sampler as the benchmark)."""
    edges_ref = [sorted(v, key=lambda i: (abs(stickers[i][1][1]) != 1, abs(stickers[i][1][2]) != 1))
                 for v in EDGES]
    parity = lambda p: sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p))) % 2
    cp, ep = rng.permutation(8), rng.permutation(12)
    if parity(cp) != parity(ep):
        ep[[0, 1]] = ep[[1, 0]]
    co, eo = rng.integers(3, size=8), rng.integers(2, size=12)
    co[7], eo[11] = (-co[:7].sum()) % 3, eo[:11].sum() % 2
    s = SOLVED.copy()
    for pos, perm, ori in [(CORNERS, cp, co), (edges_ref, ep, eo)]:
        n = len(pos[0])
        for q in range(len(pos)):
            colors = [i // 9 for i in pos[perm[q]]]
            for j in range(n):
                s[pos[q][j]] = colors[(j + ori[q]) % n]
    return s
