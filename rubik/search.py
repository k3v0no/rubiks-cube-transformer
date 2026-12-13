"""Batched beam search guided by the policy network."""
import torch
import torch.nn.functional as F

from .cube import PERM, SOLVED


@torch.no_grad()
def beam_search(model, state, width=4096, max_steps=30):
    """Return a list of move indices, or None. `state` is a length-54 array."""
    device = next(model.parameters()).device
    perm = torch.as_tensor(PERM, device=device)
    solved = torch.as_tensor(SOLVED, device=device)
    gen = torch.Generator().manual_seed(99)
    hash_w = torch.randint(1, 2**50, (54,), generator=gen).to(device)

    states = torch.as_tensor(state, device=device).unsqueeze(0)
    logp = torch.zeros(1, device=device)
    paths = torch.empty(1, 0, dtype=torch.long, device=device)
    if bool((states == solved).all()):
        return []
    for _ in range(max_steps):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            out = torch.cat([model(b) for b in states.split(8192)])
        score = (logp[:, None] + F.log_softmax(out.float(), 1)).flatten()
        cand = states[:, perm].reshape(-1, 54)
        hit = (cand == solved).all(-1)
        if hit.any():
            i = int(torch.where(hit, score, -torch.inf).argmax())
            return paths[i // 18].tolist() + [i % 18]
        order = score.argsort(descending=True)
        h, pos = (cand[order] * hash_w).sum(1).sort(stable=True)
        first = torch.ones_like(h, dtype=torch.bool)
        first[1:] = h[1:] != h[:-1]
        keep = order[pos[first].sort().values[:width]]
        states, logp = cand[keep], score[keep]
        paths = torch.cat([paths[keep // 18], (keep % 18)[:, None]], 1)
    return None
