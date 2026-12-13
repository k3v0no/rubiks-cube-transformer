"""Policy Transformer over the 20-cubie representation."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cube import CORNERS, EDGES


def _lut(positions):
    lut, k = torch.full((216,), -1), 0
    for ids in positions:
        colors = [i // 9 for i in ids]
        for r in range(len(colors)):
            rot = colors[r:] + colors[:r]
            lut[sum(c * 6**j for j, c in enumerate(rot))] = k
            k += 1
    return lut


C_IDX, E_IDX = torch.tensor(CORNERS), torch.tensor(EDGES)
C_LUT, E_LUT = _lut(CORNERS), _lut(EDGES)


def encode_cubies(s):
    d = s.device
    c = (s[:, C_IDX.to(d)] * torch.tensor([1, 6, 36], device=d)).sum(-1)
    e = (s[:, E_IDX.to(d)] * torch.tensor([1, 6], device=d)).sum(-1)
    return F.one_hot(torch.cat([C_LUT.to(d)[c], E_LUT.to(d)[e]], 1), 24).float()


class Transformer(nn.Module):
    def __init__(self, d=128, heads=4, layers=4):
        super().__init__()
        self.inp = nn.Linear(24, d)
        self.pos = nn.Parameter(torch.randn(1, 20, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32), nn.Flatten(), nn.GELU(),
                                  nn.Linear(32 * 20, 256), nn.GELU(), nn.Linear(256, 18))

    def forward(self, s):
        return self.head(self.body(self.inp(encode_cubies(s)) + self.pos))


def load_model(path, device="cpu"):
    """Load original or pruned weights; layer widths are read from the checkpoint."""
    sd = torch.load(path, map_location=device, weights_only=True)
    n_layers = len({k.split(".")[2] for k in sd if k.startswith("body.layers.")})
    model = Transformer(layers=n_layers)
    for name, mod in list(model.named_modules()):
        if type(mod) is nn.Linear and f"{name}.weight" in sd:
            out_f, in_f = sd[f"{name}.weight"].shape
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, nn.Linear(in_f, out_f))
    model.load_state_dict(sd)
    return model.to(device).eval()
