"""Learning the absolute-error reduction from stations, with a within-cycle contrast."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts import latency_voi_step2b_lib as step2b

# All tensors use (turbine-window, weather scenario, target hour, ...).
DELAYS = (6, 9, 12, 15, 18)
TAGS = tuple(f"d{d}" for d in DELAYS) + ("S_D",)
GRID = (0., .25, .5, .75, 1.)


def realized_gain(base, enhanced, truth):
    """Improvement relative to the first forecast, at each candidate weight."""
    grid = base.new_tensor(GRID)
    error = (truth[:, None, :] - base).unsqueeze(-1)
    step = (enhanced - base).unsqueeze(-1)
    return error.abs() - (error - grid * step).abs()


class GainNet(nn.Module):
    """Expected kW gains on a grid, with concavity imposed by construction."""

    def __init__(self, features):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(features, 32), nn.SiLU(),
                                     nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, len(GRID)))
        grid = torch.tensor(GRID)
        # Mixtures over possible locations of truth on the base--enhanced segment.
        # Outside the segment the absolute-error *differences* equal those at its endpoint.
        self.register_buffer("payoff", grid[:, None] - (grid[:, None] - grid).abs())

    def forward(self, x, gap):
        mass = torch.softmax(self.network(x), dim=-1)
        return (mass @ self.payoff) * gap.abs().unsqueeze(-1)


def gain_loss(estimated, target, paired, strength):
    error = estimated - target
    # Same two losses for both arms. Only the within-pair term is removed in the ablation.
    loss = error[..., 1:].square().mean() + error[..., -1].square().mean()
    # Compare observed gains under d6 and its structural truncation, never d6 vs d15.
    error_diff = error[:, -1, :, -1] - error[:, 0, :, -1]
    return loss + strength * (error_diff.square() * paired).sum() / paired.sum().clamp_min(1)


def gain_features(batch):
    u, v = batch["base"], batch["obs"]
    n, scenarios, horizons = u.shape
    # All forecast and SCADA power values are in rated-power fractions.
    weather = batch["weather"][:, None, None, :].expand(n, scenarios, horizons, -1)
    hour = torch.eye(horizons).expand(n, scenarios, -1, -1)
    bits = batch["bit"].float()
    all_bits = bits[:, :, None, :].expand(n, scenarios, horizons, -1)
    return torch.cat([weather, hour, all_bits, torch.stack(
        [u, v, v - u, (v - u).abs(), bits, batch["age"] / 24], -1)], -1)


def train_gain(batch, strength, epochs, seed):
    x = gain_features(batch)
    base, obs = batch["base"], batch["obs"]
    label = realized_gain(base, obs, batch["truth"])
    paired = batch["bit"][:, 0].all(-1, keepdim=True) & ~batch["bit"][:, -1]
    if not paired.any():
        raise ValueError("No complete-to-missing same-cycle pairs for gain training")
    torch.manual_seed(seed)
    model = GainNet(x.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(epochs):
        for ix in torch.randperm(len(x)).split(512):
            pred = model(x[ix], obs[ix] - base[ix])
            loss = gain_loss(pred, label[ix], paired[ix], strength)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def fuse(model, batch):
    base, obs = batch["base"], batch["obs"]
    gains = model(gain_features(batch), obs - base)
    weight = base.new_tensor(GRID)[gains.argmax(-1)]
    return base + weight * (obs - base), weight, gains[..., -1]


def reference_weights(train):
    """Same origin weighting and shrinkage as Step 2b at each delay and horizon."""
    weights = np.empty((len(DELAYS), 4, 3), dtype=np.float32)
    for j in range(len(DELAYS)):
        for h in range(4):
            points = np.stack([train[k][:, j, h].numpy() for k in ("base", "obs")], axis=1)
            gate = step2b.fit_gate(points, train["truth"][:, h].numpy(),
                                   train["issue"].numpy(), train["bit"][:, j, h].numpy(), 1., 30)
            weights[j, h] = [gate["parent"]["w"], *(c["w"] for c in gate["child"])]
    return torch.from_numpy(weights)


def controls(weights, batch):
    n = len(DELAYS)
    u, v = batch["base"][:, :n], batch["obs"][:, :n]
    cover = torch.where(batch["bit"][:, :n], weights[..., 2], weights[..., 1])
    return {"LG": u, "LUG": v, "half": (u + v) / 2,
            "hour": u + weights[..., 0] * (v - u), "coverage": u + cover * (v - u)}
