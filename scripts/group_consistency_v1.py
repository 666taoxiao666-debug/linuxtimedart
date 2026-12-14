"""Group changes on the development roster. Membership at scoring time is never a feature."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts import latency_voi_step1_lib as data

THRESHOLD = .30


def lagged_context(farm, issue):
    """Historical peer summary at t-6. Even the source window's h4 labels matured by t-1."""
    segments = farm["splits"].values()
    old_issue = np.concatenate([seg["issue"] for seg in segments])
    last = np.concatenate([seg["idx"][:, -1] for seg in segments])
    power = farm["rows"][last, data.POWER] / farm["rated"]
    wind = farm["rows"][last, 0] / 10.
    stamp, index, count = np.unique(old_issue, return_inverse=True, return_counts=True)
    summary = np.stack([np.bincount(index, weights=col) / count for col in (power, wind)], axis=1)
    wanted = issue.numpy() - 6 * data.HOUR
    pos = np.searchsorted(stamp, wanted)
    features = np.zeros((len(wanted), 3), np.float32)
    match = np.isin(wanted, stamp)
    features[match, :2] = summary[pos[match]]
    features[match, 2] = 1.
    if not np.isfinite(features).all():
        raise ValueError("Missing historical group input")
    return torch.from_numpy(features)


def classes(change, rated=1.):
    # 0 stable, 1 up, 2 down
    limit = THRESHOLD * rated
    return (change >= limit).long() + 2 * (change <= -limit).long()


def features(batch):
    fused = batch["fused"]
    n, d, h = fused.shape
    def expand(value):
        return value[:, None, None, :].expand(n, d, h, -1)

    weather = batch["weather"]
    shared = torch.cat([expand(batch["peer"]), expand(weather[:, [1, 2, 3, 5, 6, 7, 8]]),
                        torch.eye(h).expand(n, d, -1, -1),
                        batch["bit"][:, :d, :, None].float(), batch["age"][:, :d, :, None] / 24], -1)
    anchor = weather[:, -1]
    local = torch.cat([expand(torch.stack([weather[:, 0], anchor, 1 - anchor], -1)),
                       fused[..., None], (fused - anchor[:, None, None])[..., None]], -1)
    return shared, local


class GroupCorrection(nn.Module):
    def __init__(self, common_size, local_size):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(common_size, 16), nn.SiLU())
        self.count = nn.Linear(16, 3)
        self.unit = nn.Sequential(nn.Linear(16 + local_size, 24), nn.SiLU(), nn.Linear(24, 6))

    def forward(self, common, local, fused):
        hidden = self.shared(common)
        direct = self.count(hidden).softmax(-1)[..., 1:]
        logits, offsets = self.unit(torch.cat([hidden, local], -1)).chunk(2, -1)
        probabilities = logits.softmax(-1)
        corrected = fused + (probabilities * offsets).sum(-1)
        return corrected, probabilities, direct, offsets


def complete_groups(issue, size):
    _, counts = torch.unique(issue, sorted=True, return_counts=True)
    full = counts == size
    # Unique registered turbine keys were checked at ingestion, including non-contiguous IDs.
    rows = torch.argsort(issue)[torch.repeat_interleave(full, counts)]
    return rows.reshape(-1, size)


def count_loss(prob, direct, target_class):
    """Inputs are [complete issues, turbines, delays, hours, ...]."""
    observed = nn.functional.one_hot(target_class, 3)[..., 1:].float().mean(1)
    implied = prob[..., 1:].mean(1)
    predicted = direct[:, 0]
    supervise = (predicted - observed).abs().sum(-1).mean()
    consistency = (predicted - implied).abs().sum(-1).mean()
    return supervise, consistency


def train(batch, n_units, count_weight, consistency_weight, epochs, seed, rated):
    torch.manual_seed(seed)
    shared, local = features(batch)
    model = GroupCorrection(shared.shape[-1], local.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    y = batch["truth"][:, None, :].expand_as(batch["fused"])
    category = classes(batch["change_kw"][:, None, :].expand_as(y), rated)
    groups = complete_groups(batch["issue"], n_units)
    if not len(groups):
        raise ValueError("No complete training rosters")
    for _ in range(epochs):
        permutation = torch.randperm(len(y)).split(512)
        group_order = torch.randperm(len(groups))
        for step, ix in enumerate(permutation):
            pred, prob, _, offsets = model(shared[ix], local[ix], batch["fused"][ix])
            selected = category[ix].unsqueeze(-1)
            class_loss = -prob.gather(-1, selected).clamp_min(1e-8).log().mean()
            conditional = batch["fused"][ix] + offsets.gather(-1, selected).squeeze(-1)
            loss = ((pred - y[ix]).abs().mean() + .05 * class_loss
                    + .1 * (conditional - y[ix]).abs().mean())
            if count_weight:
                ids = group_order[(step * 16 + torch.arange(16)) % len(group_order)]
                rows = groups[ids]
                _, p, direct, _ = model(shared[rows], local[rows], batch["fused"][rows])
                supervision, consistency = count_loss(p, direct, category[rows])
                loss = loss + count_weight * supervision + consistency_weight * consistency
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def event_report(batch, power, rated):
    anchor = batch["weather"][:, -1, None, None]
    actual = batch["change_kw"][:, None, :].expand_as(power)
    predicted = power - anchor
    labels, alerts = classes(actual, rated), classes(predicted)
    events = labels != 0
    matched = ((labels == alerts) & events).sum().item()
    error = (predicted.abs() * rated - actual.abs()).abs()
    return dict(events=int(events.sum()), alerts=int((alerts != 0).sum()), hits=matched,
                misses=int(events.sum()) - matched, false_alarms=int((alerts != 0).sum()) - matched,
                amplitude_mae_kw=float(error[events].mean()) if events.any() else None)


def evaluate_group(batches, farm, folder, epochs, metrics, matured, passed, seed):
    units = len(farm["units"])
    train_data = matured([batches["B3"]], batches["V1"])
    segments = dict(B3=train_data, V1=batches["V1"], V2=batches["V2"])
    groups = {s: complete_groups(b["issue"], units) for s, b in segments.items()}
    counts = {s: len(g) for s, g in groups.items()}
    if not counts["B3"]:
        return dict(decision="NO_COMPLETE_ROSTER", complete=counts)
    for batch in segments.values():
        batch["peer"] = lagged_context(farm, batch["issue"])
    report = dict(complete=counts, scores={}, events={}, counts={},
                  last_label=int(train_data["issue"].max()) + 5 * data.HOUR,
                  first_V1=int(batches["V1"]["issue"].min()))
    predictions = {s: {"input": segments[s]["fused"]} for s in ("V1", "V2")}
    for arm, c, k in (("unit", 0., 0.), ("count", .1, 0.), ("consistent", .1, .1)):
        model = train(train_data, units, c, k, epochs, seed, farm["rated"])
        torch.save(model.state_dict(), folder / f"{arm}.pt")
        with torch.no_grad():
            for s in predictions:
                b, rows = segments[s], groups[s]
                power, prob, direct, _ = model(*features(b), b["fused"])
                predictions[s][arm] = power
                if c and len(rows):
                    if not torch.allclose(direct[rows], direct[rows[:, :1]], atol=1e-6):
                        raise ValueError(f"Inconsistent farm count at one issue in {s}")
                    target = classes(b["change_kw"][:, None, :].expand_as(power), farm["rated"])
                    err, gap = count_loss(prob[rows], direct[rows], target[rows])
                    report["counts"].setdefault(s, {})[arm] = dict(
                        up_down_total_mae=float(err * units), inconsistency=float(gap))
                np.savez(folder / f"{s}_{arm}.npz", power_kw=power.numpy() * farm["rated"],
                         probabilities=prob.numpy(), issue=b["issue"].numpy(), turbines=b["turbines"].numpy(),
                         count_estimate=direct.numpy() * units if c else np.array([]))
    for s, arms in predictions.items():
        report["scores"][s] = metrics(segments[s], arms, "consistent", farm["rated"])
        report["events"][s] = {a: event_report(segments[s], p, farm["rated"]) for a, p in arms.items()}
    report["decision"] = "PASS" if passed(report["scores"]["V2"], ["input", "unit", "count"]) else "STOP"
    if not all(counts.values()):
        report["decision"] = "NO_COMPLETE_ROSTER"
    return report
