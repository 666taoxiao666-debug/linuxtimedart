"""Independent cash-flow, gate and paired block audit of a completed GB market case."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-9, atol=2e-9)


def statistics(e, p, sp, q):
    revenue = e[:, None] * sp[:, None] + q * (p - sp)[:, None]
    cost = e[:, None] * p[:, None] - revenue
    loss = np.sort(cost, axis=0)[::-1]
    mass = len(loss) / 20.
    whole = int(mass)
    tail = (loss[:whole].sum(axis=0) + (mass-whole)*loss[whole]) / mass
    return np.column_stack((revenue.sum(axis=0)/e.sum(), cost.sum(axis=0)/e.sum(), tail))


def paired(m):
    return (m[[1, 3]] - m[[0, 2]]) * [1., -1., -1.]


def check_subset(t, e, p, sp, q, ref, rule):
    check(ref["events"] == len(t), "event denominator")
    if not len(t) or e.sum() <= 0:
        check(ref["status"] == "INSUFFICIENT", "empty support")
        return
    m = statistics(e, p, sp, q)
    close(m, ref["means"])
    close(paired(m), ref["paired"])
    close(e.sum(), ref["energy_MWh"])
    # Draw original event indices, keeping both periods of an issue together.
    for label, daily in (("days7", True), ("issues8", False)):
        axis = t // 86400 if daily else t
        grid = np.arange(axis[0], axis[-1]+1) if daily else np.unique(axis)
        minimum = rule["min_days"] if daily else rule["min_issues"]
        block = rule["day_block"] if daily else rule["issue_block"]
        stored = ref[label]
        if len(np.unique(axis)) < minimum:
            check(stored == dict(draws=0, ci=None), "undersized block support")
            continue
        indexes = [np.arange(lo, hi) for lo, hi in zip(axis.searchsorted(grid), axis.searchsorted(grid,"right"))]
        rng = np.random.default_rng(rule["seed"])
        draws = []
        for _ in range(rule["replicates"]):
            starts = rng.integers(len(grid), size=(len(grid)+block-1)//block)
            chosen = ((starts[:, None]+np.arange(block)) % len(grid)).ravel()[:len(grid)]
            rows = np.concatenate([indexes[k] for k in chosen])
            if len(rows) and e[rows].sum() > 0:
                draws.append(paired(statistics(e[rows], p[rows], sp[rows], q[rows])))
        check(len(draws) == stored["draws"], "bootstrap denominator")
        if len(draws) >= .975 * rule["replicates"]:
            close(np.quantile(draws, [.025,.975], axis=0), stored["ci"])
        else:
            check(stored["ci"] is None, "insufficient bootstrap draws")


def audit(out, protocol):
    def load(name):
        return json.loads((out/name).read_bytes())
    ref = load("completed.json")
    for name, sha in ref["files"].items():
        path = out/name
        check(path.resolve().parent == out.resolve() and hashlib.sha256(path.read_bytes()).hexdigest() == sha, name)
    data = load("results.json")
    check(ref["case"] in protocol["cases"] and ref["source_keys"] == protocol["cases"][ref["case"]][2], "case identity")
    check(data["case"] == ref["case"] and set(data["horizons"]) == {"1", "2", "3", "4"}, "case/horizons")
    panels = set()
    for h, result in data["horizons"].items():
        support = result["support"]
        check(support["before_gate"] == support["priced"]+support["missing_price"], "support count")
        check(int(h)>1 or support["before_gate"]==0, "h1 before gate")
        expected = {f"{bb}_d{delay}_h{h}" for bb in protocol["backbones"] for delay in protocol["delays"]}
        check(set(result["groups"]) == (expected if support["priced"] else set()), "missing or extra panels")
        for key, values in result["groups"].items():
            panels.add(key + ".npz")
            with np.load(out/(key+".npz"), allow_pickle=False) as z:
                t, start, e, p, sp, q, tau, offered = (z[k] for k in
                    ("issue","start","energy","p","sp","q","nominal","issued"))
                check(len(t) == support["priced"] and np.all(t < start-3600), "gate/price mask")
                check(np.isin(start-t, [(int(h)-1)*3600,(int(h)-1)*3600+1800]).all(), "target clock")
                check((q>=0).all() and (q<=z["cap"][:, None]*.0005).all(), "bid outside capacity")
                check(((z["history_count"]>=protocol["minimum_periods"]) | ~np.isfinite(tau)).all(), "history size")
                close(q[:, :2], offered[..., 0]/2000)
                cols = np.where(tau>.5, 2, np.where(tau<.5, 1, 0))
                close(q[:, 2:], offered[np.arange(len(q)), :, cols]/2000)
                for name, mask in (("all", np.ones(len(t),bool)), ("shortage", sp>p)):
                    subset = values[name]
                    ready = int(np.isfinite(tau[mask]).sum())
                    check(subset["price_history_ready"] == ready and subset["fallback"] == int(mask.sum()) - ready,
                          "price history support")
                    check_subset(t[mask], e[mask], p[mask], sp[mask], q[mask], subset, protocol["bootstrap"])
                    if subset["status"] == "SCORED":
                        ci = subset["days7"]["ci"]
                        verdict = ["INSUFFICIENT", "INSUFFICIENT"]
                        if ci is not None:
                            for arm in range(2):
                                lo, hi = ci[0][arm][0], ci[1][arm][0]
                                verdict[arm] = "POSITIVE" if lo > 0 else "ADVERSE" if hi < 0 else "CROSSES_ZERO"
                        if ready == 0:
                            verdict[1] = "NOT_IDENTIFIABLE"
                        check(subset["net_verdict"] == verdict, "net verdict")
    check(set(ref["files"]) == panels | {"results.json", "inputs.json"}, "packet inventory")
    check(sum(row["support"]["original"] for row in data["horizons"].values()) == ref["source_keys"], "archive keys")
    return dict(case=ref["case"], verified_panels=len(panels), files=len(ref["files"]), status=ref["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    args = parser.parse_args()
    raw = (Path(__file__).resolve().parents[1]/"configs/elexon_market_voi_v1_protocol.json").read_bytes().replace(b"\r\n",b"\n")
    check(hashlib.sha256(raw).hexdigest() == "f7588bd8012d478589f1b1c745057eac23e86ec848c0eeafbc3c28218c1a1305", "protocol")
    check(json.loads((args.case_dir/"completed.json").read_bytes())["protocol"]==hashlib.sha256(raw).hexdigest(), "run protocol")
    print(json.dumps(audit(args.case_dir,json.loads(raw)),indent=2))
