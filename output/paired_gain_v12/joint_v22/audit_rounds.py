"""Second implementation for the three rounds and post-hoc attribution."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import replay
from dependence import HERE, lib, verify, study, laws

PIN = "6063840d2f9d85f8abd8222a864a8dda50be9eb3ac1ae534350eba59495e1ab3"
EXTRA = ("additive", "sim_joint", "gaussian_joint")
LOSS = np.array([1/6]*6 + [0.1/3]*3)


def kernel(data, name):
    x = data["anchor"]
    lo = np.interp(x, [.01, .06], [1., 0.])
    hi = np.interp(x, [.94, .99], [0., 1.])
    now = np.column_stack([lo, 1-lo-hi, hi])
    future = verify.membership(data)
    if name == "additive":
        return np.column_stack([now, future]) / np.sqrt(2.)
    if name == "anchor":
        return now
    if name == "forecast":
        return future
    return np.column_stack([u*v for u in now.T for v in future.T])


def sufficient(data, name, center, pair):
    a, b = (data[k]-data[center] for k in pair)
    e = data["y"] - data[center]
    t, ids, sizes = np.unique(data["time"], return_inverse=True, return_counts=True)
    terms = np.column_stack([(u*v) @ LOSS for u,v in ((a,a),(a,b),(b,b),(a,e),(b,e))])
    weighted = kernel(data, name)[:, :, None] * terms[:, None, :]
    order = np.argsort(ids, kind="stable")
    sums = np.add.reduceat(weighted[order], np.r_[0, sizes.cumsum()[:-1]], axis=0)
    return t, ids, sums / sizes[:, None, None]


def check_fit(train, test, name="joint", center="v17", pair=laws.ENDS):
    past = sufficient(train, name, center, pair)[2].sum(axis=0)
    t, ids, batch = sufficient(test, name, center, pair)
    features = kernel(test, name)
    initial = verify.optimum(features @ past)
    votes = verify.causal(t, batch)
    actual = verify.optimum((votes[ids]*features[:, :, None]).sum(axis=1), initial)
    return actual, verify.mix(test, actual, *pair, center), verify.mix(test, initial, *pair, center)


def fit_target(train, test):
    def build(x):
        return np.column_stack([x["forecast"], x["anchor"], x["state"] == 1, x["state"] == 2,
                                x["weather"].reshape(len(x["time"]), -1), x["spread"],
                                x["v17"], x["product"], x["common"]])
    t, count = np.unique(train["time"], return_counts=True)
    mass = 1. / count[np.searchsorted(t, train["time"])]
    forest = ExtraTreesRegressor(max_depth=12, min_samples_leaf=96, n_estimators=64,
                                 max_features=.75, random_state=2024, n_jobs=1)
    forest.fit(build(train), train["y"]*np.sqrt(LOSS), sample_weight=mass)
    # Recover predictions directly from the values stored at reached leaves.
    x = build(test)
    total = np.zeros((len(x), 9))
    for tree in forest.estimators_:
        total += tree.tree_.value[tree.apply(x), :, 0]
    return total/64/np.sqrt(LOSS)


def projections(test, pred, prior):
    w = pred["w23"]
    output = verify.mix(test, w, *laws.ENDS)
    grad = (output-pred["target"]) * LOSS
    derivative = np.column_stack([((test[k]-test["v17"])*grad).sum(axis=1) for k in laws.ENDS])
    derivative += .003*(w-prior)
    gap = (derivative*w).sum(axis=1) - np.minimum(0., derivative.min(axis=1))
    assert np.max(abs(gap)) < 1e-10 and w.min() >= 0. and w.sum(axis=1).max() <= 1+1e-12
    return output, np.max(abs(gap))


def alternative_paths(raw, rated):
    outcomes = []
    for cut in range(1, 4):
        before = np.argsort(raw[:,:,cut-1], kind="stable")
        after = np.argsort(raw[:,:,cut], kind="stable")
        left = np.take_along_axis(raw[:,:,:cut], before[:,:,None], axis=1)
        right = np.take_along_axis(raw[:,:,cut:], after[:,:,None], axis=1)
        for end in (right, right[:,::-1]):
            s = np.concatenate([left, end], axis=2)
            np.testing.assert_array_equal(np.sort(s, axis=1), np.sort(raw, axis=1))
            changes = abs(np.diff(s, axis=2)).max(axis=2)
            roots = [np.sqrt(abs(s[:,:,i]-s[:,:,j])/rated).mean(axis=1) for i,j in verify.PAIRS]
            events = [(changes >= h*rated).mean(axis=1) for h in (.05,.1,.2)]
            outcomes.append(np.column_stack(roots+events))
    return np.stack(outcomes, axis=1)


def choose(base, target, candidates):
    # Evaluate the absolute loss at each constrained minimum, including no action.
    values, outputs, weights = [], [], []
    for candidate in candidates.transpose(1, 0, 2):
        shift = candidate-base
        slope = np.sum(shift*(target-base)*LOSS, axis=1)
        curvature = .003 + np.sum(shift*shift*LOSS, axis=1)
        rate = np.minimum(1., np.maximum(0., slope/curvature))
        result = (1-rate[:,None])*base + rate[:,None]*candidate
        values.append(np.sum((result-target)**2*LOSS, axis=1) + .003*rate**2)
        outputs.append(result)
        weights.append(rate)
    best = np.argmin(values, axis=0)
    idx = best, np.arange(len(base))
    rate = np.stack(weights)[idx]
    return np.stack(outputs)[idx], np.where(rate > 0, best, -1), rate


def diagnose(test, pred):
    def moments(name):
        return pred[name][:,:6]
    y = test["y"][:,:6]
    m = moments("target")
    tables = {"all": np.ones(len(y), dtype=bool)}
    for i, group in enumerate(np.array_split(np.unique(test["time"]), 4)):
        tables["q"+str(i+1)] = np.isin(test["time"], group)
    x = test["anchor"]
    tables.update(low=x<.06, mid=(x>=.06)&(x<.94), high=x>=.94)
    records = {}
    for name, mask in tables.items():
        if not np.any(mask):
            continue
        row = dict(n=int(mask.sum()), truth=y[mask].mean(), target=m[mask].mean())
        for key in ("v22","v23","v24"):
            row[key] = moments(key)[mask].mean()
        for key in ("w22","w23"):
            row[key] = pred[key][mask].mean(axis=0)
        for old,new in (("v22","v23"),("v23","v24")):
            a,b = moments(old)[mask], moments(new)[mask]
            expected = np.mean((m[mask]-a)**2 - (m[mask]-b)**2)
            bias = 2*np.mean((b-a)*(y[mask]-m[mask]))
            observed = np.mean((y[mask]-a)**2 - (y[mask]-b)**2)
            assert abs(expected + bias - observed)<1e-12
            row[new+"_gain"] = [expected, bias, observed]
        records[name] = row
    return records


def examine(logs, roots, farm, group, delay, lock):
    train, test, raw = replay.split_rows(logs, roots, farm, group, delay, lock)
    with np.load(logs/replay.ROOT/"rounds"/f"{group}_{farm}_{delay}.npz") as z:
        pred = dict(z)
    for key in ("time", "rows"):
        np.testing.assert_array_equal(test[key], pred[key])
    errors = {}

    def match(key, value):
        errors[key] = float(abs(value-pred[key]).max())
        np.testing.assert_allclose(value, pred[key], rtol=0., atol=1e-9, err_msg=key)

    weights, joint, fixed = check_fit(train, test)
    match("w22", weights)
    match("v22", joint)
    match("static", fixed)
    match("anchor", check_fit(train, test, "anchor")[1])
    match("shape", check_fit(train, test, pair=laws.SHAPE)[1])
    match("v21", check_fit(train, test, "forecast", pair=laws.SHAPE)[1])
    match("c21", check_fit(train, test, "forecast")[1])
    pred["additive"] = check_fit(train, test, "additive")[1]
    for key in ("sim", "gaussian"):
        match(key, check_fit(train, test, "forecast", key)[1])
        pred[key+"_joint"] = check_fit(train, test, center=key)[1]

    target = fit_target(train, test)
    match("target", target)
    base, gap = projections(test, pred, weights)
    match("v23", base)
    errors["gap"] = float(gap)
    local = alternative_paths(raw, lib.FARMS[farm][1])
    variants = {"v24":local, "middle":local[:,2:4], "same":local[:,::2],
                "opposite":local[:,1::2], "average":local.mean(axis=1, keepdims=True),
                "whole":np.stack([test[k] for k in ("v17","product","common","tight","wide","gaussian")], axis=1)}
    for key, dictionary in variants.items():
        output, selected, amount = choose(base, target, dictionary)
        match(key, output)
        if key == "v24":
            match("amount", amount)
            np.testing.assert_array_equal(selected, pred["choice"])
    names = set(replay.MAIN).union(*replay.COMPARISONS.values(), EXTRA)
    costs = {k:verify.score(test["y"], pred[k]) for k in names}
    return pred["time"], costs, errors, diagnose(test, pred)


def review(parts, records):
    t = parts[0][0]
    for item in parts:
        np.testing.assert_array_equal(t, item[0])
    scores = {k:np.stack([p[1][k] for p in parts]) for k in parts[0][1]}
    mean = {k:x.mean(axis=0) for k,x in scores.items()}
    worst = 0.
    for name in replay.MAIN:
        worst = max(worst, verify.compare_table(t, mean, records[name], name))
        for ref in replay.COMPARISONS[name]:
            per_delay = (scores[ref]-scores[name]).mean(axis=1)
            for i, key in enumerate(study.METRICS):
                study.audit.near(per_delay[:, i], records[name][ref][key]["delays"])
    rows = {}
    for mode, row in parts[0][3].items():
        rows[mode] = {key:np.mean([p[3][mode][key] for p in parts], axis=0).tolist() for key in row}
    extra = study.summarize(t, {k:mean[k] for k in ("v22", *EXTRA)}, "v22", EXTRA)
    verify.compare_table(t, mean, extra, "v22")
    checks = {k:max(part[2][k] for part in parts) for k in parts[0][2]}
    return dict(errors=checks, score_error=worst, diagnostics=rows, extra=extra)


def run(logs, folder):
    roots, locks = replay.inputs(logs)
    base = logs/replay.ROOT/"rounds"
    lib.archive(base, PIN)
    result = json.loads((base/"results.json").read_bytes())
    for name, sha in result["files"].items():
        assert lib.digest(HERE/name) == sha
    out = {}
    with ProcessPoolExecutor(max_workers=7) as pool:
        for group, farms in result["scores"].items():
            out[group] = {}
            model = "v15" if group == "early" else group
            tasks = {f:[pool.submit(examine, logs, roots, f, group, d, locks[model][f])
                        for d in range(5)] for f in farms}
            for f, jobs in tasks.items():
                review_result = review([j.result() for j in jobs], farms[f])
                out[group][f] = review_result
                print("verified",group,f,max(review_result["errors"].values()),
                      review_result["score_error"], flush=True)
            for stage, by_ref in result["decisions"][group].items():
                for ref, metrics in by_ref.items():
                    for metric, decision in metrics.items():
                        items = {f:s[stage][ref][metric] for f,s in farms.items()}
                        win = [f for f,x in items.items() if x["d7"][0]>0 and x["t8"][0]>0]
                        stable = [f for f,x in items.items() if x["quarters"][-1]>0
                                  and sum(a<=0 for a in x["quarters"])<=1]
                        ok = min(x["mean"] for x in items.values())>0 and len(win)>=2
                        assert decision == dict(wins=win, stable=stable, passed=ok,
                                                robust=ok and len(stable)>=2)
    return dict(source=PIN, checks=out)


if __name__ == "__main__":
    replay.execute("audit", run, ["audit_rounds.py", "CHECK.md"])
