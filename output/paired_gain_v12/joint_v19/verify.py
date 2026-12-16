"""Independent prefix, optimality, scoring and time checks for V19 to V21."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import norm, qmc

import study
from study import audit, lib, paths, laws

PINS = {"v19":"1b9d964cdfa94f087b01c80905437ec7be40ce1fdf97ce0b5073eec2f23ae4f3",
        "v20":"840df6f80101a3b6768ffb84c1ead164f1b1c788f9f9890605205c2f0c57d1ca",
        "v21":"1e952810ae6f33ea5e0449caa0ded885612a663ebd029110efe12b327a6cf3d5"}
HOUR = 3600 * 10**9
PAIRS = audit.PAIRS


def score(y, pred):
    diff = (pred - y)**2
    return np.column_stack([np.mean(diff[:, :6], axis=1), diff[:, 6:]])


def mix(data, weights, left, right, center="v17"):
    w = np.broadcast_to(weights, (len(data["time"]), 2))
    return ((1-w.sum(axis=1))[:, None]*data[center] + w[:, :1]*data[left] + w[:, 1:]*data[right])


def membership(data, mode="soft"):
    power = data["context"][:, 0]
    if mode == "hard":
        return np.eye(3)[np.digitize(power, [.15, .85])]
    low = np.interp(power, [.1, .2], [1., 0.])
    high = np.interp(power, [.8, .9], [0., 1.])
    return np.stack([low, 1-low-high, high], axis=1)


def aggregate(data, center, left, right, rule):
    stamps, group, sizes = np.unique(data["time"], return_inverse=True, return_counts=True)
    a = data[left] - data[center]
    b = data[right] - data[center]
    c = data["y"] - data[center]
    values = []
    for u, v in ((a,a), (a,b), (b,b), (a,c), (b,c)):
        pair = u*v
        values.append(pair[:, :6].mean(axis=1) + pair[:, 6:].mean(axis=1)/10)
    votes = (np.stack(values, axis=1) / sizes[group, None])[:, None, :] * membership(data, rule)[:, :, None]
    order = group.argsort(kind="stable")
    per_time = np.add.reduceat(votes[order], np.r_[0, sizes.cumsum()[:-1]], axis=0)
    return stamps, group, per_time


def causal(t, batch):
    # Explicitly admit each older observation at the first eligible time.
    state = np.zeros_like(batch[0])
    records = np.zeros_like(batch)
    cursor = 0
    for i, now in enumerate(t):
        if i:
            state *= .5**((now-t[i-1])/(336*HOUR))
        while cursor < i and now >= t[cursor] + 5*HOUR:
            age = now-t[cursor]-5*HOUR
            state += batch[cursor] * .5**(age/(336*HOUR))
            cursor += 1
        records[i] = state
    return records


def optimum(stats, prior=None):
    s = np.atleast_2d(stats)
    aa, ab, bb, ca, cb = s.T
    aa = aa+.1
    bb = bb+.1
    if prior is not None:
        ca = ca + .1*prior[...,0]
        cb = cb + .1*prior[...,1]
    denom = aa*bb-ab**2
    first = (ca*bb-cb*ab)/denom
    second = (cb*aa-ca*ab)/denom
    # The unconstrained solution, or the best boundary point.
    bad = (first<0) | (second<0) | (first+second>1)
    v = np.clip((ca-cb+bb-ab)/(aa+bb-2*ab), 0., 1.)
    x = np.stack([v, np.clip(ca/aa,0,1), np.zeros(len(v))])
    y = np.stack([1-v, np.zeros(len(v)), np.clip(cb/bb,0,1)])
    loss = aa*x*x + bb*y*y + 2*(ab*x*y-ca*x-cb*y)
    best = loss.argmin(axis=0)
    first[bad] = x[best[bad], bad]
    second[bad] = y[best[bad], bad]
    gx, gy = aa*first+ab*second-ca, bb*second+ab*first-cb
    gap = gx*first + gy*second - np.minimum(0, np.minimum(gx, gy))
    assert abs(gap).max() < 1e-9
    return np.column_stack([first, second])


def refit(train, test, center, pair, rule="soft"):
    prior = aggregate(train, center, *pair, rule)[2].sum(axis=0)
    t, ids, stats = aggregate(test, center, *pair, rule)
    feedback = causal(t, stats)[ids]
    factors = membership(test, rule)
    local = (factors[:, :, None]*feedback).sum(axis=1)
    pooled = feedback.sum(axis=1)
    global_prior = optimum(prior.sum(axis=0))[0]
    matched = optimum(factors @ prior)
    return dict(static=global_prior, adaptive=optimum(pooled, global_prior), state=optimum(local, matched),
                static_state=matched, global_prior=optimum(local, global_prior),
                global_feedback=optimum(pooled, matched))


def take(data, mask):
    return {k:v[mask] for k, v in data.items()}


def summary(s, rated):
    roots = [np.sqrt(abs(s[..., i] - s[..., j])/rated).mean() for i,j in PAIRS]
    hits = np.max(abs(s[..., 1:] - s[..., :-1]), axis=-1)
    return np.r_[roots, [(hits >= limit).mean() for limit in (rated/20, rated/10, rated/5)]]


def reorder(s, rank):
    out = np.empty_like(s)
    for j in range(4):
        out[np.argsort(rank[:,j], kind="stable"),j] = np.sort(s[:,j])
    return out


def test_templates(data, ref, pred, rated, source, d, probs, state):
    rows = data["rows"]
    t = ref["issue"]
    y = ref["truth"].astype(float)
    u = ref["turbines"]
    np.testing.assert_array_equal(t[rows], data["time"])
    for key in ("analog","sim_ids"):
        ids = data[key]
        assert (t[ids] + 5*HOUR <= t[rows,None]).all() and (u[ids] == u[rows,None]).all()
        assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    expected = np.column_stack([np.sqrt(abs(y[rows,i]-y[rows,j])/rated) for i,j in PAIRS])
    audit.near(data["y"][:,:6], expected)
    observed = abs(np.diff(y[rows],axis=1)).max(axis=1)
    audit.near(data["y"][:,6:], observed[:,None] >= np.array([.05,.10,.20])*rated)
    audit.near(data["context"][:,0], pred[rows].mean(axis=1)/rated)
    e = y-pred
    with np.load(source) as z:
        use = z["last"][:,0]>=0
        last = z["last"][rows]
    support = np.zeros(len(t),dtype=bool)
    for unit in np.unique(u):
        idx = np.flatnonzero((u==unit)&use)
        ids = idx[t[idx].argsort()]
        support[ids] = np.searchsorted(t[ids], t[ids]-5*HOUR, side="right") >= 48
    np.testing.assert_array_equal(np.flatnonzero(support), rows)
    # Rebuild the source forecasts once for the similarity and Gaussian audit.
    features = paths.features(ref["anchor"].astype(float)/rated,pred/rated,probs,state)
    nearest, _ = paths.neighbors(t,u,features)
    np.testing.assert_array_equal(nearest[rows],data["analog"])
    samples = pred[use,None]+e[nearest[use]]
    moments = np.zeros((len(t),8))
    moments[use] = np.hstack([samples.mean(axis=1),samples.std(axis=1,ddof=1)])
    normal = np.zeros((len(t),4))
    below = np.sum(y[use,None] > samples, axis=1)
    equal = np.sum(y[use,None] == samples, axis=1)
    normal[use] = norm.ppf((1+2*below+equal)/98)
    for k in np.linspace(0,len(rows)-1,5).astype(int):
        row = rows[k]
        neighbors = nearest[row]
        audit.check_neighbors(row,neighbors,ref,pred,probs,state,rated)
        past = np.flatnonzero((u==u[row]) & use & (t+5*HOUR<=t[row]))
        past = past[t[past].argsort()]
        dist = np.sum((moments[past]-moments[row])**2,axis=1)
        sim = past[dist.argsort(kind="stable")[:48]]
        np.testing.assert_array_equal(sim,data["sim_ids"][k])
        weights = .995**np.arange(len(past)-1,-1,-1)
        matrix = (normal[past].T*weights)@normal[past] + .995**len(past)*np.eye(4)
        scale = np.sqrt(np.diag(matrix))
        corr = matrix/np.outer(scale,scale)
        audit.near(corr,data["corr"][k])
        error = e[neighbors]
        s = pred[row]+error
        common = error.mean(axis=1)[:,None]
        for key,rank in (("sim",y[sim]),("recent",e[last[k]]),("matched",y[neighbors]),
                         ("tight",error+common),("wide",2*error-common)):
            audit.near(data[key][k],summary(reorder(s,rank),rated))
        audit.near(summary(s,rated),data["v17"][k])
        audit.near(summary(np.sort(s,axis=0),rated),data["common"][k])
        raw = []
        for seed in range(2024,2028):
            z = norm.ppf(qmc.Sobol(4,seed=seed).random_base2(6)[:48])
            raw.append(summary(reorder(s,z@np.linalg.cholesky(corr).T),rated))
        audit.near(np.mean(raw,axis=0),data["gaussian"][k])
        product = [np.sqrt(abs(np.subtract.outer(s[:,i],s[:,j]))/rated).mean() for i,j in PAIRS]
        for bound in (rated/20,rated/10,rated/5):
            count = np.ones(48,dtype=int)
            for j in (2,1,0):
                count = (abs(np.subtract.outer(s[:,j],s[:,j+1]))<bound) @ count
            product.append(1-count.sum()/48**4)
        audit.near(product,data["product"][k])


def compare_table(t, costs, table, candidate):
    diffs = []
    day = t // (24*HOUR)
    unique, ids = np.unique(t,return_inverse=True)
    assert len(t) == table["rows"] and len(unique) == table["origins"]
    for name, scores in table["scores"].items():
        for i, metric in enumerate(study.METRICS):
            diffs.append(abs(scores[metric]-costs[name][:,i].mean()))
            if name == candidate:
                continue
            s = table[name][metric]
            gap = costs[name][:,i]-costs[candidate][:,i]
            diffs.append(abs(gap.mean()-s["mean"]))
            for key, group, width in (("d7",day-day.min(),7),("d14",day-day.min(),14),("t8",ids,8)):
                ci = lib.intervals(group,width,gap)
                diffs.append(max(abs(ci-s[key])))
            audit.near(audit.source.adjusted(day-day.min(), gap), s["adjusted"])
            audit.near([gap[np.isin(t,group)].mean() for group in np.array_split(unique,4)],s["quarters"])
    assert max(diffs)<1e-9
    return float(max(diffs))


def verify_farm(logs, roots, model, farm, lock):
    root = logs / study.NAME
    base = logs / audit.source.RUN / "dev"
    names = {k:json.loads((root/k/"results.json").read_bytes())["scores"][model][farm] for k in PINS}
    cutoff = int(np.datetime64(audit.previous.EDGES[farm],"ns").astype(np.int64))
    assert cutoff == lock["cutoff"]
    pre, vs, parts, errors = [],[],[],[]
    for split in ("V1","V2"):
        ref = audit.source.reference(logs,farm,split,False)
        data,cells,_,_ = audit.source.load_inputs(roots,ref,farm,split)
        with np.load(base/f"{farm}_{split}.npz") as z:
            for key in ("issue","turbines"):
                np.testing.assert_array_equal(z[key],ref[key])
            pred = z["v15" if model=="v15" else lock["strong"]]
        for d in range(5):
            file = f"{farm}_{model}_{split}_{d}.npz"
            with np.load(root/"v19"/file) as z:
                arrays = dict(z)
            source = logs/audit.RUN/"dev"/f"{farm}_{split}_{d}.npz"
            test_templates(arrays,ref,pred[:,d],lib.FARMS[farm][1],source,d,
                           data[5]["LUG"][:,d],(cells[:,d]//15)%3)
            if split=="V1":
                train = take(arrays, arrays["time"]+5*HOUR<=cutoff)
                assert len(train["time"])==lock["params"][d]["rows"]
                pre.append(train)
                vs.append([score(train["y"],train[k])[:,0].mean() for k in laws.POOL])
                continue
            t = arrays["time"]
            assert t.min() >= cutoff
            if parts:
                np.testing.assert_array_equal(t,times)
            times = t
            costs = {k:score(arrays["y"],arrays[k]) for k in laws.POOL}
            costs["locked"] = costs[lock["winner"]]
            with np.load(root/"v20"/file) as v20, np.load(root/"v21"/file) as v21:
                for key,pair in (("shape",laws.SHAPE), ("ends",laws.ENDS)):
                    fitted = refit(pre[d],arrays,"v17",pair)
                    errors.append(abs(fitted["static"]-lock["params"][d][key]).max())
                    errors.append(abs(fitted["adaptive"]-v20[key]).max())
                    names21 = {"v21":"state","global_prior":"global_prior","global_feedback":"global_feedback"}
                    if key=="ends":
                        names21 = {"control":"state"}
                    for label, arm in names21.items():
                        errors.append(abs(fitted[arm]-v21[label]).max())
                    for label,arm in (("v19","static"), ("v20","adaptive"),("v21","state"),
                                      ("global_prior","global_prior"),("global_feedback","global_feedback")):
                        target = label if key=="shape" else label+"_ctrl"
                        costs[target] = score(arrays["y"],mix(arrays,fitted[arm],*pair))
            parts.append(costs)
    assert max(errors) < 1e-8
    audit.near(np.mean(vs,axis=0), [lock["vs"][k] for k in laws.POOL])
    assert laws.POOL[np.argmin(np.mean(vs,axis=0))] == lock["winner"]
    mean = {k:np.mean([p[k] for p in parts],axis=0) for k in parts[0]}
    scores = {}
    for stage in PINS:
        mean["control"] = mean[stage+"_ctrl"]
        scores[stage] = compare_table(times,mean,names[stage],stage)
    print(model,farm,"checked",float(max(errors)),scores,flush=True)
    return dict(rows=len(times),checks=50,max_weight_error=float(max(errors)),score_error=scores)


def main(logs,folder):
    start = time.monotonic()
    roots = audit.source.archives(logs)
    lib.archive(logs/audit.source.RUN/"dev",audit.previous.PINS["dev"])
    lib.archive(logs/audit.RUN/"dev",audit.PINS["dev"])
    root = logs / study.NAME
    for stage,pin in PINS.items():
        lib.archive(root/stage,pin)
        report = json.loads((root/stage/"results.json").read_bytes())
        for file,sha in report["files"].items():
            assert lib.digest(study.HERE/file)==sha
        for m,stats in report["decisions"].items():
            for key,metric in stats.items():
                for label,decision in metric.items():
                    items = {f:v[key][label] for f,v in report["scores"][m].items()}
                    positive = [f for f,x in items.items() if x["d7"][0]>0 and x["t8"][0]>0]
                    stable = [f for f,x in items.items() if x["quarters"][-1]>0 and np.count_nonzero(np.array(x["quarters"])>0)>=3]
                    ok = len(positive)>1 and min(x["mean"] for x in items.values())>0
                    assert decision==dict(wins=positive,stable=stable,passed=ok,robust=ok and len(stable)>1)
    locks = json.loads((root/"v19/selection.json").read_bytes())
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = {f"{m}_{f}":pool.submit(verify_farm,logs,roots,m,f,locks[m][f])
                for m in study.BACKBONES for f in lib.FARMS}
        result = {k:j.result() for k,j in jobs.items()}
    return dict(results=result,pins=PINS,elapsed=time.monotonic()-start)


if __name__=="__main__":
    study.execute("verify",main,["verify.py"])
