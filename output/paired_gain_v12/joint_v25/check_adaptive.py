"""Independently reconstruct the rolling forecasts, controls and scores."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import run_adaptive as run
import audit_rounds as old
from adaptive import HERE, dep, replay

verify, lib, loss = dep.verify, dep.lib, old.LOSS
HOUR = verify.HOUR


def feedback(test, values, all_states=False, squared=False):
    """Process an explicit maturity queue. Never prefix-sum discounted values."""
    t = test["time"]
    origins, ids = np.unique(t, return_inverse=True)
    use = np.ones(len(t), bool) if all_states else test["anchor"] >= .94
    bins = ids[use]
    count = np.bincount(bins, minlength=len(origins))
    terms = np.column_stack([np.bincount(bins, weights=x, minlength=len(origins))
                             for x in values[use].T]) / np.maximum(1, count[:,None])
    if not squared:
        return verify.causal(origins, terms)[ids]
    out = np.zeros(len(origins))
    k = 0
    for i, now in enumerate(origins):
        if i:
            out[i] = out[i-1] * .5**((now-origins[i-1])/(168*HOUR))
        while k < i and origins[k]+5*HOUR <= now:
            out[i] += terms[k,0]**2 * .5**((now-origins[k]-5*HOUR)/(168*HOUR))
            k += 1
    return np.sqrt(out[ids])


def correction(test, target, pooled=False):
    prior = np.column_stack([test["y"]-target, np.ones(len(target))])
    totals = feedback(test, prior, all_states=pooled)
    result = totals[:,:9]/(12+totals[:,9:])
    result[test["anchor"]<.94] = 0
    return result, totals[:,9]


def trust(test, baseline, proposal, discount=.5):
    change = proposal-baseline
    product = np.sum(loss * (test["y"]-baseline)*change, axis=1)
    length = np.sum(loss * change*change, axis=1)
    terms = np.stack([product,length], axis=1)
    linear, quad = feedback(test,terms).T
    noise = feedback(test,terms,squared=True)
    gain = linear - discount*noise
    rate = np.maximum(0, np.minimum(1, gain/(quad+.02)))
    rate[test["anchor"]<.94] = 1
    return rate


def targets(train, test, rolling=True):
    def features(x):
        return np.column_stack([x["forecast"], x["anchor"], x["state"]==1, x["state"]==2,
                                x["weather"].reshape(len(x["anchor"]), -1)])
    def masses(t):
        stamps, n = np.unique(t,return_counts=True)
        return 1./n[np.searchsorted(stamps,t)]
    t = test["time"]
    width = 336*HOUR if rolling else int(t.max()-t.min()+1)
    start = t.min()
    assert train["time"].max()+5*HOUR <= start
    train_x, test_x = features(train), features(test)
    weights = masses(train["time"]) * (.25 if rolling else 1.)
    current = masses(t)
    fits = []
    pred = np.zeros((len(t),9))
    while start <= t.max():
        block = np.flatnonzero((t>=start) & (t<start+width))
        if len(block):
            mature = np.flatnonzero(t<=start-5*HOUR)
            lag = (start-5*HOUR-t[mature])/(1008*HOUR)
            x = np.concatenate([train_x, test_x[mature]])
            y = np.concatenate([train["y"], test["y"][mature]])
            mass = np.concatenate([weights, np.exp2(-lag)*current[mature]])
            forest = ExtraTreesRegressor(n_estimators=64,min_samples_leaf=96,
                                         max_depth=12,max_features=.75,
                                         random_state=2024,n_jobs=1)
            forest.fit(x, y*np.sqrt(loss), sample_weight=mass)
            features_now = test_x[block]
            for tree in forest.estimators_:
                pred[block] += tree.tree_.value[tree.apply(features_now),:,0]
            fits.append([start,len(x),len(block)])
        start += width
    return pred/64/np.sqrt(loss), fits


def projected(test, target, center, prior, templates):
    a, b = (test[k]-test[center] for k in dep.laws.ENDS)
    e = target-test[center]
    stats = np.column_stack([np.sum(x*y*loss, axis=1) for x,y in
                            ((a,a),(a,b),(b,b),(a,e),(b,e))])
    # The independent solver uses a 0.1 penalty. Rescale the data term.
    w = verify.optimum(stats*(.1/.003), prior)
    path = verify.mix(test, w, *dep.laws.ENDS, center)
    if templates is None:
        return path
    return old.choose(path,target,templates)[0]

def examine(logs, roots, farm, group, delay, lock):
    train, test, raw = replay.split_rows(logs, roots, farm, group, delay, lock)
    name = f"{group}_{farm}_{delay}.npz"
    with np.load(logs/run.ROOT/"rounds"/name) as z:
        saved = dict(z)
    for key in ("time","rows"):
        np.testing.assert_array_equal(saved[key], test[key])
    errors = {}
    def compare(key, value):
        errors[key] = float(np.max(abs(value-saved[key])))
        np.testing.assert_allclose(value,saved[key],atol=1e-9,rtol=0.,err_msg=key)

    high = test["anchor"] >= .94
    weights, base, _ = old.check_fit(train,test)
    gauss, gaussian, _ = old.check_fit(train,test,center="gaussian")
    templates = old.alternative_paths(raw,lib.FARMS[farm][1])
    target = old.fit_target(train,test)
    def original(goal):
        return projected(test,goal,"v17",weights,templates)
    v24 = original(target)
    pred = dict(v22=base, v24=v24, gaussian=gaussian,
                sim=old.check_fit(train,test,center="sim")[1],
                hard=np.where(high[:,None],base,v24),
                soft=np.where(high[:,None],(base+v24)/2,v24))
    bias, count = correction(test,target)
    compare("bias",bias)
    compare("effective",count)
    pred["v25"] = original(target+bias)
    pred["vs_only"] = original(target+np.column_stack([bias[:,:6], np.zeros_like(bias[:,6:])]))
    pred["pooled"] = original(target+correction(test,target,True)[0])
    def guarded(x, penalty=.5):
        rate = trust(test,base,x,penalty)
        return base*(1-rate[:,None]) + x*rate[:,None]
    compare("alpha",trust(test,base,pred["v25"]))
    pred["v26"] = guarded(pred["v25"])
    pred["no_deduction"] = guarded(pred["v25"],0.)
    pred["no_drift"] = guarded(v24)
    pred["half"] = np.where(high[:,None], (base+pred["v25"])/2,pred["v25"])
    target, fits = targets(train,test)
    fixed = targets(train,test,False)[0]
    np.testing.assert_array_equal(saved["fits"],fits)
    compare("target",target)
    adjustment = correction(test,target)[0]
    compare("adaptive_bias",adjustment)
    corrected = target+adjustment
    def current(y, seams=templates):
        return projected(test,y,"gaussian",gauss,seams)
    moving = current(corrected)
    compare("adaptive_alpha",trust(test,base,moving))
    pred["adaptive"] = guarded(moving)
    pred["v27"] = (pred["adaptive"]+pred["v26"])/2
    pred["fixed"] = (guarded(current(fixed+correction(test,fixed)[0]))+pred["v26"])/2
    pred["residual"] = (guarded(original(corrected))+pred["v26"])/2
    pred["no_seam"] = (guarded(current(corrected,None))+pred["v26"])/2
    pred["unguarded"] = (current(target)+v24)/2
    assert set(pred)==run.ARMS
    for key, x in pred.items():
        compare(key,x)
    assert set(saved) == set(errors) | {"time","rows","fits"}
    costs = {k:verify.score(test["y"],x) for k,x in pred.items()}
    return test["time"], costs, errors, high, fits


def check_gap(t, change, row):
    near = dep.study.audit.near
    days = t//(24*HOUR)
    day = days - days.min()
    ids = np.searchsorted(np.unique(t),t)
    near(row["mean"], change.mean())
    for key,bins,width in (("d7",day,7),("d14",day,14),("t8",ids,8)):
        near(row[key],lib.intervals(bins,width,change))
    near(row["adjusted"],replay.source.adjusted(day,change))


def review(parts, section, original, previous):
    t, _, _, high, fits = parts[0]
    near = dep.study.audit.near
    np.testing.assert_array_equal(fits,section["fits"])
    for stamp, _, _, group, _ in parts:
        np.testing.assert_array_equal(stamp,t)
        np.testing.assert_array_equal(group,high)
    costs = {k:np.stack([p[1][k] for p in parts]) for k in run.ARMS}
    means = {k:np.mean(x,axis=0) for k,x in costs.items()}
    for k in ("v22","v24","gaussian","sim"):
        row = (original["v24"]["scores"][k] if k.startswith("v")
               else previous["extra"]["scores"][k+"_joint"])
        near([row[m] for m in dep.study.METRICS], means[k].mean(axis=0))
    worst = 0.
    for key, refs in run.COMPARISONS.items():
        worst = max(worst,verify.compare_table(t,means,section[key],key))
        for ref in refs:
            delta = (costs[ref]-costs[key]).mean(axis=1)
            for i,metric in enumerate(dep.study.METRICS):
                near(section[key][ref][metric]["delays"],delta[:,i])
        gain = means["v22"][:,0] - means[key][:,0]
        old_gain = means["v22"][:,0] - means["v24"][:,0]
        retention = section["retention"][key]
        check_gap(t,gain-.8*old_gain,retention)
        if old_gain.mean()>0:
            near(retention["ratio"],gain.mean()/old_gain.mean())
        else:
            assert retention["ratio"] is None
    for label,table in section["contributions"].items():
        use = high if label=="high" else ~high
        diag = section["diagnostics"][label]
        assert use.sum()==diag["n"] and len(np.unique(t[use]))==diag["origins"]
        for key, row in table.items():
            diff = means["v22"][:,0] - means[key][:,0]
            near(row["within"],diff[use].mean())
            check_gap(t,np.where(use,diff,0),row["contribution"])
    return dict(errors={k:max(p[2][k] for p in parts) for k in parts[0][2]},
                score_error=worst, rows=len(t), origins=len(np.unique(t)), refits=len(fits))


def verdict(farms, decisions, goals):
    for stage, refs in run.COMPARISONS.items():
        for ref in refs:
            for key in ("vs","b10"):
                records = {f:x[stage][ref][key] for f,x in farms.items()}
                positive = [f for f,r in records.items() if r["t8"][0]>0 and r["d7"][0]>0]
                stable = [f for f,r in records.items() if r["quarters"][-1]>0
                          and sum(v<=0 for v in r["quarters"])<=1]
                success = all(r["mean"]>0 for r in records.values()) and len(positive)>=2
                assert decisions[stage][ref][key] == dict(wins=positive, stable=stable,
                    passed=success, robust=success and len(stable)>=2)
        if goals:
            keep = all((r["retention"][stage]["ratio"] or 0)>=.8
                       for f,r in farms.items() if f!="HoT")
            hot = farms["HoT"][stage]
            back = hot["v22"]["vs"]["mean"]>=0
            win = all(hot["v24"]["vs"][k][0]>0 for k in ("t8","d7"))
            assert goals[stage]==dict(preserved=keep,recovered=back,above_v24=win,
                                      passed=keep and back and win)


def audit(logs, folder):
    roots, locks = run.inputs(logs)
    result = json.loads((logs/run.ROOT/"rounds/results.json").read_bytes())
    original = json.loads((logs/replay.ROOT/"rounds/results.json").read_bytes())
    previous = json.loads((logs/replay.ROOT/"audit/results.json").read_bytes())
    for name, sha in result["files"].items():
        assert lib.digest(HERE/name)==sha
    assert result["sources"]==run.PINS
    assert set(result["scores"])==set(run.GROUPS)
    out = {}
    with ProcessPoolExecutor(max_workers=7) as pool:
        for group, farms in result["scores"].items():
            model = "v15" if group=="early" else group
            assert set(farms)==set(locks[model])
            tasks = {f:[pool.submit(examine,logs,roots,f,group,d,locks[model][f])
                        for d in range(5)] for f in farms}
            out[group] = {}
            for f,jobs in tasks.items():
                entry = review([job.result() for job in jobs],farms[f],
                               original["scores"][group][f],previous["checks"][group][f])
                out[group][f] = entry
                print("verified",group,f,max(entry["errors"].values()),entry["score_error"],flush=True)
            verdict(farms,result["decisions"][group],result["goals"].get(group))
    return dict(checks=out)


if __name__ == "__main__":
    run.execute("audit",audit,["check_adaptive.py"])
