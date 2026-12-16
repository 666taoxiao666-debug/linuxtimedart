"""Matched attribution and delayed incremental feedback. Development only."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import adaptive
import check_adaptive as audit
import run_adaptive as run
from adaptive import dep, replay, HOUR

AUDIT_PIN = "dd9af5a2df1cd811982c15da7b078dc48c42a2edf412db37d594402f01b8ac5c"
study = dep.study
HIGH_CONTROLS = ("matched_hard", "drift_only", "trust_only", "no_surcharge", "unguarded")
TABLES = {
    "v27": HIGH_CONTROLS + ("fixed", "full_fixed", "full_rolling", "late24", "late48",
                           "v22", "v24", "adaptive"),
    "full_rolling": ("full_fixed",),
    "fixed": ("full_fixed",),
    "adaptive": ("v22", "v24", "v27", "gaussian", "sim", "matched_hard"),
    "late24": ("v22", "v24"),
    "late48": ("v22", "v24"),
}
NEEDED = set(TABLES).union(*TABLES.values())
NEAR = dep.study.audit.near


def fit_target(train, test, delay, full):
    """Rebuild each training set on both an issue grid and a maturity grid."""
    t = test["time"]
    ready = t + delay*HOUR
    origin = t.min()
    block = (t-origin)//(336*HOUR)
    features = [dep.features(x, None if full else "distribution") for x in (train,test)]
    def share(time):
        _, ids, counts = np.unique(time,return_inverse=True,return_counts=True)
        return 1./counts[ids]
    prior, current = share(train["time"])*.25, share(t)
    target = np.zeros_like(test["y"])
    alt = np.zeros_like(target)
    scale = np.sqrt(study.LOSS)
    for i in np.unique(block):
        start = origin+i*336*HOUR
        active = block == i
        include = ready<=start
        age = (start-ready[include])/(1008*HOUR)
        w = np.r_[prior, current[include]*np.exp2(-age)]
        x = np.vstack([features[0],features[1][include]])
        y = np.vstack([train["y"],test["y"][include]])
        model = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=96, max_depth=12,
                                    max_features=.75, random_state=2024, n_jobs=1)
        model.fit(x, y*scale, sample_weight=w)
        target[active] = model.predict(features[1][active])/scale
        use = np.flatnonzero((t>=start)&(t<start+336*HOUR))
        past = np.flatnonzero(t<=start-delay*HOUR)
        np.testing.assert_array_equal(past,np.flatnonzero(include))
        np.testing.assert_array_equal(use,np.flatnonzero(active))
        if len(past):
            stamps, ids = np.unique(t[past],return_inverse=True)
            mass = np.bincount(ids,weights=w[len(prior):])
            NEAR(mass, .5**((start-stamps-delay*HOUR)/(1008*HOUR)))
        # Reconstruct the fitted leaves from their training rows and weights.
        for tree in model.estimators_:
            leaf = tree.apply(x)
            nodes = tree.apply(features[1][use])
            sums = np.bincount(leaf, weights=w)
            mean = np.column_stack([np.bincount(leaf,weights=w*v)[nodes]/sums[nodes]
                                    for v in y.T])
            alt[use] += mean/64
    np.testing.assert_allclose(alt,target,rtol=0,atol=1e-10)
    return target


def discounted(test, values, delay, squared=False):
    t, ids, votes, _ = adaptive.origin_mean(test["time"],values,test["anchor"]>=.94)
    # Recursive queue, checked by independent prefix summation at every origin.
    scale = (168 if squared else 336)*HOUR
    if squared:
        votes = votes**2
    available = t+delay*HOUR
    weights = np.exp2((available-t[0])/scale)
    prefix = np.vstack([np.zeros(votes.shape[1]),np.cumsum(votes*weights[:,None],axis=0)])
    exact = prefix[np.searchsorted(available,t,side="right")]*np.exp2((t[0]-t)/scale)[:,None]
    history = np.zeros_like(votes)
    k = 0
    for i,now in enumerate(t):
        if i:
            history[i] = history[i-1]*.5**((now-t[i-1])/scale)
        while k<i and available[k]<=now:
            history[i] += votes[k]*.5**((now-available[k])/scale)
            k += 1
    np.testing.assert_allclose(history,exact,rtol=1e-12,atol=1e-11)
    return history[ids]


def adjust(test, target, delay):
    values = np.column_stack([test["y"]-target,np.ones(len(target))])
    sums = discounted(test,values,delay)
    bias = sums[:,:9]/(sums[:,9:]+12)
    bias[test["anchor"]<.94] = 0
    return target+bias


def protect(test, base, proposal, delay, charge=.5):
    shift = proposal-base
    votes = np.column_stack([np.sum(shift*(test["y"]-base)*study.LOSS,axis=1),
                             np.sum(shift**2*study.LOSS,axis=1)])
    slope, size = discounted(test,votes,delay).T
    risk = np.sqrt(discounted(test,votes[:,:1],delay,True)[:,0])
    amount = np.clip((slope-charge*risk)/(.02+size),0.,1.)
    amount[test["anchor"]<.94] = 1.
    if delay==5:
        NEAR(amount,audit.trust(test,base,proposal,charge))
    return adaptive.mix(base,proposal,amount)


def estimate(train, test, raw, rated, pred, old_target, weights):
    templates = dep.seams(raw,rated)
    gw = dep.calibrate(train,test,center="gaussian")[0]
    def project(target, center):
        prior = weights if center=="v17" else gw
        result = adaptive.project(test,target,center,prior,templates)
        NEAR(result,audit.projected(test,target,center,prior,templates))
        return result
    out = {k:v for k,v in pred.items() if k in NEEDED}
    base = out["v22"]
    high = test["anchor"]>=.94
    out["matched_hard"] = np.where(high[:,None],base,out["v27"])
    def branches(target, delay):
        first = project(adjust(test,old_target,delay),"v17")
        second = project(adjust(test,target,delay),"gaussian")
        return first,second
    def guarded(left,right,delay,charge=.5):
        return (protect(test,base,left,delay,charge)+protect(test,base,right,delay,charge))/2
    main = pred["target"]
    left,right = branches(main,5)
    NEAR(left,pred["v25"])
    NEAR(guarded(left,right,5),pred["v27"])
    raw_right = project(main,"gaussian")
    NEAR((pred["v24"]+raw_right)/2,pred["unguarded"])
    out["drift_only"] = (left+right)/2
    out["trust_only"] = guarded(pred["v24"],raw_right,5)
    out["no_surcharge"] = guarded(left,right,5,0.)
    for k in HIGH_CONTROLS:
        NEAR(out[k][~high],out["v27"][~high])
    for key, target in (("full_rolling",fit_target(train,test,5,True)),("full_fixed",old_target)):
        second = project(adjust(test,target,5),"gaussian")
        out[key] = (pred["v26"]+protect(test,base,second,5))/2
    for delay in (24,48):
        target = fit_target(train,test,delay,False)
        out["late"+str(delay)] = guarded(*branches(target,delay),delay)
    assert set(out)==NEEDED
    return out


def describe(data):
    high = data["anchor"]>=.94
    t = data["time"]
    diag = dict(rows=len(t), high=int(high.sum()), origins=len(np.unique(t[high])))
    if high.any():
        diag.update(truth=float(data["y"][high,:6].mean()),b10=float(data["y"][high,7].mean()))
    return diag


def fit(logs,roots,farm,group,d,lock):
    train,test,raw = replay.split_rows(logs,roots,farm,group,d,lock)
    name = f"{group}_{farm}_{d}.npz"
    with np.load(logs/run.ROOT/"rounds"/name) as z:
        pred = {k:z[k] for k in (*sorted(NEEDED.intersection(run.ARMS)), "v25","v26","target")}
        for key in ("time","rows"):
            np.testing.assert_array_equal(test[key],z[key])
    with np.load(logs/replay.ROOT/"rounds"/name) as old:
        out = estimate(train,test,raw,run.lib.FARMS[farm][1],pred,old["target"],old["w22"])
    losses = {k:study.cost(test["y"],v) for k,v in out.items()}
    for k,v in out.items():
        NEAR(losses[k],dep.verify.score(test["y"],v))
    by_pair = {k:(v[:,:6]-test["y"][:,:6])**2 for k,v in out.items() if k in ("v22","v24","v27")}
    print("checked",group,farm,d,flush=True)
    return test["time"],test["anchor"]>=.94,losses,by_pair,describe(train),describe(test)

def leave_days(t, change, width):
    day = t//(24*HOUR)
    bins = day-day.min()
    totals = np.bincount(bins,weights=change)
    counts = np.bincount(bins)
    indices = np.arange(len(counts)-width+1)
    def remaining(a):
        prefix = np.r_[0,np.cumsum(a)]
        return prefix[-1]-prefix[indices+width]+prefix[indices]
    means = remaining(totals)/remaining(counts)
    for i in (means.argmin(),means.argmax()):
        NEAR(means[i],change[(bins<i)|(bins>=i+width)].mean())
    return dict(low=float(means.min()), high=float(means.max()),
                positive=int((means>0).sum()), total=len(means),
                worst_start=str(np.datetime64(int(day.min()+means.argmin()),"D")))


def aggregate(parts, main):
    t,high,_,_,prior,now = parts[0]
    for row in parts:
        np.testing.assert_array_equal(row[0],t)
        np.testing.assert_array_equal(row[1],high)
        assert row[4]==prior and row[5]==now
    result = dict(train=prior,test=now,high={},high_quarters=[],pairs={},remove={},retention={})
    costs = {k:np.stack([p[2][k] for p in parts]) for k in sorted(NEEDED)}
    means = {k:c.mean(axis=0) for k,c in costs.items()}
    for k in ("v22","v24","v27","fixed","gaussian","sim","adaptive","unguarded"):
        NEAR(means[k].mean(axis=0),[main["v27"]["scores"][k][m] for m in study.METRICS])
    worst = 0.
    for name,refs in TABLES.items():
        rec = study.summarize(t,{k:means[k] for k in (name,*refs)},name,refs)
        for ref in refs:
            delta = (costs[ref]-costs[name]).mean(axis=1)
            for j,metric in enumerate(study.METRICS):
                rec[ref][metric]["delays"] = delta[:,j].tolist()
                NEAR(np.mean(delta[:,j]),rec[ref][metric]["mean"])
        worst = max(worst,dep.verify.compare_table(t,means,rec,name))
        result[name] = rec
    result["score_error"] = worst
    for key in ("v22","v24",*HIGH_CONTROLS):
        gap = means[key][:,0]-means["v27"][:,0]
        result["high"][key] = float(gap[high].mean())
        if key in HIGH_CONTROLS:
            NEAR(gap[high].mean()*high.mean(),gap.mean())
    for stamps in np.array_split(np.unique(t),4):
        mask = high & np.isin(t,stamps)
        diag = {"rows":int(mask.sum())}
        if mask.any():
            for k in ("v22","v24","matched_hard"):
                diag[k] = float((means[k][mask,0]-means["v27"][mask,0]).mean())
        result["high_quarters"].append(diag)
    for k in ("v22","v24","matched_hard","adaptive"):
        gap = means[k][:,0]-means["v27"][:,0]
        result["remove"][k] = {str(w):leave_days(t,gap,w) for w in (7,14)}
    for k in ("v22","v24"):
        pair = np.mean([p[3][k]-p[3]["v27"] for p in parts],axis=0)
        NEAR(pair.mean(axis=1),means[k][:,0]-means["v27"][:,0])
        result["pairs"][k] = dict(all=pair.mean(axis=0).tolist(),high=pair[high].mean(axis=0).tolist())
    for k in ("late24","late48","adaptive"):
        ref = means["v22"][:,0]-means["v24"][:,0]
        gain = means["v22"][:,0]-means[k][:,0]
        margin = study.audit.previous.intervals(t,gain-.8*ref)
        audit.check_gap(t,gain-.8*ref,margin)
        margin["ratio"] = float(gain.mean()/ref.mean()) if ref.mean()>0 else None
        result["retention"][k] = margin
    return result


def evaluate(logs,folder):
    roots,locks = run.inputs(logs)
    base = logs/run.ROOT
    run.lib.archive(base/"audit",AUDIT_PIN)
    main = json.loads((base/"rounds/results.json").read_bytes())
    receipt = json.loads((base/"audit/results.json").read_bytes())
    assert receipt["source"]==run.lib.digest(base/"rounds/sha256.json")
    for source in (main,receipt):
        for k,sha in source["files"].items():
            assert run.lib.digest(adaptive.HERE/k)==sha
    scores,decisions,goals = {},{},{}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for group in run.GROUPS:
            model = "v15" if group=="early" else group
            jobs = {farm:[pool.submit(fit,logs,roots,farm,group,d,lock) for d in range(5)]
                    for farm,lock in locks[model].items()}
            farms = {}
            for farm,tasks in jobs.items():
                section = aggregate([p.result() for p in tasks],main["scores"][group][farm])
                farms[farm] = section
                print("replayed",group,farm,section["score_error"],flush=True)
            scores[group] = farms
            decisions[group] = {k:study.decisions({f:s[k] for f,s in farms.items()},refs)
                                for k,refs in TABLES.items()}
            if group!="early":
                goals[group] = {k:run.objective(farms,k) for k in ("late24","late48","adaptive")}
    return dict(scores=scores,decisions=decisions,goals=goals,audit=AUDIT_PIN,
                pairs=[[i+1,j+1] for i,j in dep.verify.PAIRS])


if __name__ == "__main__":
    run.execute("stress",evaluate,["stress.py","STRESS.md"])
