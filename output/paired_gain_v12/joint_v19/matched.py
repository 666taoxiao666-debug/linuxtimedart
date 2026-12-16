"""Post hoc comparison of identical online learning on alternative templates."""
from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np

import conditional
import online
from verify import refit, take, mix, score, PINS, study, lib, audit, laws, HOUR

MID = {"Kelmarsh":"2021-04-01", "Penmanshiel":"2020-04-01", "HoT":"2023-08-16"}
CENTERS = ("v17", "sim", "gaussian", "matched")


def fit_both(train, test, center, pair, rule="soft"):
    # Independent recursive normal equations and prefix implementation.
    weights = refit(train,test,center,pair,rule)
    if rule == "soft":
        a = dict(train,v17=train[center])
        b = dict(test,v17=test[center])
        original = study.fit(a["time"],a,pair)
        comparison = conditional.update(a,b,pair,original)
        audit.near(comparison["full"],weights["state"])
        audit.near(comparison["pooled"],weights["adaptive"])
    return {label:score(test["y"],mix(test,w,*pair,center)) for label,w in weights.items()}


def run_one(logs, f, model, early, edge):
    root = logs/study.NAME
    pivot = int(np.datetime64(MID[f],"ns").astype(np.int64)) if early else edge
    parts = []
    for d in range(5):
        file = f"{f}_{model}_V2_{d}.npz"
        past = online.get_data(root/"v19"/f"{f}_{model}_V1_{d}.npz")
        train = take(past,past["time"]+5*HOUR <= pivot)
        if early:
            test = take(past, (past["time"]>=pivot) & (past["time"]+5*HOUR<=edge))
        else:
            test = online.get_data(root/"v19"/file)
        assert train["time"].max()+5*HOUR <= test["time"].min()
        if parts:
            np.testing.assert_array_equal(t,test["time"])
        t = test["time"]
        costs = {}
        for center in CENTERS:
            fitted = fit_both(train,test,center,laws.ENDS)
            for k in ("state","adaptive","static_state"):
                costs[center+"_"+k] = fitted[k]
        costs["v17"] = score(test["y"],test["v17"])
        costs["hard"] = fit_both(train,test,"v17",laws.ENDS,"hard")["state"]
        costs["shape"] = fit_both(train,test,"v17",laws.SHAPE)["state"]
        if not early:
            with np.load(root/"v21"/file) as z:
                audit.near(costs["v17_state"],score(test["y"],mix(test,z["control"],*laws.ENDS)))
                audit.near(costs["shape"],score(test["y"],mix(test,z["v21"],*laws.SHAPE)))
        parts.append(costs)
    full = {n:np.stack([p[n] for p in parts]) for n in parts[0]}
    checks = {k+"_benefit":(k+"_adaptive",k+"_state") for k in CENTERS}
    for key in ("sim_state","gaussian_state","matched_state","v17_static_state","hard","shape","v17"):
        checks[key+"_minus_main"] = (key,"v17_state")
    result = {"rows":len(t),"origins":len(np.unique(t)),
              "scores":{k:v.mean(axis=(0,1)).tolist() for k,v in full.items()}}
    month = t.astype("datetime64[ns]").astype("datetime64[M]")
    days = t//(24*HOUR)
    ids = np.unique(t,return_inverse=True)[1]
    for name,(a,b) in checks.items():
        gains = full[a]-full[b]
        delta = gains.mean(axis=0)
        record = {}
        for j,metric in ((0,"vs"),(2,"b10")):
            item = audit.previous.intervals(t,delta[:,j])
            item["months"] = {str(m):float(delta[month==m,j].mean()) for m in np.unique(month)}
            item["delays"] = gains[:,:,j].mean(axis=1).tolist()
            for key,index,width in (("d7",days-days.min(),7),("t8",ids,8)):
                if item[key] is not None:
                    audit.near(lib.intervals(index,width,delta[:,j]),item[key])
            record[metric] = item
        result[name] = record
    print(f,model,early,len(t),result["v17_benefit"]["vs"]["mean"],flush=True)
    return result


def main(logs,folder):
    import json
    start = time.monotonic()
    root = logs/study.NAME
    for stage,pin in PINS.items():
        lib.archive(root/stage,pin)
    locks = json.loads((root/"v19/selection.json").read_bytes())
    results = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks = {}
        for name,model,early in (("v15","v15",False),("strong","strong",False),("early","v15",True)):
            tasks[name] = {f:pool.submit(run_one,logs,f,model,early,rec["cutoff"])
                           for f,rec in locks[model].items()}
        for name, jobs in tasks.items():
            results[name] = {f:job.result() for f,job in jobs.items()}
    return dict(scores=results,pins=PINS,elapsed=time.monotonic()-start)


if __name__=="__main__":
    study.execute("matched",main,["MATCH.md","matched.py","verify.py","conditional.py","online.py"])
