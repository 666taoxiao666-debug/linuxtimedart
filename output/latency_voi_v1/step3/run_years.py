"""Run the four approved annual replays with the frozen Step 1/2/2b code and models."""

import argparse
import copy
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(HERE / "preflight"))
from scripts import run_latency_voi_step2b as runner
from scripts import run_latency_voi_step1 as one
from scripts import evaluate_g2b_sealed as sealed
from build_paired import build
from replay_points import predict
from score_years import YEARS

R, B, S = runner.R, runner.B, runner.S
L = one.L
CASES = [f"{f}_{y}" for f, ys in YEARS.items() for y in ys]
FREEZE = "c2502e867daeb85348a77f3ace2b9255d1c9359492635713ecf4fc1832587ab2"


def checked(path, sha):
    if path.resolve() != path.absolute() or R.file_sha(path) != sha:
        raise ValueError(f"Unexpected input: {path}")
    return path


def npread(path, *names):
    with np.load(path, allow_pickle=False) as packet:
        return [packet[k] for k in names]


def emit(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    R.save_arrays(path, **arrays)


def hot_rows(root, logs, folder, issue, turbine, packed, year):
    """Recover individual upstream missing flags from the registered hourly observations."""
    stats = R.read(logs / one.HOT_STATS)
    times = pd.date_range("2023-01-01T01:00", "2026-01-01", freq="h", inclusive="left")
    identities = {}
    upstream, _ = sealed.sealed_midas(root, times, identities, (2023, 2024, 2025))
    stat_path = folder / "hourly_scada.csv"
    frame = pd.read_csv(stat_path)
    frame["timestamp_hour_end_utc"] = pd.to_datetime(frame["timestamp_hour_end_utc"], utc=True)
    field = frame.set_index(["turbine_id", "timestamp_hour_end_utc"]).sort_index()
    units = sorted(frame.turbine_id.unique())
    hidx = np.searchsorted(times.asi8, issue)[:, None] + np.arange(-23, 1)
    if not np.array_equal(times.asi8[hidx[:, -1]], issue):
        raise ValueError("HoT UTC alignment")
    raw = np.stack([sealed.hot.scada_values(field.loc[u].reindex(times.tz_localize("UTC"))) for u in units])
    scada = raw[turbine[:, None], hidx]
    up = upstream.to_numpy()[hidx]
    missing = ~np.isfinite(up).all(-1)
    physical = np.concatenate([scada[..., :-1], up, missing[..., None], scada[..., -1:]], axis=2)
    rebuilt = physical.copy()
    rebuilt[..., L.STATION] = np.where(np.isfinite(up), up, np.asarray(stats["upstream_fill"]))
    rebuilt = ((rebuilt - stats["mean"]) / stats["scale"]).astype(np.float32)
    if not np.array_equal(rebuilt, packed):
        raise ValueError(f"{year}: original 21-channel input differs, max {np.nanmax(np.abs(rebuilt-packed))}")
    identities[str(stat_path)] = R.file_sha(stat_path)
    return physical.astype(np.float32), identities


class Run:
    def __init__(self, logs, out):
        self.logs, self.out = logs, out
        self.base = logs / "latency_voi_v1"
        self.src, self.b = self.base / "step1/formal", self.base / "step2b/formal"
        spec = R.read(checked(HERE / "freeze.json", FREEZE))
        for rel, sha in spec["stage_files_sha256"].items():
            checked(HERE / rel, sha)
        self.spec = R.read(runner.PROTOCOL)
        self.reg = R.read(checked(self.src / "registry.json", spec["step1_registry_sha256"]))
        self.freeze = R.read(checked(self.b / "freeze.json", spec["step2b_freeze_sha256"]))
        code, dirty = runner.identity()
        S.require(not dirty and code == self.freeze["identity"]["code"], "Frozen source checkout differs")
        self.cells = B.cells(self.spec["axes"], False)
        self.old = S.Parameters(power_bins=3, shrinkage_k=80, memory_W=128)
        self.new = B.Params(**self.freeze["parameters"])
        self.roots = {"new": out/"issued_new", "old": out/"issued_old"}
        launch = dict(cases=CASES, freeze=FREEZE, code=code, adapter_sha256=R.file_sha(Path(__file__)),
                      protocol=spec, historical_opening=True)
        original = out / "launch.json"
        if original.exists() and R.read(original) != launch:
            old = R.read(original)
            expected = "2d5089dc5f553d9c897370d6e1158e82607bf0b99a6fe77da4b4a729b062cbc4"
            S.require(old == {**launch,"adapter_sha256":expected}, "Unrelated prior launch")
            correction = out / "resume.json"
            if not correction.exists():
                S.require(not (out/"results.json").exists() and not (out/"HoT_2024").exists(),
                          "Old comparator correction must precede HoT and joint scoring")
            R.bind(correction,dict(previous_launch_sha256=R.file_sha(original),launch=launch,
                   reason="Use the evaluation start as the Step 1 residual maturity cutoff for old LG/LUG. "
                          "All Kelmarsh and Penmanshiel training residuals matured before both cutoffs."))
        else:
            R.bind(original,launch)

    def parent(self, name):
        return checked(self.src / name, self.reg[name]["sha256"])

    def annual(self, farm, year):
        case = f"{farm}_{year}"
        meta = R.read(self.parent(f"inputs/{farm}.json"))["inputs"]
        if farm == "HoT":
            folder = self.logs / "G2/g2b84_bc7730e_r1/sealed_prep"
            ref = R.read(one.ROOT / "output/g2b/sealed_prep/server/sealed_prep/prepared_complete.json")
            S.require(ref == R.read(folder / "prepared_complete.json"), "HoT preparation identity")
            pack = checked(folder/f"{year}.npz", ref["packs"][str(year)])
            bind = R.read(one.ROOT / "output/x3/x3_f8af1b6/q1/history_binding.json")
            point = folder / "points.npz"
            points = [checked(point, bind["farms"]["HoT"]["HoT_2024"]["identities"][str(point)])]
            stats = R.read(checked(self.logs/one.HOT_STATS, meta[one.HOT_STATS]))
            cutoff = "2026-01-01"
        else:
            folder = self.logs / one.G1_BASE / farm
            ref = R.read(one.ROOT / "output/g1/preparation_78/prepared" / farm / "prepared.json")
            S.require(ref == R.read(folder / "prepared.json"), "G1 preparation identity")
            pack = checked(folder/"test.npz", ref["artifacts"]["test.npz"])
            points = [checked(folder/n, ref["inputs"][str(folder/n)]) for n in ("points_0.npz","points_1.npz")]
            stats = ref
            cutoff = one.CUTOFF
        issue, unit, target, truth, x21, x50 = npread(pack, "issue", "turbines", "times", "truth", "x21", "x50")
        checked_keys = R.read(one.ROOT / f"output/x2/x2_0f24875/a/A/{farm}_cohorts.json")["keys"][case]
        S.require(L.key_bytes(issue, unit, truth) == checked_keys, f"{case} cohort identity")
        L.check_keys(issue, target)
        S.require(L.period(target, [f"{year}-01-01",f"{year+1}-01-01"]).all(), "Unauthorized target")
        ids = {str(p):R.file_sha(p) for p in [pack,*points]}
        if farm == "HoT":
            rows, extra = hot_rows(self.logs.parents[1], self.logs, folder, issue, unit, x21, year)
            ids.update(extra)
            retro, = npread(pack, "retrofit")
        else:
            rows = L.decode_rows(x21.reshape(-1,21), ref["scaler"]["mean"], ref["scaler"]["scale"]).reshape(x21.shape)
            retro = None
        first = issue.min() // L.HOUR - 23
        hours = np.arange(first, issue.max() // L.HOUR + 1).astype("datetime64[h]")
        hidx = one.window_axes(issue, first)
        reader = one.PointReader(points)
        delays = self.spec["axes"]["delays_h"]
        try:
            tables = [L.delayed_tables(hours, reader, d, cutoff, issue.max().astype("datetime64[ns]")) for d in delays]
        finally:
            reader.close()
        hist, const = L.standardize_tables(tables[:1], stats["nwp_mean"], stats["nwp_scale"])
        binding = 0.
        for lo in range(0,len(issue),2048):
            sl = slice(lo,lo+2048)
            block = L.assemble_gfs(hist,const,hidx[sl],np.zeros(len(issue[sl]),int))
            binding = max(binding,L.binding_check(x50[sl,:,20:49],block))
        return dict(issue=issue,unit=unit,truth=truth,target=target,rows=rows,retro=retro,hidx=hidx,
                    tables=tables,inputs=ids,binding=binding,keys=checked_keys)

    def field(self, farm, year, a):
        # Keep true calendar years explicit. Only the training geometry comes from the V1 reader.
        keypath = f"marginals/{farm}/keys.npz"
        parent = self.parent(keypath)
        geo = B.Geometry(self.src, farm, self.spec, "select", {keypath})
        g = geo.field = copy.copy(geo.field)
        split = g.split = f"{farm}_{year}"
        u,t,y = a["unit"],a["issue"],a["truth"]
        g.schedule = np.arange(S.ns(f"{year}-01-01"),S.ns(f"{year+1}-01-01")-3*L.HOUR,L.HOUR)
        avail = L.availability(a["target"])
        S.validate_keys(t,u,a["target"],avail,g.units)
        if farm == "HoT" and year == 2025:
            prev = self.out / "HoT_2024" / "observed_keys.npz"
            checked(prev, R.read(self.out/"HoT_2024"/"completed.json")["observed_keys_sha256"])
            pt,pu,pa = npread(prev,"issue","unit","available")
        else:
            pt,pu,pa = npread(parent,"V2_issue","V2_turbine","V2_available")
        train_units = np.unique(np.concatenate(npread(parent,"B1_turbine","B2_turbine","B3_turbine")))
        tt,tu,ta = (np.concatenate((x,z)) for x,z in ((pt,t),(pu,u),(pa,avail)))
        reg = np.isin(tu, train_units)
        g.groups = S.announced_rosters(g.schedule,tt[reg],tu[reg],ta[reg],g.units)
        ts,matrix = S.index_grid(t,u,g.units)
        pos = np.searchsorted(g.schedule,ts)
        S.require(np.array_equal(g.schedule[pos], ts), "Issued hour outside year")
        g.rows = np.full((len(g.schedule),len(g.units)),-1,np.int32)
        g.rows[pos] = matrix
        g.count = np.zeros(len(g.schedule),int)
        g.row_ok = np.zeros(len(g.schedule),bool)
        g.roster = np.zeros(g.rows.shape,bool)
        g.y = np.full((len(g.schedule),4),np.nan)
        g.due = np.zeros(g.y.shape,np.int64)
        g.history, geo.candidates = {}, {}
        for members, ticks in g.groups.items():
            ticks = np.asarray(ticks)
            g.count[ticks] = len(members)
            g.roster[np.ix_(ticks,members)] = True
            rows = g.rows[np.ix_(ticks,members)]
            good = (rows >= 0).all(1)
            g.row_ok[ticks] = good
            valid = rows[good]
            g.y[ticks[good]] = y[valid].sum(axis=1,dtype=float)
            g.due[ticks[good]] = avail[valid].max(axis=1)
            g.history[members] = np.flatnonzero((g.hist_rows[:,members]>=0).all(1))
            geo.candidates[members] = np.flatnonzero((geo.rows[:,members]>=0).all(1))
        geo.segment[split] = dict(unit=u,issue=t)
        g.bits[split] = {d:table["masks"][a["hidx"][:,-1],6:10]>0 for d,table in zip(self.spec["axes"]["delays_h"],a["tables"])}
        emit(self.out/split/"observed_keys.npz",issue=t,unit=u,available=avail)
        return geo

    def prepare_cells(self, farm, a, geo, cache):
        g = geo.field
        delay_list = self.spec["axes"]["delays_h"]
        keys = self.parent(f"marginals/{farm}/keys.npz")
        splits = ("B1","B2","B3")
        with np.load(keys,allow_pickle=False) as z:
            bank = {k:np.concatenate([z[f"{s}_{k}"] for s in splits]) for k in ("issue","available","turbine")}
        common = np.ones((len(g.schedule),4),bool)
        support = common.copy()
        masks = {}
        for bb in self.spec["axes"]["backbones"]:
            for seed in self.spec["axes"]["seeds"]:
                for info in ("LG","LUG"):
                    prefix = f"fits/{farm}/{bb}/{seed}/{info}_mix"
                    names = ["selected.pt"] if bb=="TSMixer" else [f"h{i}.txt" for i in range(1,5)]
                    for name in ["fit.json",*names]:
                        self.parent(f"{prefix}/{name}")
                    chunks = [[] for _ in delay_list]
                    for start in range(0,len(a["issue"]),2048):
                        sl = slice(start,start+2048)
                        outputs = predict(self.src/prefix,bb,info,a["rows"][sl].reshape(-1,21),a["tables"],
                                          a["hidx"][sl],a["unit"][sl],None if a["retro"] is None else a["retro"][sl])
                        for dest,v in zip(chunks,outputs):
                            dest.append(v)
                    for d,group in zip(delay_list,chunks):
                        point = np.concatenate(group)
                        S.require(np.isfinite(point).all(),"Non-finite point prediction")
                        parent = self.parent(S.pack_name(farm,(bb,seed,info,d)))
                        with np.load(parent,allow_pickle=False) as z:
                            bank["residual"] = np.concatenate([z[f"{s}_residual"] for s in splits])
                            train = np.concatenate([z[f"{s}_quantiles"] for s in splits[1:]])
                            b3 = z["B3_point"]
                        # The Step 1 baseline uses the first issue of the evaluation segment.
                        # Verify that the same frozen bank reproduces its archived V2 quantiles.
                        with np.load(keys,allow_pickle=False) as z:
                            ref_unit, ref_issue = z["V2_turbine"], z["V2_issue"]
                        _, sample = np.unique(ref_unit,return_index=True)
                        with np.load(parent,allow_pickle=False) as z:
                            check, _ = L.marginal_quantiles(z["V2_point"][sample],ref_unit[sample],bank,ref_issue.min())
                            S.require(np.array_equal(check,z["V2_quantiles"][sample],equal_nan=True),
                                      "Step 1 old residual bank differs from archived V2")
                        current,_ = L.marginal_quantiles(point,a["unit"],bank,a["issue"].min())
                        finite = np.isfinite(train[...,0]) & np.isfinite(g.hist_truth) & (g.hist_available<=g.cutoff)
                        now_ok = np.isfinite(current[...,0])
                        k = L.key_hash(finite,now_ok)
                        if k not in masks:
                            masks[k] = g.domain(finite,now_ok)
                        good,enough = masks[k]
                        common &= good
                        support &= enough
                        emit(cache/f"{bb}_{seed}_{info}_d{d}.npz",point=point,b3=b3,train=train,current=current,finite=finite)
        return common,support

    def year(self, farm, year, workers):
        case = f"{farm}_{year}"
        directory = self.out/case
        directory.mkdir(parents=True,exist_ok=True)
        if (directory/"completed.json").exists():
            for name,sha in R.read(directory/"files.json").items():
                checked(self.out/name,sha)
            return
        a = self.annual(farm,year)
        print(case,"annual inputs bound",flush=True)
        cache = directory/"marginals"
        geo = self.field(farm,year,a)
        g = geo.field
        good,support = self.prepare_cells(farm,a,geo,cache)
        del a["rows"],a["tables"]
        issued = good & support
        arrays = dict(issue=g.schedule,units=g.units,roster=g.roster,capacity=g.count*g.unit_kw,truth=g.y,available=g.due)
        paths = []
        for arm,flags in (("old",dict(issued=issued,archive_complete=good,supported=support)),
                          ("new",dict(step2_issued=issued))):
            path = self.roots[arm]/case/farm/"requests.npz"
            emit(path,**arrays,**flags)
            paths.append(path)
        global CONTEXT
        CONTEXT = self,geo,cache,issued
        print(case,"points ready; replaying 30 cells",flush=True)
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork")) as pool:
            for names in pool.map(replay_cell,self.cells):
                paths.extend(names)
        packet = build(self.roots["new"],self.roots["old"],case,farm)
        path = directory/"paired.npz"
        emit(path,**packet)
        paths.extend([path,directory/"observed_keys.npz"])
        paths.extend(sorted(cache.glob("*.npz")))
        inventory = {str(p.relative_to(self.out)):R.file_sha(p) for p in sorted(paths)}
        R.write(directory/"files.json",inventory)
        R.write(directory/"completed.json",dict(status="COMPLETED",case=case,inputs=a["inputs"],keys=a["keys"],
                binding_max_abs=a["binding"],windows=len(a["issue"]),hours=len(g.schedule),
                announced=int((g.count>=2).sum())*4,archive_complete=int(good.sum()),old_issued=int(issued.sum()),
                scored=int(np.count_nonzero(packet["count"])),files_sha256=R.file_sha(directory/"files.json"),
                observed_keys_sha256=inventory[f"{case}/observed_keys.npz"],paired_sha256=inventory[f"{case}/paired.npz"]))
        print(case,"paired archive complete",flush=True)


def replay_cell(cell):
    run,geo,cache,issued = CONTEXT
    g = geo.field
    bb,seed,d = cell
    farm,case = g.farm,g.split
    history,points,paths = [],[],[]
    for info in ("LG","LUG"):
        tag = f"{bb}_{seed}_{info}_d{d}.npz"
        train,current,finite,b3,point = npread(cache/tag,"train","current","finite","b3","point")
        packet = S.replay(g,(bb,seed,info,d),run.old,train,current,finite,issued)
        path = run.roots["old"]/case/farm/run.old.tag()/tag
        emit(path,**packet)
        paths.append(path)
        history.append(b3)
        points.append(point)
    inputs = {"B3":np.stack(history,axis=-1).astype(float),case:np.stack(points,axis=-1).astype(float)}
    tag = f"{bb}_{seed}_d{d}"
    rel = run.freeze["fits"]["files"][f"{farm}/{tag}"]
    fit = R.read(checked(run.b/rel,run.freeze["fits"]["hashes"][rel]))
    bounds = np.full((len(g.schedule),4,len(B.ARMS),2,2),np.nan)
    bits = np.full(bounds.shape[:2],-1,np.int8)
    support = np.zeros(bounds.shape[:3],np.int32)
    feedback = []
    for h,model in enumerate(fit["models"]):
        distributions = []
        for j,arm in enumerate(B.ARMS):
            q = [B.curves(model[role],arm,inputs[s][:,h],geo.segment[s]["unit"],g.bits[s][d][:,h],g.unit_kw)
                 for s,role in (("B3","history"),(case,"deployment"))]
            values,regime,support[:,h,j],digest = B.scenarios(geo,h,d,*q)
            S.require(digest==fit["templates"][h][j],"Frozen B3 template mismatch")
            distributions.append(values)
            bits[:,h] = regime
        bounds[:,h],n = B.issue(g,h,np.stack(distributions,axis=1))
        feedback.append(n)
    path = run.roots["new"]/case/run.new.tag/farm/f"{tag}.npz"
    emit(path,bounds=bounds,bit=bits,support=support,feedback=np.array(feedback))
    return [*paths,path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6,choices=range(1,9))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.logs/"latency_voi_v1/step3/formal"
    out.mkdir(parents=True,exist_ok=True)
    with R.exclusive(out/"run.lock"):
        run = Run(args.logs,out)
        if (out/"completed.json").exists():
            checked(out/"results.json",R.read(out/"completed.json")["results_sha256"])
            print("Already complete")
            return
        for farm,years in YEARS.items():
            for year in years:
                run.year(farm,year,args.workers)
        if not (out/"results.json").exists():
            cmd = [sys.executable,"-B",str(HERE/"score_years.py"),"--packet-root",str(out)]
            for case in CASES:
                cmd.extend(["--case",case])
            report = json.loads(subprocess.check_output(cmd))
            R.write(out/"results.json",report)
        result = R.read(out/"results.json")
        R.write(out/"completed.json",dict(status="COMPLETED",utc=R.utc(),gate=result["gate"],cases=CASES,
                results_sha256=R.file_sha(out/"results.json"),launch_sha256=R.file_sha(out/"launch.json"),
                cases_sha256={c:R.file_sha(out/c/"completed.json") for c in CASES}))
        print("ALL_DONE",result["gate"],flush=True)


if __name__ == "__main__":
    main()
