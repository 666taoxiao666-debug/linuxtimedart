"""Replay frozen GB price-taking bids. Each case is a separate resumable unit."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import elexon_market_voi_lib as L
from scripts import elexon_market_voi_prices as P
from scripts.elexon_market_voi_inputs import Archive
from scripts import run_latency_voi_step2 as R


def replay(archive, prices, out, spec):
    clock = archive.issue // 10**9
    tau, count = L.history(clock, prices, spec)
    reports = {}
    files = {}
    for h in range(1, 5):
        i, start, mid, sp, support = L.events(clock, archive.valid[:, h-1], h, prices)
        reports[str(h)] = dict(support=support, groups={})
        if not len(i):
            continue
        reports[str(h)]["support"].update(price_history_ready=int(np.isfinite(tau[i]).sum()),
                                          fallback=int(np.isnan(tau[i]).sum()))
    for bb in spec["backbones"]:
        for delay in spec["delays"]:
            q = archive.forecasts(bb, delay, spec["seeds"])
            for h in range(2, 5):
                i, start, mid, sp, _ = L.events(clock, archive.valid[:, h-1], h, prices)
                if not len(i):
                    continue
                e = archive.truth[i, h-1] * .0005
                offered = L.bids(q[i, h-1], tau[i])
                name = f"{bb}_d{delay}_h{h}"
                p = out / (name + ".npz")
                tmp = p.with_suffix(".partial")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, issue=clock[i], start=start, energy=e, cap=archive.cap[i],
                                        p=mid, sp=sp, q=offered, nominal=tau[i], history_count=count[i],
                                        issued=q[i, h-1])
                tmp.replace(p)
                files[p.name] = R.file_sha(p)
                row = {}
                for label, mask in (("all", np.ones(len(i), bool)), ("shortage", sp > mid)):
                    val = L.summarize(clock[i][mask], e[mask], mid[mask], sp[mask], offered[mask], spec["bootstrap"])
                    history_ready = int(np.isfinite(tau[i][mask]).sum())
                    val["price_history_ready"] = history_ready
                    val["fallback"] = int(mask.sum()) - history_ready
                    if "net_verdict" in val and history_ready == 0:
                        val["net_verdict"][1] = "NOT_IDENTIFIABLE"
                    row[label] = val
                reports[str(h)]["groups"][name] = row
    return reports, files


def run(logs, cache, out, case, spec):
    from scripts import elexon_market_voi_inputs as inputs
    code = {Path(m).name: P.digest(Path(m).read_bytes().replace(b"\r\n", b"\n")) for m in
            (__file__, P.__file__, L.__file__, inputs.__file__)}
    dest = out / case
    dest.mkdir(parents=True, exist_ok=True)
    with R.exclusive(dest / "run.lock"):
        if (dest / "completed.json").exists():
            stamp = P.read(dest / "completed.json")
            if stamp["code"] != code or stamp["protocol"] != P.SHA:
                raise ValueError("Completed run identity differs")
            for name, sha in stamp["files"].items():
                inputs.checked(dest, name, sha)
            return stamp
        prices, refs = P.cached(cache, spec, case)
        archive = Archive(logs, case, spec)
        reports, files = replay(archive, prices, dest, spec)
        P.write(dest / "results.json", dict(case=case, horizons=reports, arms=spec["arms"],
                metrics=["net_GBP_per_MWh", "IC_GBP_per_MWh", "IC_CVaR95_GBP"],
                contrasts=["station_net_gain", "station_IC_reduction", "station_tail_IC_reduction"]))
        P.write(dest / "inputs.json", dict(prices=refs, forecasts=archive.refs))
        files.update({name:R.file_sha(dest / name) for name in ("results.json", "inputs.json")})
        done = dict(case=case, status="COMPLETED" if reports["3"]["support"]["priced"] else "NO_MATCHED_PRICES",
                    protocol=P.SHA, code=code, files=files, source_keys=int(archive.valid.sum()))
        P.write(dest / "completed.json", done)
        return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("logs", "cache", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    spec = P.protocol()
    parser.add_argument("--case", choices=spec["cases"])
    args = parser.parse_args()
    for case in ([args.case] if args.case else spec["cases"]):
        print(case, run(args.logs, args.cache, args.out, case, spec)["status"], flush=True)
