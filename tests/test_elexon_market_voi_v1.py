from datetime import date
from pathlib import Path

import numpy as np
import pytest

from scripts import audit_elexon_market_voi as audit
from scripts import elexon_market_voi_lib as lib
from scripts import elexon_market_voi_prices as prices
from scripts import run_elexon_market_voi as runner
from scripts import elexon_market_voi_inputs as inputs


@pytest.mark.parametrize("day,count", [(date(2022,3,27),46),(date(2022,10,30),50),(date(2022,2,2),48)])
def test_dst_and_negative_single_price(day, count):
    first = int(prices.midnight(day).timestamp())
    r = dict(settlementDate=str(day), settlementPeriod=count, systemSellPrice=-12., systemBuyPrice=-12.)
    got = prices.records({"data":[r]}, "sp", day, first+100000, prices.protocol())
    assert got[first+(count-1)*1800] == {first+100000:-12.}
    with pytest.raises(ValueError, match="day/period"):
        prices.records({"data":[dict(r,settlementPeriod=count+1)]}, "sp", day, first, prices.protocol())
    with pytest.raises(ValueError, match="Single-price"):
        prices.records({"data":[dict(r,systemSellPrice=0.)]}, "sp", day, first, prices.protocol())


def test_mid_no_future_revisions_and_raw_receipt(tmp_path):
    day = date(2022,1,1)
    t = int(prices.midnight(day).timestamp())
    spec = prices.protocol()
    url = prices.urls(day,spec)["mid"]
    base = dict(settlementDate=str(day),settlementPeriod=1,startTime="2022-01-01T00:00Z",
                dataProvider="APXMIDP",price=-7.,volume=2.)
    data = dict(data=[base, dict(base,volume=0),dict(base,dataProvider="N2EXMIDP")])
    prices.write(tmp_path/str(day)/"mid.json",data)
    raw = (tmp_path/str(day)/"mid.json").read_bytes()
    prices.write(tmp_path/str(day)/"mid.receipt.json",dict(url=url, sha256=prices.digest(raw),fetched=t+7200,
                                                           protocol=prices.SHA))
    got = prices.get_day(tmp_path,"mid",day,url,spec,False)
    assert lib.vintage(got[t],t+7200) is None
    assert lib.vintage(got[t],t+7201) == -7.
    with pytest.raises(ValueError,match="Conflicting"):
        prices.records(dict(data=[base,dict(base,price=3.)]),"mid",day,t+7200,spec)
    prices.write(tmp_path/str(day)/"mid.json",{})
    with pytest.raises(ValueError,match="Changed cached"):
        prices.get_day(tmp_path,"mid",day,url,spec,False)


def test_maturity_history_and_decisions():
    spec = dict(history_days=28,minimum_periods=2)
    idx = np.array([4000,5000,5500])
    raw = {"sp":{0:{2000:0},1800:{3900:0}},"mid":{0:{2000:12,5000:-60},1800:{4000:-3}}}
    tau,n = lib.history(idx,raw,spec)
    assert n.tolist() == [1,2,2]
    np.testing.assert_allclose(tau,[np.nan,.8,0.],equal_nan=True)
    forecasts = np.broadcast_to([50.,10.,92.],(3,2,3))
    q = lib.bids(forecasts,tau)
    np.testing.assert_array_equal(q[:,0],q[:,1])
    np.testing.assert_allclose(q[:,2]/.0005,[50,92,10])


def test_gate_support_and_missing_prices():
    issue = np.array([0])
    price = {t:{99999:4.} for t in (0,1800,3600,5400,7200)}
    raw = dict(sp=price,mid=price)
    for h,expected in [(1,[]),(2,[5400]),(3,[7200])]:
        _,start,_,_,s = lib.events(issue,np.ones(1,bool),h,raw)
        assert start.tolist() == expected
        assert s["missing_price"] == int(h==3)


def test_signed_cash_and_fractional_tail():
    e = np.array([.1,.3,.2])
    p,sp = np.array([20.,30.,-5.]),np.array([-2.,60.,-20.])
    q = np.array([[.1,.3,.1,.3],[.3,.1,.3,.1],[.2,.3,.2,.3]])
    m=lib.measures(e,p,sp,q,np.ones((1,3)))[0]
    np.testing.assert_allclose(m,audit.statistics(e,p,sp,q),atol=1e-12)
    np.testing.assert_allclose(m[1,0]-m[0,0],sum((q[:,1]-q[:,0])*(p-sp))/sum(e))
    assert lib.summarize(np.arange(3),-e,p,sp,q,{})["status"]=="INSUFFICIENT"


@pytest.mark.parametrize("published_in_time", [True, False])
def test_archive_to_replay_and_independent_audit(tmp_path,monkeypatch,published_in_time):
    spec=prices.protocol()
    case="Kelmarsh_2022"
    spec.update(backbones=["LightGBM"],delays=[6],seeds=[1],minimum_periods=2)
    spec["bootstrap"].update(replicates=31,min_days=3,min_issues=4,day_block=2,issue_block=3)
    n=85
    t=np.arange(n,dtype=np.int64)*3600+1640995200
    valid=np.ones((n,4),bool)
    valid[5]=False
    spec["cases"][case][2]=int(valid.sum())
    root=tmp_path/"latency_voi_v1/step3/formal"
    farm="Kelmarsh"
    files={}
    def npz(name,**values):
        path=root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,**values)
        files[name]=inputs.R.file_sha(path)
    prefix=f"issued_new/{case}"
    truth=np.broadcast_to(np.arange(n)[:,None]/10+7,(n,4))
    npz(f"{prefix}/{farm}/requests.npz",issue=t*10**9,truth=truth,units=[1,2],
        capacity=np.full(n,20),roster=np.ones((n,2),bool))
    npz(f"{case}/paired.npz",issue=t*10**9,count=valid.astype(int)*15)
    npz(f"{case}/observed_keys.npz",issue=np.repeat(t*10**9,2),unit=np.tile([1,2],n))
    for k,info in enumerate(("LG","LUG")):
        npz(f"{case}/marginals/LightGBM_1_{info}_d6.npz",point=np.full((2*n,4),5.+k))
    bounds=np.zeros((n,4,4,2,2))
    bounds[:,:,1,1]=[1,8]
    bounds[:,:,2,1]=[2,16]
    npz(f"{prefix}/m30-l30/{farm}/LightGBM_1_d6.npz",bounds=bounds)
    prices.write(root/case/"files.json",files)
    prices.write(root/case/"completed.json",dict(files_sha256=inputs.R.file_sha(root/case/"files.json")))
    prices.write(root/"completed.json",dict(cases_sha256={case:inputs.R.file_sha(root/case/"completed.json")}))
    spec["anchors"]["step3"]=inputs.R.file_sha(root/"completed.json")
    raw={"sp":{},"mid":{}}
    for base in t:
        for ix in range(9):
            start=int(base+1800*ix)
            raw["sp"][start]={start+1900:float(ix-4)}
            publication = start+1900 if published_in_time else int(t[-1]+86400)
            raw["mid"][start]={publication:1.5}
    monkeypatch.setattr(prices,"cached",lambda *args:(raw,{}))
    out=tmp_path/"results"
    stamp=runner.run(tmp_path,tmp_path/"cache",out,case,spec)
    assert stamp["status"]=="COMPLETED"
    assert runner.run(tmp_path,tmp_path/"cache",out,case,spec)==stamp
    assert audit.audit(out/case,spec)["verified_panels"]==3
    result=prices.read(out/case/"results.json")["horizons"]["3"]["groups"]["LightGBM_d6_h3"]["all"]
    assert (result["net_verdict"][1]=="NOT_IDENTIFIABLE") == (not published_in_time)
    assert result["days7"]["draws"] and result["issues8"]["draws"]
    path=out/case/"LightGBM_d6_h3.npz"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        audit.audit(out/case,spec)


def test_real_archive_anchors_and_development_name():
    spec=prices.protocol()
    root=Path(__file__).resolve().parents[1]/"output/latency_voi_v1"
    for key,sha in spec["anchors"].items():
        inputs.checked(root/key/"formal","completed.json" if key=="step3" else "registry.json",sha)
    assert sum(row[2] for row in spec["cases"].values())==100688
