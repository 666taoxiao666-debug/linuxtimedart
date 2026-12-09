"""Download immutable daily BMRS replies and bind the exact price vintages used in replay."""
import argparse
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/elexon_market_voi_v1_protocol.json"
SHA = "f7588bd8012d478589f1b1c745057eac23e86ec848c0eeafbc3c28218c1a1305"
UTC = timezone.utc
GB = ZoneInfo("Europe/London")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def protocol():
    data = PROTOCOL.read_bytes().replace(b"\r\n", b"\n")
    if digest(data) != SHA:
        raise ValueError("Changed market protocol")
    return json.loads(data)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def write(path, data):
    save(path, (json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n").encode())


def stamp(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Missing time zone")
    return int(t.timestamp())


def midnight(day):
    return datetime.combine(day, time(), GB).astimezone(UTC)


def urls(day, spec):
    a, b = midnight(day), midnight(day + timedelta(days=1))
    url = spec["api"] + "/"
    params = {"from": a.isoformat(), "to": (b - timedelta(seconds=1)).isoformat(),
              "dataProviders": spec["provider"], "format": "json"}
    return {"sp": url + spec["sp"].format(date=day.isoformat()) + "?format=json",
            "mid": url + spec["mid"] + "?" + urlencode(params)}


def allowed_days(spec, case=None):
    days = set()
    for start, stop, _ in ([spec["cases"][case]] if case else spec["cases"].values()):
        day = date.fromisoformat(start) - timedelta(days=spec["history_days"])
        last = (datetime.fromisoformat(stop).replace(tzinfo=UTC) - timedelta(seconds=1)).astimezone(GB).date()
        while day <= last:
            days.add(day)
            day += timedelta(days=1)
    return sorted(days)


def records(data, kind, day, fetched, spec):
    out = {}
    midnight_s = int(midnight(day).timestamp())
    periods = int((midnight(day + timedelta(days=1)) - midnight(day)).total_seconds() / 1800)
    if not isinstance(data.get("data"), list):
        raise ValueError("Invalid Elexon response envelope")
    for row in data["data"]:
        if kind == "mid" and row["dataProvider"] != spec["provider"]:
            continue
        period = row["settlementPeriod"]
        if row["settlementDate"] != day.isoformat() or not 1 <= period <= periods:
            raise ValueError("Settlement day/period mismatch")
        start = midnight_s + (period - 1) * 1800
        if "startTime" in row and stamp(row["startTime"]) != start:
            raise ValueError("Settlement clock mismatch")
        if kind == "mid":
            volume = row["volume"]
            if volume is None or volume == 0:
                continue
            if not math.isfinite(volume) or volume < 0:
                raise ValueError("Invalid MID volume")
            price = row["price"]
        else:
            price = row["systemSellPrice"]
            if price != row["systemBuyPrice"]:
                raise ValueError("Single-price assumption violated")
        if price is None:
            continue
        if not math.isfinite(price):
            raise ValueError("Nonfinite price")
        pub = stamp(row["publishTime"]) if row.get("publishTime") else fetched
        if pub > fetched:
            raise ValueError("Price timestamp after retrieval")
        versions = out.setdefault(start, {})
        if pub in versions and versions[pub] != price:
            raise ValueError("Conflicting price vintage")
        versions[pub] = float(price)
    return out


def get_day(root, kind, day, url, spec, fetch):
    folder = root / day.isoformat()
    raw, meta = folder / (kind + ".json"), folder / (kind + ".receipt.json")
    if not meta.exists():
        if not fetch:
            raise FileNotFoundError(meta)
        req = Request(url, headers={"Accept": "application/json", "User-Agent": "WindFarm-Market-VoI/1.0"})
        with urlopen(req, timeout=45) as reply:
            data = reply.read()
        fetched = int(datetime.now(UTC).timestamp())
        records(json.loads(data), kind, day, fetched, spec)
        save(raw, data)
        write(meta, dict(url=url, fetched=fetched, sha256=digest(data), protocol=SHA))
    receipt = read(meta)
    data = raw.read_bytes()
    if receipt["url"] != url or receipt["protocol"] != SHA or digest(data) != receipt["sha256"]:
        raise ValueError(f"Changed cached price: {meta}")
    return records(json.loads(data), kind, day, receipt["fetched"], spec)


def cached(root, spec, case=None, fetch=False):
    from concurrent.futures import ThreadPoolExecutor
    from urllib.error import HTTPError, URLError
    import time as timer
    from scripts.run_latency_voi_step2 import exclusive
    prices = {"sp": {}, "mid": {}}
    refs = {}
    root.mkdir(parents=True, exist_ok=True)
    def one(job):
        day, kind, url = job
        for attempt in range(3):
            try:
                rows = get_day(root, kind, day, url, spec, fetch)
                return day, kind, rows
            except (URLError, TimeoutError, ConnectionError) as exc:
                if attempt == 2 or (isinstance(exc, HTTPError) and exc.code not in (429,500,502,503,504)):
                    raise
                timer.sleep(2 ** attempt)
    jobs = [(day, kind, url) for day in allowed_days(spec, case) for kind, url in urls(day, spec).items()]
    with exclusive(root / "cache.lock"), ThreadPoolExecutor(max_workers=6 if fetch else 1) as pool:
        # Limit in-flight requests so a hard API error does not enqueue later days.
        for offset in range(0, len(jobs), 12):
            for day, kind, rows in pool.map(one, jobs[offset:offset + 12]):
                prices[kind].update(rows)
                name = f"{day}/{kind}.receipt.json"
                refs[name] = digest((root / name).read_bytes())
    return prices, refs


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--case", choices=protocol()["cases"])
    args = parser.parse_args()
    result, receipts = cached(args.cache, protocol(), args.case, fetch=True)
    print({k: len(v) for k, v in result.items()}, len(receipts), "daily receipts")
