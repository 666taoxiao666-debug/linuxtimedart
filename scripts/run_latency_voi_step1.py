"""latency-voi-v1 Step 1: LightGBM and TSMixer x three seeds x five GFS release delays on the three development farms,
train-tail early stopping, nominal/mix/route/truncation replays and expanding-fold OOF margins for Step 2.

Author: Claude (2026-12-03).  Plan: docs/STAGE_PLAN.md (Step 1, commit 7755cc4).  Protocol pinned below; its SHA256
is also passed on the command line and compared before any input is read.  Pure logic: latency_voi_step1_lib.py.

Stages (反重力 runs them; outputs under <logs>/latency_voi_v1/step1/<run>/):
  smoke : --mode smoke --backbone all                     (seed 2024, d6/d15, small chronological subsets, then report)
  fit   : --mode formal --backbone LightGBM --threads 8   (CPU)   and   --mode formal --backbone TSMixer --device cuda
  report: --mode formal --stage report                    (after both backbones completed every shard)
Shards are atomic (predictions/<...>/shard.json written last) and reused on --resume only if protocol, code and input
identities match.  The first formal shard projects the backbone's wall time; over budget -> over_budget.json, stop.
Only explicitly constructed development names are opened (lib.exact_path); no loader of earlier stages that also
reads test packs is imported; the point archives are opened lazily and only eligible cycle members are read.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step1_lib as L  # noqa: E402
from scripts import run_step0_coerror as s0  # noqa: E402  (pure numpy, frozen Step 0 decomposition)

PROTOCOL = ROOT / 'configs/latency_voi_step1_protocol.json'
PROTOCOL_SHA256 = '73d569303757aeef58a53edce110223f48702ddc080c8befcea941a7eb546f07'
LIB = ROOT / 'scripts/latency_voi_step1_lib.py'
FARMS = ('Kelmarsh', 'Penmanshiel', 'HoT')
G1_FARMS = ('Kelmarsh', 'Penmanshiel')
BACKBONES = ('LightGBM', 'TSMixer')
SPLITS = ('V1', 'V2')
CUTOFF = '2024-01-01T00'
G1_BASE = 'G1/g1c_27312d7_r2/prepared'
HOT_BASE = 'G2/hot_dev_f58f2ce_r5/prepared'
HOT_STATS = 'G2/g2b_4471499_shared_r1/formal/fit_statistics.json'
G1_NAMES = ('prepared.json', 'train.npz', 'val.npz', 'points_0.npz', 'points_1.npz')
HOT_NAMES = ('completed.json', 'scada_rows.npz', 'upstream_hourly.npz', 'nwp_hourly.npz',
             'construction_boundaries.json', 'points_0.npz', 'points_1.npz')
ALLOWED = ({f'{G1_BASE}/{f}/{n}' for f in G1_FARMS for n in G1_NAMES}
           | {f'{HOT_BASE}/{n}' for n in HOT_NAMES} | {HOT_STATS})
LOCAL_REFS = ({f'output/g1/preparation_78/prepared/{f}/prepared.json' for f in G1_FARMS}
              | {f'output/x2/x2_0f24875/a/A/{f}_cohorts.json' for f in FARMS}
              | {'output/g2/hot_dev/results82/completed.json', 'configs/i0_protocol.json',
                 'configs/g1_protocol.json', 'configs/g2b_protocol.json'})
X50_BASE = list(range(20)) + [49]
SMOKE = dict(seeds=(2024,), delays=(6, 15), train_issues=720, eval_issues=200,
             lgb_estimators=60, lgb_rounds=20, max_epochs=2)


# ----------------------------------------------------------------------------- settings / identity
def settings(P, mode):
    if mode == 'smoke':
        return dict(SMOKE, mode='smoke')
    return dict(mode='formal', seeds=tuple(P['axes']['seeds']), delays=tuple(P['axes']['delays_h']))


def families(delays):
    """18 full-window families per farm x backbone x seed (formal): 10 matched, L0/LU, 2 mix, 4 truncation."""
    out = []
    for d in delays:
        for info in ('LG', 'LUG'):
            evals = [f'd{e}' for e in delays] if d == 6 else [f'd{d}']
            out.append(dict(name=f'{info}_d{d}', info=info, train=f'd{d}', evals=evals))
    for info in ('L0', 'LU'):
        out.append(dict(name=info, info=info, train='d6', evals=['d6']))   # GFS channels masked / not selected
    for info in ('LG', 'LUG'):
        out.append(dict(name=f'{info}_mix', info=info, train='mix', evals=[f'd{e}' for e in delays]))
    for state in L.STATES:
        for info in ('LG', 'LUG'):
            out.append(dict(name=f'{info}_{state}', info=info, train=state, evals=[state]))
    return out


def shard_plan(S, farms):
    plan = []
    for farm in farms:
        for seed in S['seeds']:
            for fam in families(S['delays']):
                plan.append(dict(farm=farm, seed=seed, kind='full', fold=None, **fam))
            for info in ('LG', 'LUG'):
                for k in (1, 2, 3):
                    plan.append(dict(farm=farm, seed=seed, kind='oof', fold=k, name=f'{info}_mix', info=info,
                                     train='mix', evals=[f'd{e}' for e in S['delays']]))
    return plan


def shard_rel(backbone, item):
    base = f"{item['farm']}/{backbone}/{item['seed']}/{item['name']}"
    if item['kind'] == 'oof':
        return f"train_oof/{base}/B{item['fold']}", f"fits/{base}_B{item['fold']}"
    return f'predictions/{base}', f'fits/{base}'


def git_identity():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit, bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return None, True


def code_identity():
    return dict(script_sha256=L.file_sha(__file__), lib_sha256=L.file_sha(LIB),
                step0_sha256=L.file_sha(ROOT / 'scripts/run_step0_coerror.py'), protocol_sha256=PROTOCOL_SHA256)


# ----------------------------------------------------------------------------- inputs
def local_json(rel, expected):
    return L.pinned_json(L.exact_path(ROOT, rel, LOCAL_REFS), expected)


class PointReader:
    """Lazy npz members, later archive wins (run_x5.farm_caches update order); only requested cycles are read."""

    def __init__(self, paths):
        self.files = [np.load(p, allow_pickle=False) for p in paths]
        self.names = [set(f.files) for f in self.files]
        self.cache, self.read, self.duplicates = {}, 0, 0

    def __call__(self, cycle_hour):
        key = L.cycle_key(cycle_hour)
        if key in self.cache:
            return self.cache[key]
        hits = [f for f, names in zip(self.files, self.names) if key in names]
        values = None
        if hits:
            self.read += 1
            self.duplicates += len(hits) > 1
            values = hits[-1][key]
            if values.ndim != 2 or values.shape[0] != 6:
                raise ValueError(f'Point archive member {key} malformed')
        self.cache[key] = values
        return values

    def close(self):
        for f in self.files:
            f.close()


def checked_cohort(farm, P, packs, train_count):
    cohorts = local_json(f'output/x2/x2_0f24875/a/A/{farm}_cohorts.json',
                         local_json('configs/i0_protocol.json',
                                    P['pins']['protocol_files']['configs/i0_protocol.json'])
                         ['references']['x2_cohorts']['sha256'][farm])
    got = {s: L.key_bytes(packs[s]['issue'], packs[s]['turbines'], packs[s]['truth']) for s in SPLITS}
    if got != {s: cohorts['keys'][s] for s in SPLITS}:
        raise ValueError(f'{farm}: V1/V2 keys differ from the X2 cohorts')
    if train_count != cohorts['train'] or train_count != P['farms'][farm]['train_rows']:
        raise ValueError(f'{farm}: train count {train_count} differs from X2/protocol')
    return dict(train=train_count, keys=got, counts=cohorts['counts'])


def window_axes(issue, axis0):
    h = np.asarray(issue, np.int64) // L.HOUR
    return (h[:, None] - 23 + np.arange(24)) - axis0


def load_g1(logs, farm, P, i0, inputs):
    names = {n: f'{G1_BASE}/{farm}/{n}' for n in G1_NAMES}
    ref = local_json(f'output/g1/preparation_78/prepared/{farm}/prepared.json', i0['scaler'][farm]['sha256'])
    meta = json.loads(L.exact_path(logs, names['prepared.json'], ALLOWED).read_bytes())
    if meta != ref:
        raise ValueError(f'{farm}: server preparation metadata differs from the pinned copy')
    inputs[names['prepared.json']] = L.text_sha(L.exact_path(logs, names['prepared.json'], ALLOWED).read_bytes())
    packs = {}
    for split in ('train', 'val'):
        path = L.exact_path(logs, names[f'{split}.npz'], ALLOWED)
        inputs[names[f'{split}.npz']] = L.verified(path, meta['artifacts'][f'{split}.npz']) and \
            meta['artifacts'][f'{split}.npz']
        with np.load(path, allow_pickle=False) as z:
            packs[split] = {k: z[k] for k in ('x50', 'truth', 'issue', 'turbines', 'times')}
    edges = P['farms'][farm]['utc_edges']
    m1, m2 = L.split_masks(packs['val']['times'], edges[1:3], edges[2:4])
    val = packs.pop('val')
    for name, m in (('V1', m1), ('V2', m2)):
        packs[name] = {k: v[m] for k, v in val.items()}
    cohort = checked_cohort(farm, P, packs, len(packs['train']['truth']))
    scaler = meta['scaler']
    rows, splits, start = [], {}, 0
    for split in ('train', 'V1', 'V2'):
        p = packs[split]
        L.check_keys(p['issue'], p['times'])
        n = len(p['truth'])
        rows.append(L.decode_rows(p['x50'][:, :, X50_BASE].reshape(n * 24, 21), scaler['mean'], scaler['scale']))
        splits[split] = dict(idx=start + np.arange(n * 24).reshape(n, 24), issue=p['issue'].astype(np.int64),
                             turbines=p['turbines'], times=p['times'].astype(np.int64),
                             truth=p['truth'].astype(np.float32), retrofit=None, frozen_gfs=p['x50'][:, :, 20:49])
        start += n * 24
    issue_all = np.concatenate([s['issue'] for s in splits.values()])
    axis0 = int(issue_all.min() // L.HOUR) - 23
    hours = np.arange(axis0, int(issue_all.max() // L.HOUR) + 1).astype('datetime64[h]')
    for s in splits.values():
        s['hidx'] = window_axes(s['issue'], axis0)
    points = []
    for k in (0, 1):
        rel = names[f'points_{k}.npz']
        key = [p for p in meta['inputs'] if p.endswith('/' + rel)]
        if len(key) != 1:
            raise ValueError(f'{farm}: point archive identity not unique')
        path = L.exact_path(logs, rel, ALLOWED)
        L.verified(path, meta['inputs'][key[0]])
        inputs[rel] = meta['inputs'][key[0]]
        points.append(path)
    frozen = dict(nwp_mean=float(meta['nwp_mean']), nwp_scale=float(meta['nwp_scale']))
    return dict(farm=farm, hot=False, rows=np.concatenate(rows), hours=hours, splits=splits, points=points,
                frozen=frozen, cohort=cohort, units=np.unique(np.concatenate([s['turbines'] for s in splits.values()])))


def load_hot(logs, P, i0, inputs):
    from scripts import prepare_hot_dev as hot
    from data_provider.kelmarsh_multiyear import valid_window_starts
    import pandas as pd
    stats_path = L.exact_path(logs, HOT_STATS, ALLOWED)
    stats = L.pinned_json(stats_path, i0['scaler']['HoT']['sha256'])
    inputs[HOT_STATS] = i0['scaler']['HoT']['sha256']
    done_path = L.exact_path(logs, f'{HOT_BASE}/completed.json', ALLOWED)
    done = L.pinned_json(done_path, stats['preparation_sha256'])
    local = json.loads(L.exact_path(ROOT, 'output/g2/hot_dev/results82/completed.json', LOCAL_REFS).read_bytes())
    if done != local or done.get('status') != 'COMPLETED':
        raise ValueError('HoT development preparation differs from the archived completion record')
    inputs[f'{HOT_BASE}/completed.json'] = stats['preparation_sha256']
    arrays = {}
    for name in ('scada_rows.npz', 'upstream_hourly.npz', 'nwp_hourly.npz', 'construction_boundaries.json'):
        rel = f'{HOT_BASE}/{name}'
        path = L.verified(L.exact_path(logs, rel, ALLOWED), done['artifacts'][name])
        inputs[rel] = done['artifacts'][name]
        if name.endswith('.npz'):
            with np.load(path, allow_pickle=False) as z:
                arrays[name] = {k: z[k] for k in z.files}
        else:
            arrays[name] = json.loads(path.read_bytes())
    rows_npz, up, nwp = arrays['scada_rows.npz'], arrays['upstream_hourly.npz']['raw'], arrays['nwp_hourly.npz']
    raw, units = rows_npz['raw'], rows_npz['units']
    hours = rows_npz['hours'].astype('datetime64[ns]')
    if np.any(hours >= np.datetime64('2024-01-01')) or np.any(np.diff(hours) != np.timedelta64(1, 'h')):
        raise ValueError('HoT hourly axis is not the contiguous development axis')
    works = L.reconstruct_works(arrays['construction_boundaries.json'], hot.boundary_examples)
    if sorted(works) != sorted(units.tolist()):
        raise ValueError('Construction records do not cover the registered units')
    U, H = len(units), len(hours)
    edges = P['farms']['HoT']['utc_edges']
    if stats['bounds'] != {'train': edges[0:2], 'val': [edges[1], edges[3]]} or stats.get('case') != 'A':
        raise ValueError('HoT fit statistics are not the G2b case A development bounds')
    if not np.array_equal(arrays['upstream_hourly.npz']['hours'].astype('datetime64[ns]'), hours) or \
            raw.shape != (U * H, 9) or up.shape != (H, 11) or len(stats['mean']) != 21:
        raise ValueError('HoT SCADA/upstream axes do not align')
    times = np.tile(hours, U)
    turbine = np.repeat(np.arange(U), H)
    flag = ~np.isfinite(up).all(1)          # train_g2b.common_packs: per-column gaps, row bit = any gap
    rows = np.column_stack([raw[:, :-1], np.tile(up, (U, 1)), np.tile(flag, U), raw[:, -1]]).astype(np.float32)
    starts, _ = valid_window_starts(raw, times, turbine, 24, 4, 3)
    issue_ts = pd.DatetimeIndex(times[starts + 23]).tz_localize('UTC')
    excluded = np.zeros(len(starts), bool)
    retrofit = np.zeros(len(starts), np.float32)
    for i, unit in enumerate(units):
        take = turbine[starts] == i
        excluded[take], retrofit[take] = hot.window_works(issue_ts[take], *works[unit])
    idx = starts[:, None] + np.arange(24)
    targets = starts[:, None] + np.arange(24, 28)
    hidx = idx % H
    issue = times[starts + 23].astype(np.int64)
    common = ~excluded & (hidx >= 3).all(1)
    common &= L.available_cycle_ns(issue) + 18 * L.HOUR < np.datetime64(CUTOFF, 'ns').astype(np.int64)
    packs = {}
    for split in ('train', 'val'):                       # never a third split (case_bounds has only these two)
        keep = common & L.period(times[targets], stats['bounds'][split]).all(1)
        packs[split] = dict(idx=idx[keep], hidx=hidx[keep], issue=issue[keep], turbines=turbine[starts[keep]],
                            times=times[targets[keep]].astype(np.int64), truth=raw[targets[keep], -1].astype(np.float32),
                            retrofit=retrofit[keep])
        if not np.isfinite(packs[split]['truth']).all():   # history finiteness: valid_window_starts
            raise ValueError('Nonfinite HoT labels')
    m1, m2 = L.split_masks(packs['val']['times'], edges[1:3], edges[2:4])
    val = packs.pop('val')
    for name, m in (('V1', m1), ('V2', m2)):
        packs[name] = {k: v[m] for k, v in val.items()}
    cohort = checked_cohort('HoT', P, packs, len(packs['train']['truth']))
    frozen_tables = dict(hist=nwp['historical'][:, 0].astype(float), current=nwp['current'][:, :, 0].astype(float),
                         masks=nwp['masks'][:, :, 0].astype(np.float32), age=nwp['age'].astype(float),
                         ok=nwp['cycle_ok'].astype(float))
    if len(frozen_tables['hist']) != H:
        raise ValueError('Frozen HoT GFS table does not align with the hourly axis')
    points = []
    for k in (0, 1):
        rel = f'{HOT_BASE}/points_{k}.npz'
        path = L.verified(L.exact_path(logs, rel, ALLOWED), done['artifacts'][f'points_{k}.npz'])
        inputs[rel] = done['artifacts'][f'points_{k}.npz']
        points.append(path)
    for s in packs.values():
        L.check_keys(s['issue'], s['times'])
        s['truth'] = s['truth'].astype(np.float32)
    frozen = dict(nwp_mean=float(stats['nwp_mean']), nwp_scale=float(stats['nwp_scale']), tables=frozen_tables)
    return dict(farm='HoT', hot=True, rows=rows, hours=hours.astype('datetime64[h]'), splits=packs, points=points,
                frozen=frozen, cohort=cohort, units=np.arange(U), unit_names=units.tolist(),
                works={u: [str(a), str(b)] for u, (a, b) in works.items()})


def subset(s, keep):
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(keep) else v) for k, v in s.items()}


def attach_gfs(F, reader, delays):
    """Delayed physical hourly tables for every delay (plus d6/d15 for the states) and the two truncation states."""
    last_issue = max(int(s['issue'].max()) for s in F['splits'].values())
    delays = sorted(set(delays) | {6, 15})
    tables = {f'd{d}': L.delayed_tables(F['hours'], reader, d, CUTOFF, np.datetime64(last_issue, 'ns'))
              for d in delays}
    tables['S_D'] = L.match_tables(tables['d6'], tables['d15'])
    tables['S_Cc'] = L.match_tables(tables['d15'], tables['d6'])
    F['variants'] = [f'd{d}' for d in delays] + list(L.STATES)
    F['tables'] = [tables[v] for v in F['variants']]
    F['vix'] = {v: i for i, v in enumerate(F['variants'])}
    return F


def bind_d6(F, chunk=20000):
    """d6@6 against the frozen 24x50 packs (G1: stored x50[...,20:49]; HoT: frozen nwp_hourly through nwp_input),
    before any subsetting or prefix re-scaling: masks/age/cycle flag exact, values atol 1e-5."""
    m, sc = F['frozen']['nwp_mean'], F['frozen']['nwp_scale']
    hist, const = L.standardize_tables([F['tables'][F['vix']['d6']]], m, sc)
    if F['hot']:
        fh, fc = L.standardize_tables([F['frozen'].pop('tables')], m, sc)
    binding = {}
    for split, s in F['splits'].items():
        worst = 0.0
        for lo in range(0, len(s['issue']), chunk):
            sl = slice(lo, lo + chunk)
            zero = np.zeros(len(s['issue'][sl]), int)
            rebuilt = L.assemble_gfs(hist, const, s['hidx'][sl], zero)
            frozen = L.assemble_gfs(fh, fc, s['hidx'][sl], zero) if F['hot'] else s['frozen_gfs'][sl]
            worst = max(worst, L.binding_check(frozen, rebuilt))
        binding[split] = dict(windows=int(len(s['issue'])), max_abs_diff=worst)
        s.pop('frozen_gfs', None)
    F['binding'] = binding
    return F


def finish(F, S):
    """Smoke subsets (after every identity/binding check), immutable mix table, train tail and expanding folds."""
    if S['mode'] == 'smoke':
        tr = F['splits']['train']
        last = np.unique(tr['issue'])[-S['train_issues']:]
        F['splits']['train'] = subset(tr, np.isin(tr['issue'], last))
        for split in SPLITS:
            v = F['splits'][split]
            F['splits'][split] = subset(v, np.isin(v['issue'], np.unique(v['issue'])[:S['eval_issues']]))
    tr = F['splits']['train']
    F['mix_issue'], F['mix_delay'] = L.mix_table(tr['issue'], S['delays'], 2024)
    F['train_split'] = L.train_split(tr['issue'], tr['times'], int(F['splits']['V1']['issue'].min()))
    F['block'], F['folds'] = L.oof_folds(tr['issue'], tr['times'])
    return F


def prepare_farm(logs, farm, P, S, i0):
    inputs = {}
    F = load_g1(logs, farm, P, i0, inputs) if farm in G1_FARMS else load_hot(logs, P, i0, inputs)
    F['inputs'] = inputs
    F['rated'] = (local_json('configs/g2b_protocol.json', P['pins']['protocol_files']['configs/g2b_protocol.json'])
                  ['rated_kw'] if F['hot'] else
                  local_json('configs/g1_protocol.json', P['pins']['protocol_files']['configs/g1_protocol.json'])
                  ['rated_kw'][farm])
    reader = PointReader(F['points'])
    try:
        attach_gfs(F, reader, S['delays'])
    finally:
        reader.close()
    F['reads'] = dict(cycles_read=reader.read, duplicate_members=reader.duplicates)
    bind_d6(F)
    return finish(F, S)


def run_files(out, F, S):
    """Deterministic run-level records (write once, verify on resume)."""
    farm = F['farm']
    tr = F['splits']['train']
    L.write_once_json(out / 'inputs' / f'{farm}.json', dict(inputs=F['inputs'], binding=F['binding'],
                      reads=F['reads'], works=F.get('works')))
    L.write_once_json(out / 'cohorts' / f'{farm}.json', dict(F['cohort'], used={
        s: dict(windows=int(len(v['issue'])), issues=int(len(np.unique(v['issue']))),
                key_sha256=L.key_hash(v['issue'], v['turbines'])) for s, v in F['splits'].items()}))
    path = out / 'mix_assignment' / f'{farm}.npz'
    if not path.exists():
        tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
        np.savez(tmp, issue=F['mix_issue'], delay=F['mix_delay'])
        os.replace(tmp, path)
    with np.load(path) as z:
        if not (np.array_equal(z['issue'], F['mix_issue']) and np.array_equal(z['delay'], F['mix_delay'])):
            raise ValueError('Immutable mix assignment differs on resume')
    folds = dict(n_issues=int(len(np.unique(tr['issue']))), train_tail_start=F['train_split']['tail_start'],
                 train_fit=int(F['train_split']['fit'].sum()), train_tail=int(F['train_split']['tail'].sum()),
                 train_purged=F['train_split']['purged'],
                 folds=[{k: (int(v.sum()) if isinstance(v, np.ndarray) else v) for k, v in f.items()}
                        for f in F['folds']],
                 mix_counts={str(d): int((F['mix_delay'] == d).sum()) for d in S['delays']})
    L.write_once_json(out / 'folds' / f'{farm}.json', folds)
    return L.sha(json.dumps([F['inputs'], F['cohort'], folds], sort_keys=True).encode())


# ----------------------------------------------------------------------------- fit sets
def train_vid(F, s, spec):
    if spec == 'mix':
        delay = L.lookup_delay(s['issue'], F['mix_issue'], F['mix_delay'])
        lut = {int(d): F['vix'][f'd{int(d)}'] for d in np.unique(delay)}
        return np.array([lut[int(d)] for d in delay], int)
    return np.full(len(s['issue']), F['vix'][spec], int)


def take(s, mask, vid):
    out = subset(s, mask)
    out['vid'] = vid[mask] if len(vid) == len(mask) else vid
    return out


def fit_sets(F, item):
    tr = F['splits']['train']
    vid = train_vid(F, tr, item['train'])
    if item['kind'] == 'oof':
        f = F['folds'][item['fold'] - 1]
        fit, tail = take(tr, f['fit'], vid), take(tr, f['tail'], vid)
        evals = [(f"B{item['fold']}@{tag}", take(tr, f['holdout'], np.full(len(vid), F['vix'][tag], int)))
                 for tag in item['evals']]
        cutoffs = dict(fit_end=int(fit['issue'].max()), tail_start=f['tail_start'], forecast_start=f['start'])
    else:
        fit, tail = take(tr, F['train_split']['fit'], vid), take(tr, F['train_split']['tail'], vid)
        evals = []
        for split in SPLITS:
            s = F['splits'][split]
            for tag in item['evals']:
                evals.append((f'{split}@{tag}', take(s, np.ones(len(s['issue']), bool),
                                                     np.full(len(s['issue']), F['vix'][tag], int))))
        cutoffs = dict(fit_end=int(fit['issue'].max()), tail_start=F['train_split']['tail_start'])
    return fit, tail, evals, cutoffs


def prefix_inputs(F, fit):
    scaler = L.fit_scaler(F['rows'], fit['idx'][:, -1])
    gm, gs = L.gfs_scale(F['tables'], fit['vid'], fit['hidx'][:, -1])
    std = L.apply_scaler(F['rows'], scaler)
    hist, const = L.standardize_tables(F['tables'], gm, gs)
    record = dict(fill=scaler['fill'].tolist(), mean=scaler['mean'].tolist(), scale=scaler['scale'].tolist(),
                  gfs_mean=gm, gfs_scale=gs)
    return std, hist, const, scaler, record


# ----------------------------------------------------------------------------- backbones
def lightgbm_backend(P, S, threads):
    import lightgbm as lgb
    cfg = P['fit']['LightGBM']
    estimators = S.get('lgb_estimators', cfg['n_estimators'])
    rounds = S.get('lgb_rounds', cfg['early_stopping_rounds'])

    def fit(F, item, std, hist, const, scaler, fit_set, tail, evals, folder):
        def X(s):
            return L.tree_matrix(std, s['idx'], hist, const, s['hidx'], s['vid'], item['info'], s['turbines'],
                                 s['retrofit'] if F['hot'] else None)
        Xf, Xt = X(fit_set), X(tail)
        params = dict(objective='regression_l1', num_leaves=cfg['num_leaves'], min_child_samples=cfg['min_child_samples'],
                      learning_rate=cfg['learning_rate'], n_estimators=estimators,
                      colsample_bytree=cfg['feature_fraction'], subsample=cfg['bagging_fraction'],
                      subsample_freq=cfg['bagging_freq'], random_state=item['seed'], n_jobs=threads, verbosity=-1,
                      deterministic=True, force_col_wise=True)
        models, meta = [], []
        for h in range(4):
            m = lgb.LGBMRegressor(**params)
            m.fit(Xf, fit_set['truth'][:, h], eval_set=[(Xt, tail['truth'][:, h])], eval_metric='l1',
                  categorical_feature=[Xf.shape[1] - 1], callbacks=[lgb.early_stopping(rounds, verbose=False)])
            best = int(m.best_iteration_ or estimators)
            m.booster_.save_model(str(folder / f'h{h + 1}.txt'), num_iteration=best)
            models.append((m, best))
            meta.append(dict(best_iteration=best, tail_l1=float(m.best_score_['valid_0']['l1'])))
        preds = {name: np.column_stack([m.predict(X(s), num_iteration=b) for m, b in models]).astype(np.float32)
                 for name, s in evals}
        return preds, dict(horizons=meta, features=int(Xf.shape[1]), lightgbm=lgb.__version__)
    return fit


def tsmixer_backend(P, S, device_name, threads):
    import random
    import torch
    from scripts import prepare_g1_batches as prep
    torch.set_num_threads(threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device_name == 'auto' else device_name

    def fit(F, item, std, hist, const, scaler, fit_set, tail, evals, folder):
        rel = 'configs/g2b_protocol.json' if F['hot'] else 'configs/g1_protocol.json'
        cfg = dict(local_json(rel, P['pins']['protocol_files'][rel])['fit'])
        cfg['max_epochs'] = S.get('max_epochs', cfg['max_epochs'])
        random.seed(item['seed'])
        np.random.seed(item['seed'])
        torch.manual_seed(item['seed'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(item['seed'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        T = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)  # noqa: E731
        row_ok = np.isfinite(std).all(1)
        for s in [fit_set, tail] + [s for _, s in evals]:
            if not row_ok[s['idx']].all():
                raise ValueError('Nonfinite standardized rows inside a window')
        rows_t, hist_t, const_t = T(np.nan_to_num(std)), T(hist), T(const)
        mask_t = T(L.info_mask(item['info']))
        pm, ps = float(scaler['mean'][L.POWER]), float(scaler['scale'][L.POWER])

        def tensors(s):
            return dict(idx=T(s['idx'], torch.long), hidx=T(s['hidx'], torch.long), vid=T(s['vid'], torch.long),
                        retro=T(s['retrofit']) if F['hot'] else None, n=len(s['issue']))

        def batch(t, ix):
            idx, hidx, vid = t['idx'][ix], t['hidx'][ix], t['vid'][ix]
            base = rows_t[idx]
            hcol = hist_t[vid[:, None], hidx][..., None]
            c = const_t[vid, hidx[:, -1]][:, None, :].expand(-1, 24, -1)
            x = torch.cat([base[..., :20], hcol, c, base[..., 20:21]], -1) * mask_t
            if t['retro'] is not None:          # train_g2b.arm_pack: retrofit channel before power
                x = torch.cat([x[..., :-1], t['retro'][ix][:, None, None].expand(-1, 24, 1), x[..., -1:]], -1)
            return x

        channels = 51 if F['hot'] else 50
        model = prep.nd.G1TSMixerModel('N', channels, None, blocks=cfg['blocks'], ff_dim=cfg['ff_dim'],
                                       dropout=cfg['dropout'], norm_eps=cfg['norm_eps']).to(device)

        def predict(t):
            model.eval()
            outs = []
            with torch.no_grad():
                for lo in range(0, t['n'], 4096):
                    ix = torch.arange(lo, min(lo + 4096, t['n']), device=device)
                    outs.append(model(batch(t, ix), None).reshape(-1, 4))
            return (torch.cat(outs).cpu().numpy() * ps + pm).astype(np.float32)

        tf, tt = tensors(fit_set), tensors(tail)
        y = T((fit_set['truth'] - pm) / ps)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['max_epochs'], eta_min=cfg['eta_min'])
        best = float(np.abs(predict(tt) - tail['truth']).mean())          # epoch-0 candidate (train_g1.fit_one)
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch, stale, history = 0, 0, [dict(epoch=0, tail_mae=best)]
        for epoch in range(1, cfg['max_epochs'] + 1):
            start = time.perf_counter()
            model.train()
            order = T(np.random.default_rng(item['seed'] + epoch).permutation(tf['n']), torch.long)
            bad = torch.zeros((), dtype=torch.bool, device=device)
            for lo in range(0, tf['n'], cfg['batch_size']):
                ix = order[lo:lo + cfg['batch_size']]
                opt.zero_grad(set_to_none=True)
                err = model(batch(tf, ix), None).reshape(-1, 4) - y[ix]
                loss = cfg['mae_weight'] * err.abs().mean() + cfg['mse_weight'] * err.square().mean()
                bad |= ~torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                opt.step()
            if bool(bad):
                raise ValueError('Non-finite training loss')
            sched.step()
            score = float(np.abs(predict(tt) - tail['truth']).mean())
            if not np.isfinite(score):
                raise ValueError('Non-finite tail score')
            history.append(dict(epoch=epoch, tail_mae=score, seconds=time.perf_counter() - start))
            if score < best:                                               # earlier epoch wins ties
                best, best_epoch, stale = score, epoch, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= cfg['patience']:
                break
        model.load_state_dict(state)
        torch.save(state, folder / 'selected.pt')
        preds = {name: predict(tensors(s)) for name, s in evals}
        if device == 'cuda':
            torch.cuda.empty_cache()
        return preds, dict(best_epoch=best_epoch, tail_mae=best, epochs=len(history) - 1, history=history,
                           torch=torch.__version__, device=device, config=cfg)
    return fit, device


# ----------------------------------------------------------------------------- run management
def run_dir(logs, P, args):
    name = args.run_name or args.mode
    if not (name == args.mode or name.startswith(args.mode + '_')) or not name.replace('_', '').isalnum():
        raise ValueError('Run name must be <mode> or <mode>_<tag>')
    return L.exact_path(logs, f'latency_voi_v1/step1/{name}')


def launch(out, args, S):
    commit, dirty = git_identity()
    if args.mode == 'formal' and dirty and not args.allow_dirty:
        raise ValueError('Formal runs need a clean worktree of the reviewed commit')
    ident = json.loads(json.dumps(L.jsonable(dict(code_identity(), mode=args.mode, commit=commit, settings=S)),
                                  sort_keys=True))
    if args.mode == 'formal':
        smoke = L.exact_path(Path(args.logs), f'latency_voi_v1/step1/{args.smoke_run}') / 'completed.json'
        record = json.loads(smoke.read_text(encoding='utf-8')) if smoke.exists() else {}
        if record.get('status') != 'COMPLETED' or record.get('code') != code_identity():
            raise ValueError('Formal run needs a completed smoke of the same code and protocol')
    if out.exists():
        if not args.resume:
            raise ValueError(f'{out} exists; pass --resume to continue identical work or choose a new --run-name')
        if json.loads((out / 'launch.json').read_text(encoding='utf-8'))['identity'] != ident:
            raise ValueError('Resume refused: protocol/code/commit/settings differ from launch.json')
    else:
        out.mkdir(parents=True)
        (out / '.gitignore').write_text('*.npy\n*.npz\n*.pt\n*.txt\n', encoding='utf-8')
        L.atomic_json(out / 'launch.json', dict(identity=ident, dirty=dirty, created_utc=now()))
    for sub in ('inputs', 'cohorts', 'folds', 'mix_assignment', 'fits', 'predictions', 'train_oof', 'marginals',
                'invocations'):
        (out / sub).mkdir(exist_ok=True)
    return ident


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def environment(args, extra):
    versions = {'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform()}
    return dict(versions, args={k: str(v) for k, v in vars(args).items()}, pid=os.getpid(), started_utc=now(), **extra)


def fail(out, name, exc, extra=None):
    path = out / f'{name}.json'
    if path.exists():
        path = out / f'{name}_{os.getpid()}.json'
    L.atomic_json(path, dict(error=repr(exc), traceback=traceback.format_exc(), utc=now(), **(extra or {})))


def write_predictions(folder, preds):
    for name, array in preds.items():
        if not np.isfinite(array).all():
            raise ValueError(f'Nonfinite predictions: {name}')
        L.save_npy(folder / f'{name}.npy', array.astype(np.float32))


def run_fit(args, P, S, out, ident, backbone, farms_data_fn, backend=None):
    """backend: optional (fit_fn, device) replacing the real LightGBM/TSMixer trainer (unit tests only)."""
    budget = P['budget']
    if backbone == 'LightGBM':
        fit_fn, device = backend or (lightgbm_backend(P, S, args.threads), 'cpu')
        limit = (budget['cpu_wall_hours'] - budget['report_cpu_hours_within_cpu_cap']) * 3600
    else:
        fit_fn, device = backend or tsmixer_backend(P, S, args.device, args.threads)
        limit = budget['gpu_wall_hours'] * 3600
    if S['mode'] == 'smoke':
        limit = budget['smoke_minutes'] * 60
    farms = args.farms or list(FARMS)
    plan = shard_plan(S, farms)
    units = {f: P['farms'][f]['train_rows'] for f in FARMS}

    def weight(item):
        return units[item['farm']] * (1.0 if item['kind'] == 'full' else L.FRACTIONS[item['fold']])
    L.atomic_json(out / 'invocations' / f'{backbone}_{os.getpid()}.json',
                  environment(args, dict(backbone=backbone, device=device, planned=len(plan))))
    started, first = time.perf_counter(), None
    for farm in farms:
        F = farms_data_fn(farm)
        identity = dict(ident, inputs=F['identity'], backbone=backbone)
        shards = L.Shards(out, identity)
        for item in [i for i in plan if i['farm'] == farm]:
            rel, fit_rel = shard_rel(backbone, item)
            if shards.done(rel):
                continue
            t0 = time.perf_counter()
            fit_set, tail, evals, cutoffs = fit_sets(F, item)
            std, hist, const, scaler, record = prefix_inputs(F, fit_set)
            fit_dir = out / fit_rel
            partial = fit_dir.with_name(fit_dir.name + '.partial')
            for p in (partial, fit_dir):
                if p.exists():
                    shutil.rmtree(p)
            partial.mkdir(parents=True)
            preds, meta = fit_fn(F, item, std, hist, const, scaler, fit_set, tail, evals, partial)
            meta.update(scaler=record, cutoffs=cutoffs, fit_windows=int(len(fit_set['issue'])),
                        tail_windows=int(len(tail['issue'])), seconds=time.perf_counter() - t0)
            L.atomic_json(partial / 'fit.json', meta)
            os.replace(partial, fit_dir)
            fit_files = {p.name: L.file_sha(p) for p in sorted(fit_dir.iterdir())}
            shards.commit(rel, lambda folder: write_predictions(folder, preds),
                          meta=dict(item={k: v for k, v in item.items()}, fit_dir=fit_rel, fit_files=fit_files,
                                    seconds=meta['seconds']))
            print(f'[step1] {backbone} {rel} {meta["seconds"]:.1f}s', flush=True)
            elapsed = time.perf_counter() - started
            position = plan.index(item)
            remaining = sum(weight(i) for i in plan[position + 1:])
            check = None
            if first is None:          # first shard of this invocation: load + fit + replay + write, extrapolated
                first = projection(elapsed, weight(item), elapsed, remaining, limit)
                disk = sum(p.stat().st_size for p in (out / fit_rel).iterdir()) + \
                    sum(p.stat().st_size for p in (out / rel).iterdir())
                L.atomic_json(out / 'invocations' / f'{backbone}_{os.getpid()}_first_shard.json',
                              dict(first, shard=rel, fit_seconds=meta['seconds'], shard_bytes=disk))
                if S['mode'] == 'formal' and first['over']:
                    check = first
            if elapsed > limit:
                check = dict(projected_seconds=elapsed, budget_seconds=limit, over=True)
            if check is not None:
                name = 'over_budget.json' if not (out / 'over_budget.json').exists() else f'over_budget_{backbone}.json'
                L.atomic_json(out / name, dict(check, backbone=backbone, last_shard=rel, utc=now(),
                                               remaining_shards=len(plan) - position - 1))
                raise SystemExit(3)
        del F
    return True


def projection(first_seconds, first_units, elapsed, remaining, limit):
    out = L.projection(first_seconds, first_units, elapsed, remaining, limit)
    return dict(out, first_seconds=first_seconds, first_units=first_units)


# ----------------------------------------------------------------------------- report
def load_pred(out, backbone, farm, seed, name, tag, split, fold=None):
    base = f'{farm}/{backbone}/{seed}/{name}'
    rel = f'train_oof/{base}/B{fold}/B{fold}@{tag}.npy' if fold else f'predictions/{base}/{split}@{tag}.npy'
    return np.load(out / rel, allow_pickle=False)


def averaged(out, backbone, F, split, seeds, pairs):
    """Seed- and delay-averaged Step 0 cells on identical keys; pairs = [(family, tag), ...] of one group."""
    s = F['splits'][split]
    stack = []
    for seed in seeds:
        for name, tag in pairs:
            pred = load_pred(out, backbone, F['farm'], seed, name, tag, split).astype(float)
            stack.append(L.cells(L.grid(s['issue'], s['turbines'], pred - s['truth'])[1]))
    return np.mean(stack, axis=0)


def per_window_ci(values, issue, boot):
    """Mean of a paired per-window quantity with the 7-day calendar block interval."""
    keep = np.isfinite(values)
    if not keep.any():
        return None
    origins, inv = np.unique(issue[keep], return_inverse=True)
    rows = np.zeros((len(origins), 2))
    np.add.at(rows, inv, np.column_stack([values[keep], np.ones(keep.sum())]))
    days = origins // (24 * L.HOUR)
    bins = (days - days.min()).astype(int)
    res = dict(mean=float(rows[:, 0].sum() / rows[:, 1].sum()), windows=int(keep.sum()), ci95_7day=None)
    if len(np.unique(bins)) >= boot['min_populated_days']:
        d = L.block_sums(rows, bins, int(bins.max()) + 1, boot['primary_days'], boot['replicates'], boot['seed'])
        d = d[d[:, 1] > 0]
        res['ci95_7day'] = np.quantile(d[:, 0] / d[:, 1], boot['ci']).tolist()
    return res


def split_report(out, backbone, F, split, S, boot):
    s = F['splits'][split]
    seeds, delays = S['seeds'], S['delays']
    low_d = [d for d in delays if d in (6, 9)]
    high_d = [d for d in delays if d in (12, 15, 18)]
    origins = np.unique(s['issue'])

    def fam(info, ds, kind='matched'):
        if kind == 'matched':
            return [(f'{info}_d{d}', f'd{d}') for d in ds]
        if kind == 'nominal':
            return [(f'{info}_d6', f'd{d}') for d in ds]
        return [(f'{info}_mix', f'd{d}') for d in ds]

    def pair(groups):
        return tuple(averaged(out, backbone, F, split, seeds, g) for g in groups)
    groups = {
        'truncation': ((fam('LG', [6]), fam('LUG', [6])), ([('LG_S_D', 'S_D')], [('LUG_S_D', 'S_D')])),
        'delay': ((fam('LG', low_d), fam('LUG', low_d)), (fam('LG', high_d), fam('LUG', high_d))),
        'cycle_common_structure': (([('LG_S_D', 'S_D')], [('LUG_S_D', 'S_D')]),
                                   ([('LG_S_Cc', 'S_Cc')], [('LUG_S_Cc', 'S_Cc')])),
        'nominal_replay': ((fam('LG', low_d, 'nominal'), fam('LUG', low_d, 'nominal')),
                           (fam('LG', high_d, 'nominal'), fam('LUG', high_d, 'nominal'))),
        'mix_replay': ((fam('LG', low_d, 'mix'), fam('LUG', low_d, 'mix')),
                       (fam('LG', high_d, 'mix'), fam('LUG', high_d, 'mix'))),
    }
    contrasts = {}
    for name, (low, high) in groups.items():
        res = L.contrast(pair(low), pair(high), origins, boot)
        res['per_seed'] = {}
        for seed in seeds:
            lo = tuple(averaged(out, backbone, F, split, [seed], g) for g in low)
            hi = tuple(averaged(out, backbone, F, split, [seed], g) for g in high)
            res['per_seed'][str(seed)] = L.contrast(lo, hi, origins, None).get('mean')
        vals = [v for v in res['per_seed'].values() if v]
        res['seed_range'] = ({k: [min(v[k] for v in vals), max(v[k] for v in vals)] for k in L.CONTRAST_NAMES}
                             if vals else None)
        contrasts[name] = res
    # point accuracy and Step 0 centered covariance share by family/replay
    accuracy = {}
    for f in families(delays):
        for tag in f['evals']:
            key = f"{f['name']}@{tag}"
            per = {}
            for seed in seeds:
                pred = load_pred(out, backbone, F['farm'], seed, f['name'], tag, split).astype(float)
                err = pred - s['truth']
                _, summary = s0.decompose(L.grid(s['issue'], s['turbines'], err)[1])
                per[str(seed)] = dict(mae=float(np.abs(err).mean()), nmae=float(np.abs(err).mean() / F['rated']),
                                      mae_h=np.abs(err).mean(0).tolist(),
                                      centered_covariance_share={h: r.get('centered_covariance_share')
                                                                 for h, r in summary.items()})
            accuracy[key] = per
    # hard route vs mix LUG, all windows and 12/15 h partial coverage
    routes = {}
    for d in delays:
        bits = F['tables'][F['vix'][f'd{d}']]['masks'][s['hidx'][:, -1]][:, 6:10] > 0
        errs = []
        for sd in seeds:
            lug = load_pred(out, backbone, F['farm'], sd, 'LUG_d6', f'd{d}', split)
            lu_sd = load_pred(out, backbone, F['farm'], sd, 'LU', 'd6', split)
            mix = load_pred(out, backbone, F['farm'], sd, 'LUG_mix', f'd{d}', split)
            errs.append(np.abs(L.route(lug, lu_sd, bits) - s['truth']) - np.abs(mix - s['truth']))
        diff = np.mean(errs, 0).mean(1)
        rec = dict(all=per_window_ci(diff, s['issue'], boot), target_bit_rate=float(bits.mean()))
        if d in (12, 15):
            part = (bits.sum(1) >= 1) & (bits.sum(1) <= 3)
            rec['partial'] = per_window_ci(np.where(part, diff, np.nan), s['issue'], boot)
        routes[f'd{d}'] = rec
    # state MAE differences D-A, Cc-D (all + identical validity bits / cycle flag at the issue hour), C-Cc
    tD, tC = F['tables'][F['vix']['S_D']], F['tables'][F['vix']['S_Cc']]
    j = s['hidx'][:, -1]
    agree = (tD['masks'][j] == tC['masks'][j]).all(1) & (tD['ok'][j] == tC['ok'][j])

    def mae_diff(info, a, b):
        return np.mean([np.abs(load_pred(out, backbone, F['farm'], sd, *a, split) - s['truth'])
                        - np.abs(load_pred(out, backbone, F['farm'], sd, *b, split) - s['truth'])
                        for sd in seeds], 0).mean(1)
    states = {}
    for info in ('LG', 'LUG'):
        A, C = (f'{info}_d6', 'd6'), (f'{info}_d15', 'd15')
        D, Cc = (f'{info}_S_D', 'S_D'), (f'{info}_S_Cc', 'S_Cc')
        cc_d = mae_diff(info, Cc, D)
        states[info] = dict(D_minus_A=per_window_ci(mae_diff(info, D, A), s['issue'], boot),
                            Cc_minus_D=per_window_ci(cc_d, s['issue'], boot),
                            Cc_minus_D_identical_validity=per_window_ci(np.where(agree, cc_d, np.nan), s['issue'],
                                                                        boot),
                            C_minus_Cc=per_window_ci(mae_diff(info, C, Cc), s['issue'], boot))
    online = np.isfinite(L.grid(s['issue'], s['turbines'], s['truth'])[1][..., 0]).sum(1)
    counts = np.bincount(online)
    return dict(issues=int(len(origins)), windows=int(len(s['issue'])), online_count_histogram=counts.tolist(),
                contrasts=contrasts, accuracy=accuracy, route_minus_mix=routes, state_Cc_minus_D_mae=states,
                agree_windows=int(agree.sum()))


def build_marginals(out, backbone, F, S):
    """Step 2 handoff for LG_mix / LUG_mix: OOF residual banks, warm-up B1, prequential B2/B3 and frozen-bank V1/V2."""
    tr = F['splits']['train']
    folds = F['folds']
    segments = {f'B{f["fold"]}': subset(tr, f['holdout']) for f in folds}
    segments.update({sp: F['splits'][sp] for sp in SPLITS})
    starts = {f'B{f["fold"]}': f['start'] for f in folds}
    starts.update({sp: int(F['splits'][sp]['issue'].min()) for sp in SPLITS})
    keys_rel = f'marginals/{F["farm"]}/keys.npz'
    keys_path = out / keys_rel
    if not keys_path.exists():
        payload = {}
        for name, seg in segments.items():
            payload.update({f'{name}_issue': seg['issue'], f'{name}_turbine': seg['turbines'],
                            f'{name}_target_end': seg['times'], f'{name}_truth': seg['truth'],
                            f'{name}_eval_mask': np.isfinite(seg['truth']),
                            f'{name}_available': L.availability(seg['times'])})
            for d in S['delays']:
                payload[f'{name}_m_d{d}'] = F['tables'][F['vix'][f'd{d}']]['masks'][seg['hidx'][:, -1]][:, 6:10] > 0
            uniq, observed = L.scoring_units(seg['issue'], seg['turbines'], F['units'])
            payload[f'{name}_scoring_issue'], payload[f'{name}_scoring_units'] = uniq, observed
        payload['quantile_levels'] = np.asarray(L.QUANTILES)
        payload['units'] = F['units']
        tmp = keys_path.with_name(keys_path.name + f'.tmp{os.getpid()}.npz')
        keys_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(tmp, **payload)
        os.replace(tmp, keys_path)
    complete, summary = True, {}
    for seed in S['seeds']:
        for info in ('LG', 'LUG'):
            for d in S['delays']:
                arrays, bank = {}, None
                for k in (1, 2, 3):
                    seg = segments[f'B{k}']
                    point = load_pred(out, backbone, F['farm'], seed, f'{info}_mix', f'd{d}', None, fold=k)
                    resid = seg['truth'] - point
                    if bank is None:
                        q = np.full(point.shape + (len(L.QUANTILES),), np.nan)
                        src = np.full(point.shape, 2, np.int8)      # warm-up: no completed earlier fold
                    else:
                        q, src = L.marginal_quantiles(point, seg['turbines'], bank, starts[f'B{k}'])
                    arrays.update({f'B{k}_point': point, f'B{k}_residual': resid, f'B{k}_quantiles': q,
                                   f'B{k}_source': src})
                    add = dict(residual=resid, turbine=seg['turbines'], issue=seg['issue'],
                               available=L.availability(seg['times']))
                    bank = add if bank is None else {key: np.concatenate([bank[key], add[key]]) for key in add}
                for sp in SPLITS:
                    seg = segments[sp]
                    point = load_pred(out, backbone, F['farm'], seed, f'{info}_mix', f'd{d}', sp)
                    q, src = L.marginal_quantiles(point, seg['turbines'], bank, starts[sp])
                    arrays.update({f'{sp}_point': point, f'{sp}_residual': seg['truth'] - point,
                                   f'{sp}_quantiles': q, f'{sp}_source': src})
                cell = f'{seed}/{info}_mix_d{d}'
                ok = all(complete_paired_margins(segments[g], arrays[f'{g}_source'], arrays[f'{g}_quantiles'])
                         for g in ('B2', 'B3', 'V1', 'V2'))
                complete &= bool(ok)
                summary[cell] = {g: dict(own=int((arrays[f'{g}_source'] == 0).sum()),
                                         pooled=int((arrays[f'{g}_source'] == 1).sum()),
                                         missing=int((arrays[f'{g}_source'] == 2).sum()))
                                 for g in ('B1', 'B2', 'B3', 'V1', 'V2')}
                path = out / f'marginals/{F["farm"]}/{backbone}/{cell}.npz'
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
                np.savez(tmp, **arrays)
                os.replace(tmp, path)
    return complete, summary


def complete_paired_margins(seg, source, quantiles):
    """Every scorable turbine in each multi-turbine (issue,h) needs a finite marginal."""
    if not len(seg['issue']):
        return False
    _, inv = np.unique(seg['issue'], return_inverse=True)
    inv = inv.reshape(-1)
    observed = np.isfinite(seg['truth'])
    counts = np.zeros((int(inv.max()) + 1, observed.shape[1]), dtype=int)
    np.add.at(counts, inv, observed)
    needed = observed & (counts[inv] >= 2)
    ready = (source < 2) & np.isfinite(quantiles).all(axis=-1)
    return bool(needed.any(axis=0).all() and ready[needed].all())


def registry_entries(out, paths):
    reg = {}
    for rel in sorted(paths):
        path = out / rel
        entry = dict(sha256=L.file_sha(path), bytes=path.stat().st_size)
        if path.suffix == '.npy':
            with path.open('rb') as f:
                major, _ = np.lib.format.read_magic(f)
                header = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
                shape, _, dtype = header(f)
            entry.update(shape=list(shape), dtype=str(dtype))
        elif path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as z:
                entry['members'] = {k: dict(shape=list(z[k].shape), dtype=str(z[k].dtype)) for k in z.files}
        reg[rel] = entry
    return reg


def run_report(args, P, S, out, ident, farms_data_fn):
    boot = dict(P['statistics']['boot'], min_valid_draws=1950)
    if boot['replicates'] != 2000:
        raise ValueError('Protocol bootstrap replicate count changed')
    plan = shard_plan(S, list(FARMS))
    results = dict(scope='previously exposed development splits; V2 primary', farms={}, settings=ident['settings'])
    gate_table, outputs = {b: {} for b in BACKBONES}, []
    for farm in FARMS:
        F = farms_data_fn(farm)
        results['farms'][farm] = dict(binding=F['binding'], rated_kw=F['rated'], backbones={})
        for backbone in BACKBONES:
            shards = L.Shards(out, dict(ident, inputs=F['identity'], backbone=backbone))
            for item in [i for i in plan if i['farm'] == farm]:
                rel, _ = shard_rel(backbone, item)
                info = shards.done(rel)
                if info is None:
                    raise ValueError(f'Report needs every shard: missing {rel}')
                for n, digest in info['meta']['fit_files'].items():
                    if L.file_sha(out / info['meta']['fit_dir'] / n) != digest:
                        raise ValueError(f"Fit artifact changed: {info['meta']['fit_dir']}/{n}")
                outputs += [f'{rel}/{n}' for n in info['files']]
                outputs += [f"{info['meta']['fit_dir']}/{n}" for n in info['meta']['fit_files']]
            complete, msum = build_marginals(out, backbone, F, S)
            outputs += [f'marginals/{farm}/{backbone}/{seed}/{info}_mix_d{d}.npz'
                        for seed in S['seeds'] for info in ('LG', 'LUG') for d in S['delays']]
            rec = dict(templates_complete=complete, marginal_sources=msum,
                       splits={sp: split_report(out, backbone, F, sp, S, boot) for sp in SPLITS})
            results['farms'][farm]['backbones'][backbone] = rec
            v2 = rec['splits']['V2']['contrasts']
            gate_table[backbone][farm] = dict(truncation=v2['truncation']['passes'], delay=v2['delay']['passes'],
                                              templates=complete)
        outputs.append(f'marginals/{farm}/keys.npz')
        outputs += [f'{d}/{farm}.json' for d in ('inputs', 'cohorts', 'folds')] + [f'mix_assignment/{farm}.npz']
        del F
    results['step2_gate'] = L.step2_gate(gate_table, BACKBONES, P['step2_gate']['min_common_farms'])
    results['step2_gate']['table'] = gate_table
    results['step2_gate']['scope'] = 'Mechanism and synchronized marginal coverage on the frozen evaluation keys.'
    results['issuance_roster'] = dict(available=False, decision='R1-S5',
                                      detail='Step 2 must build the as-of roster before choosing bins or templates. '
                                             'scoring_units is retrospective and for scoring only.')
    wording = {}
    for backbone in BACKBONES:
        for farm in FARMS:
            v2 = results['farms'][farm]['backbones'][backbone]['splits']['V2']['contrasts']
            wording[f'{backbone}/{farm}'] = {c: v2[c].get('share_passes') for c in ('truncation', 'delay')}
    results['share_wording'] = wording
    if S['mode'] == 'smoke':
        results['note'] = 'smoke: plumbing check only, never reported'
    L.atomic_json(out / 'results.json', results)
    lines = ['# latency-voi-v1 Step 1', '', f"模式 {S['mode']}；主判段 V2；V1 与 8 起报块只作复核。", '',
             '| 风场 | 底座 | 段 | 截短对照 | 高低档对照 | 折外模板 |', '| --- | --- | --- | --- | --- | --- |']
    label = {True: '通过', False: '未达标', None: '不可估'}
    for farm in FARMS:
        for backbone in BACKBONES:
            rec = results['farms'][farm]['backbones'][backbone]
            for sp in SPLITS:
                c = rec['splits'][sp]['contrasts']
                lines.append(f"| {farm} | {backbone} | {sp} | {label[c['truncation']['passes']]} | "
                             f"{label[c['delay']['passes']]} | {'完整' if rec['templates_complete'] else '不完整'} |")
    verdict = {True: '进入 Step 2', False: '负结果，不进入 Step 2', None: '证据不足'}[results['step2_gate']['enter_step2']]
    lines += ['', f"Step 2 门禁：{verdict}；双底座共同通过 {results['step2_gate']['passing_farms']}。"]
    lines += ['起报时可知的机组名册按 R1-S5 留待 Step 2 补建。scoring_units 仅供事后计分。']
    (out / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    outputs += ['results.json', 'SUMMARY.md', 'launch.json']
    registry = registry_entries(out, outputs)
    if any(not v['sha256'] for v in registry.values()):
        raise ValueError('Registry entry without digest')
    L.atomic_json(out / 'registry.json', registry)
    L.atomic_json(out / 'completed.json', dict(status='COMPLETED', code=code_identity(), mode=S['mode'],
                  registry_sha256=L.file_sha(out / 'registry.json'), results_sha256=L.file_sha(out / 'results.json'),
                  entries=len(registry), gate=results['step2_gate']['enter_step2'], utc=now()))
    return results


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--logs', required=True, type=Path)
    ap.add_argument('--protocol-sha256', required=True)
    ap.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    ap.add_argument('--stage', choices=('fit', 'report', 'all'), default=None)
    ap.add_argument('--backbone', choices=BACKBONES + ('all',), default='all')
    ap.add_argument('--farms', nargs='*', choices=FARMS, default=None, help='fit stage only; report needs all')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--run-name', default=None)
    ap.add_argument('--smoke-run', default='smoke')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--allow-dirty', action='store_true')
    args = ap.parse_args(argv)
    P = L.lock_protocol(PROTOCOL, args.protocol_sha256, PROTOCOL_SHA256)      # before any input
    if args.threads > P['budget']['max_cpu_threads']:
        raise ValueError('More CPU threads than the protocol budget')
    stage = args.stage or ('all' if args.mode == 'smoke' else 'fit')
    S = settings(P, args.mode)
    logs = Path(args.logs).resolve(strict=True)
    args.logs = logs
    out = run_dir(logs, P, args)
    ident = launch(out, args, S)
    i0 = local_json('configs/i0_protocol.json', P['pins']['protocol_files']['configs/i0_protocol.json'])
    cache = {}

    def farm_data(farm):
        if farm not in cache:
            cache.clear()                                                  # one farm in memory at a time
            F = prepare_farm(logs, farm, P, S, i0)
            F['identity'] = run_files(out, F, S)
            cache[farm] = F
        return cache[farm]
    backbones = BACKBONES if args.backbone == 'all' else (args.backbone,)
    try:
        if stage in ('fit', 'all'):
            for backbone in backbones:
                run_fit(args, P, S, out, ident, backbone, farm_data)
        if stage in ('report', 'all'):
            if args.farms:
                raise ValueError('The report stage always covers every farm')
            run_report(args, P, S, out, ident, farm_data)
    except SystemExit:
        raise
    except Exception as exc:
        fail(out, 'failed', exc, dict(stage=stage, backbone=args.backbone))
        raise
    return out


if __name__ == '__main__':
    main()
