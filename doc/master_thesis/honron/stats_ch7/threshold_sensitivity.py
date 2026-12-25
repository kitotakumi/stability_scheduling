# -*- coding: utf-8 -*-
"""高安定領域の境界を P25〜P75 に変えたときの高安定 HV（第 7 章 7.3 節）．

定義は analyze_v3 と同じ（試行ごとに 10 通りの λ の記録を合わせて除外・非劣解→ D<thr の解の
HV を正規化空間で，参照点 (1.1, 1.02 thr / D̄)）．境界 thr は（手法，λ，試行）ごとの非劣解の D を
全てまとめたパーセンタイル．P50 の値が pkl の highstab_hv_pt と一致することを確かめる．
検定は stats_ch6.py と同じ（両側 U・Holm（8 シナリオ）・Cliff の δ）．
"""
import glob
import importlib.util
import json
import os
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))   # SourceCode/
CV3 = os.path.join(SRC, "experiments", "core_comparison_v3")
sys.path.insert(0, CV3)
import analyze_v3 as A  # noqa: E402

spec = importlib.util.spec_from_file_location(
    'st6', os.path.join(SRC, 'doc', 'master_thesis', 'honron', 'stats_ch6.py'))
st6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st6)

MAIN = os.path.join(CV3, "results", "main_v1")
PROB = st6.PROB
SCEN = st6.SCEN
METHODS = ['ils_baseline', 'ils_repair', 'ils_pr', 'ga', 'memetic_ls', 'memetic_repair', 'memetic_pr']
LBL = {'ils_baseline': 'ILS', 'ils_repair': 'ILS＋PR-k', 'ils_pr': 'ILS＋PR', 'ga': 'GA',
       'memetic_ls': 'Memetic', 'memetic_repair': 'Memetic＋PR-k', 'memetic_pr': 'Memetic＋PR'}
PCTS = [25, 33, 50, 67, 75]
PAT = re.compile(r'([a-z_]+)__w(\d\d)_(\d\d)__t(\d+)\.json$')


def analyze(s):
    runs = {}
    bl = {}
    for path in glob.glob(os.path.join(MAIN, PROB[s], 'raw', '*.json')):
        m = PAT.search(os.path.basename(path))
        meth, trial, w = m.group(1), int(m.group(4)), m.group(2) + '_' + m.group(3)
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        pts = np.asarray(d.get('uea_points') or [], float).reshape(-1, 2)
        ts = np.asarray(d.get('uea_points_t') or [], float) / float(d['convergence']['total_cpu_time'])
        runs[(meth, w, trial)] = (pts, ts)
        if meth not in bl:
            b = []
            if d.get('baseline') is not None:
                b.append(list(d['baseline']))
            if d.get('baseline_rsr') is not None and list(d['baseline_rsr']) not in b:
                b.append(list(d['baseline_rsr']))
            bl[meth] = b or None
    allp, stab = [], []
    filt, filt80 = {}, {}
    for k, (pts, ts) in runs.items():
        b = bl.get(k[0])
        if b and len(pts):
            mask = np.ones(len(pts), bool)
            for bb in b:
                mask &= ~((pts[:, 0] >= bb[0] - 1e-9) & (pts[:, 1] >= bb[1] - 1e-9))
            pts, ts = pts[mask], ts[mask]
        filt[k] = pts
        filt80[k] = pts[ts <= 0.8 + 1e-12]
        if len(pts):
            allp.append(pts)
            stab.extend(A.pareto_front(pts)[:, 1].tolist())
    norm = A.make_norm(np.concatenate(allp))
    stab = np.asarray(stab)
    thr = {P: float(np.percentile(stab, P)) for P in PCTS}
    hs = {P: {} for P in PCTS}
    hs.update({'hs80': {}, 'un80': {}, 'un100': {}})
    for meth in METHODS:
        trials = sorted({k[2] for k in filt if k[0] == meth})
        pfs = []
        for t in trials:
            parts = [p for (mm, w, tt), p in filt.items() if mm == meth and tt == t and len(p)]
            pfs.append(A.pareto_front(np.concatenate(parts)) if parts else np.zeros((0, 2)))
        for P in PCTS:
            hs[P][meth] = np.asarray([A.region_hv(pf, 0.0, thr[P], 0.0, norm=norm)[0] if len(pf) else 0.0
                                      for pf in pfs])
        pf80 = []
        for t in trials:
            parts = [p for (mm, w, tt), p in filt80.items() if mm == meth and tt == t and len(p)]
            pf80.append(A.pareto_front(np.concatenate(parts)) if parts else np.zeros((0, 2)))
        hs['hs80'][meth] = np.asarray([A.region_hv(pf, 0.0, thr[50], 0.0, norm=norm)[0] if len(pf) else 0.0
                                       for pf in pf80])
        hs['un80'][meth] = np.asarray([A.hypervolume(A.normalize_pts(pf, norm), A.NORM_REF) if len(pf) else 0.0
                                       for pf in pf80])
        hs['un100'][meth] = np.asarray([A.hypervolume(A.normalize_pts(pf, norm), A.NORM_REF) if len(pf) else 0.0
                                        for pf in pfs])
    return s, thr, hs


def main():
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(analyze, SCEN))
    THR = {s: t for s, t, _ in res}
    HS = {s: h for s, _, h in res}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'thr_sens.pkl'), 'wb') as f:
        pickle.dump({'thr': THR, 'hs': HS}, f)
    S = pickle.load(open(os.path.join(MAIN, 'analysis', '_summary_data.pkl'), 'rb'))
    print('照合：P50 の高安定 HV と pkl の highstab_hv_pt の最大の差')
    for s in SCEN:
        dm = max(float(np.max(np.abs(np.asarray(S[PROB[s]]['highstab_hv_pt'][m], float) - HS[s][50][m])))
                 for m in METHODS)
        print(f'  {s}: {dm:.2e}')
    print('\n境界の値（D）')
    for s in SCEN:
        print(f'  {s:8s}' + '  '.join(f'P{P}={THR[s][P]:.1f}' for P in PCTS))

    pairs = [('ils_baseline', 'memetic_ls', '仮説 1：ILS 対 Memetic'),
             ('memetic_repair', 'memetic_ls', '仮説 2：Memetic＋PR-k 対 Memetic'),
             ('memetic_pr', 'memetic_ls', '仮説 2：Memetic＋PR 対 Memetic'),
             ('ils_repair', 'ils_baseline', 'ILS＋PR-k 対 ILS'),
             ('ils_pr', 'ils_baseline', 'ILS＋PR 対 ILS'),
             ('memetic_repair', 'ils_baseline', 'Memetic＋PR-k 対 ILS'),
             ('memetic_pr', 'ils_baseline', 'Memetic＋PR 対 ILS')]
    for a, b, title in pairs:
        print(f'\n[{title}]  各境界での δ（p_adj）')
        for P in PCTS:
            ps, ds, rel = [], [], []
            for s in SCEN:
                va, vb = HS[s][P][a], HS[s][P][b]
                ps.append(st6.mwu_p(va, vb))
                ds.append(st6.cliffs_delta(va, vb))
                mb = np.median(vb)
                rel.append(100 * (np.median(va) / mb - 1) if mb > 0 else float('inf'))
            adj = st6.holm(ps)
            npos = sum(1 for d, q in zip(ds, adj) if q < 0.05 and d > 0)
            nneg = sum(1 for d, q in zip(ds, adj) if q < 0.05 and d < 0)
            cells = '  '.join(f'{s}:{d:+.2f}({q:.3f})' for s, d, q in zip(SCEN, ds, adj))
            print(f'  P{P}: 有意に高い {npos}・低い {nneg}・δ の範囲 {min(ds):+.2f}〜{max(ds):+.2f}・'
                  f'p_adj の最大 {max(adj):.4f}')
            print(f'       {cells}')
            if 'Memetic' in title and '対 ILS' in title:
                print('       中央値の相対差 %: ' + '  '.join(f'{s}:{r:+.1f}' for s, r in zip(SCEN, rel)))

    print('\n[最良に並ぶ（中央値が 7 手法の最良の中央値の 98% 以上）シナリオの数]')
    for P in PCTS:
        cnt = {m: [] for m in METHODS}
        for s in SCEN:
            med = {m: np.median(HS[s][P][m]) for m in METHODS}
            best = max(med.values())
            for m in METHODS:
                if med[m] >= st6.NEAR_BEST * best:
                    cnt[m].append(s)
        print(f'  P{P}: ' + '，'.join(f'{LBL[m]} {len(v)}' for m, v in cnt.items()))
        print(f'       ILS が並ばない: {[s for s in SCEN if s not in cnt["ils_baseline"]]}；'
              f'Memetic＋PR-k が並ばない: {[s for s in SCEN if s not in cnt["memetic_repair"]]}；'
              f'Memetic＋PR が並ばない: {[s for s in SCEN if s not in cnt["memetic_pr"]]}')

    print('\n[最良値に対する中央値の割合 %]')
    for P in PCTS:
        print(f'  P{P}')
        for s in SCEN:
            med = {m: np.median(HS[s][P][m]) for m in METHODS}
            best = max(med.values())
            print(f'    {s:8s}' + ''.join(f'{LBL[m]:>14s}{100 * med[m] / best:6.1f}' for m in METHODS))
    print('\n[予算の 8 割で打ち切った場合（各実行の計算時間の初めの 8 割までに記録した解）]')
    for key, lab in (('hs80', '高安定 HV（境界は P50 のまま）'), ('un80', '全域 HV')):
        full = 50 if key == 'hs80' else 'un100'
        print(f'  {lab}：8 割の値の中央値 / 全予算の中央値')
        for s in SCEN:
            print(f'    {s:8s}' + ''.join(f'{LBL[m]:>14s} {np.median(HS[s][key][m]):.4f}/{np.median(HS[s][full][m]):.4f}'
                                       for m in METHODS))
        for a, b, title in pairs[:3] + [('memetic_repair', 'ils_baseline', 'Memetic＋PR-k 対 ILS'),
                                         ('memetic_pr', 'ils_baseline', 'Memetic＋PR 対 ILS'),
                                         ('memetic_ls', 'ils_baseline', 'Memetic 対 ILS')]:
            for kk in (key, full):
                ps = [st6.mwu_p(HS[s][kk][a], HS[s][kk][b]) for s in SCEN]
                ds = [st6.cliffs_delta(HS[s][kk][a], HS[s][kk][b]) for s in SCEN]
                adj = st6.holm(ps)
                sig = ''.join('+' if (q < 0.05 and d > 0) else ('-' if (q < 0.05 and d < 0) else '.')
                              for d, q in zip(ds, adj))
                print(f'    {title:24s} {"8 割" if kk == key else "全予算"}: {sig}  （8 シナリオの順．+ は左が有意に高い）')
        cnt80 = {m: 0 for m in METHODS}
        cnt100 = {m: 0 for m in METHODS}
        for s in SCEN:
            for kk, cnt in ((key, cnt80), (full, cnt100)):
                med = {m: np.median(HS[s][kk][m]) for m in METHODS}
                best = max(med.values())
                for m in METHODS:
                    if med[m] >= st6.NEAR_BEST * best:
                        cnt[m] += 1
        print('    最良に並ぶ数（8 割 / 全予算）: ' + '，'.join(f'{LBL[m]} {cnt80[m]}/{cnt100[m]}' for m in METHODS))

    print('\n[Memetic の高安定 HV が 0 の試行の数]')
    for P in PCTS:
        print(f'  P{P}: ' + '，'.join(f'{s} {int((HS[s][P]["memetic_ls"] == 0).sum())}' for s in SCEN))


if __name__ == '__main__':
    main()
