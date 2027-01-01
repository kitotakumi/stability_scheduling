# -*- coding: utf-8 -*-
"""試行ごとの全域 HV（10 通りの λ を合わせた HV．5.4.2 項）が，各実行の計算時間のどの割合で
最終値の 99% に達するかを数える（第 5 章 5.3 節・第 7 章 7.5 節の確認）．

時刻の割合 f：各 λ の実行について，開始から f×(その実行の総計算時間) までに記録した解を使う．
全域 HV(f) を 10 通りの λ で合わせて計算し，HV(f) >= 0.99 HV(1) となる最小の f を f99 とする．
gain20 = (HV(1) - HV(0.8)) / HV(1)．HV(1) は analysis/_summary_data.pkl の union_hv_pt と照合する．
"""
import glob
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

MAIN = os.path.join(CV3, "results", "main_v1")
PROB = {'la36S': 'la36_la36_small', 'ta21S': 'ta21_ta21_delay97', 'la40': 'la40_la40_delay148',
        'la21': 'la21_la21_delay147', 'la36M': 'la36_la36_middle', 'mt10': 'mt10_mt10_delay60',
        'la36L': 'la36_la36_large', 'ta21L': 'ta21_ta21_high'}
SCEN = list(PROB)
METHODS = ['ils_baseline', 'ils_repair', 'ils_pr', 'ga', 'memetic_ls', 'memetic_repair', 'memetic_pr']
FR = np.round(np.arange(1, 101) / 100.0, 2)
PAT = re.compile(r'([a-z_]+)__w(\d\d)_(\d\d)__t(\d+)\.json$')


def load_scen(s):
    runs = {}
    bl = {}
    for path in glob.glob(os.path.join(MAIN, PROB[s], 'raw', '*.json')):
        m = PAT.search(os.path.basename(path))
        meth, trial = m.group(1), int(m.group(4))
        w = m.group(2) + '_' + m.group(3)
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        pts = np.asarray(d.get('uea_points') or [], float).reshape(-1, 2)
        ts = np.asarray(d.get('uea_points_t') or [], float)
        assert len(ts) == len(pts), path
        T = float(d['convergence']['total_cpu_time'])
        runs[(meth, w, trial)] = (pts, ts, T)
        if meth not in bl:
            b = []
            if d.get('baseline') is not None:
                b.append(list(d['baseline']))
            if d.get('baseline_rsr') is not None and list(d['baseline_rsr']) not in b:
                b.append(list(d['baseline_rsr']))
            bl[meth] = b or None
    return runs, bl


def analyze(s):
    runs, bl = load_scen(s)
    filt = {}
    allp = []
    for (meth, w, t), (pts, ts, T) in runs.items():
        b = bl.get(meth)
        if b and len(pts):
            eps = 1e-9
            mask = np.ones(len(pts), bool)
            for bb in b:
                mask &= ~((pts[:, 0] >= bb[0] - eps) & (pts[:, 1] >= bb[1] - eps))
            pts, ts = pts[mask], ts[mask]
        filt[(meth, w, t)] = (pts, ts / T if T > 0 else ts, T)
        if len(pts):
            allp.append(pts)
    norm = A.make_norm(np.concatenate(allp))
    out = {}
    for meth in METHODS:
        trials = sorted({k[2] for k in filt if k[0] == meth})
        res = []
        for t in trials:
            parts = [(A.normalize_pts(p, norm), fr) for (mm, w, tt), (p, fr, T) in filt.items()
                     if mm == meth and tt == t and len(p)]
            if not parts:
                res.append((0.0, float('nan'), float('nan'), 0.0))
                continue
            P = np.concatenate([p for p, _ in parts])
            F = np.concatenate([fr for _, fr in parts])
            hv = []
            for f in FR:
                sel = P[F <= f + 1e-12]
                hv.append(A.hypervolume(A.pareto_front(sel), A.NORM_REF) if len(sel) else 0.0)
            hv = np.asarray(hv)
            h1 = hv[-1]
            f99 = float(FR[np.argmax(hv >= 0.99 * h1 - 1e-15)]) if h1 > 0 else float('nan')
            f999 = float(FR[np.argmax(hv >= 0.999 * h1 - 1e-15)]) if h1 > 0 else float('nan')
            g20 = float((h1 - hv[79]) / h1) if h1 > 0 else 0.0
            res.append((h1, f99, f999, g20))
        out[meth] = res
    return s, out


def main():
    with ProcessPoolExecutor(max_workers=4) as ex:
        R = dict(ex.map(analyze, SCEN))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'budget_union.pkl'), 'wb') as f:
        pickle.dump(R, f)
    S = pickle.load(open(os.path.join(MAIN, 'analysis', '_summary_data.pkl'), 'rb'))
    print('照合：HV(1) と pkl の union_hv_pt の最大の差')
    for s in SCEN:
        diffs = []
        for meth in METHODS:
            ref = np.asarray(S[PROB[s]]['union_hv_pt'][meth], float)
            mine = np.asarray([r[0] for r in R[s][meth]], float)
            diffs.append(float(np.max(np.abs(ref - mine))))
        print(f'  {s}: {max(diffs):.2e}')
    for key, idx, lab in (('f99', 1, '最終値の 99% に達した時刻の割合 f99'),
                          ('f999', 2, '最終値の 99.9% に達した時刻の割合 f999'),
                          ('g20', 3, '最後の 2 割で増えた全域 HV の割合 gain20（%）')):
        print(f'\n[{lab}]  中央値 / 90 パーセンタイル / 最大（10 試行）')
        print('    ' + f'{"":8s}' + ''.join(f'{m:>22s}' for m in METHODS))
        for s in SCEN:
            cells = ''
            for meth in METHODS:
                v = np.asarray([r[idx] for r in R[s][meth]], float)
                v = v[np.isfinite(v)]
                if key == 'g20':
                    v = v * 100
                cells += f'{np.median(v):8.2f}/{np.percentile(v, 90):6.2f}/{v.max():6.2f}'
            print(f'    {s:8s}{cells}')
    allmed = {m: [np.median([r[1] for r in R[s][m]]) for s in SCEN] for m in METHODS}
    print('\nf99 の中央値の範囲（8 シナリオ）')
    for m in METHODS:
        print(f'  {m:16s}: {min(allmed[m]):.2f}〜{max(allmed[m]):.2f}')
    print('全手法・全シナリオでの f99 の中央値の最大:', max(max(v) for v in allmed.values()))
    big = [(s, m, round(100 * r[3], 1)) for s in SCEN for m in METHODS for r in R[s][m] if r[3] > 0.10]
    print(f'最後の 2 割での増加が 10% を超えた試行：{len(big)}/{len(SCEN) * len(METHODS) * 10} {big}')


if __name__ == '__main__':
    main()
