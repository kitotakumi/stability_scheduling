# -*- coding: utf-8 -*-
"""パラメータの掃引（experiments/param_sweep_v1）を本論の定義で集計し直す（第 7 章 7.4 節）．

全域 HV：5.4.1 項の除外（right-shift の解と，GA・Memetic 系では S_p の染色体を挿入型デコードした解に
弱く支配される解を除く）→ 掃引の問題ごとに全設定・全 λ・全試行の除外後の解で正規化 → 試行ごとに
6 通りの λ の記録を合わせて非劣解 → 参照点 (1.1, 1.1) の HV．
検定：5.5 節と同じ両側 U（stats_ch6.mwu_p）と Cliff の δ．参考に，掃引の記録（RESULTS.md）が用いた
同じシードとの対応のある符号付き順位検定（両側）の p も出す．
表 5.4 の値との比較：Memetic＋PR は基準の設定（center，n_PR=1）が表 5.4 の値（n_PR=3）と異なるので，
n_PR=3 の設定とも直接比べる（ほかの手法は，基準の設定が表 5.4 の値）．
"""
import glob
import importlib.util
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))   # SourceCode/
sys.path.insert(0, os.path.join(SRC, "experiments", "core_comparison_v3"))
import analyze_v3 as A  # noqa: E402

spec = importlib.util.spec_from_file_location(
    'st6', os.path.join(SRC, 'doc', 'master_thesis', 'honron', 'stats_ch6.py'))
st6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st6)

SW = os.path.join(SRC, 'experiments', 'param_sweep_v1', 'results')
P50 = {'la21': 16.0, 'la36L': 20.0}  # 主実験の高安定領域の境界（表 5.3）
DIRS = {'la21': os.path.join(SW, 'sweep_20260610_141059', 'la21_la21_delay147', 'raw'),
        'la36L': os.path.join(SW, 'sweep_la36', 'la36_la36_large', 'raw')}
LBL = {'ils_baseline': 'ILS', 'ils_repair': 'ILS＋PR-k', 'ils_pr': 'ILS＋PR', 'ga': 'GA',
       'memetic_ls': 'Memetic', 'memetic_repair': 'Memetic＋PR-k', 'memetic_pr': 'Memetic＋PR'}


def load(dirpath):
    runs = {}
    bl = {}
    meta = {}
    for path in glob.glob(os.path.join(dirpath, '*.json')):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        meth, tag = d['method'], d['tag']
        lam = round(d['weights'][1], 1)
        pts = np.asarray(d.get('uea_points') or [], float).reshape(-1, 2)
        runs[(meth, tag, lam, d['trial'])] = (pts, float(d['convergence']['total_cpu_time']),
                                               int(d['convergence'].get('total_generations') or 0),
                                               d['convergence'].get('generation'))
        meta[(meth, tag)] = (d.get('axis'), d.get('value'))
        if meth not in bl:
            b = []
            if d.get('baseline') is not None:
                b.append(list(d['baseline']))
            if d.get('baseline_rsr') is not None and list(d['baseline_rsr']) not in b:
                b.append(list(d['baseline_rsr']))
            bl[meth] = b or None
    return runs, bl, meta


def main():
    for prob, dpath in DIRS.items():
        runs, bl, meta = load(dpath)
        filt = {}
        allp = []
        for k, (pts, T, g, g0) in runs.items():
            b = bl.get(k[0])
            p = A.filter_baselines(pts, b) if (b and len(pts)) else pts
            filt[k] = p
            if len(p):
                allp.append(p)
        norm = A.make_norm(np.concatenate(allp))
        lams = sorted({k[2] for k in runs})
        cfgs = sorted({(k[0], k[1]) for k in runs})
        hv, tm, ntr, hs = {}, {}, {}, {}
        for (m, tag) in cfgs:
            trials = sorted({k[3] for k in runs if k[0] == m and k[1] == tag})
            vals = []
            for t in trials:
                parts = [filt[(m, tag, l, t)] for l in lams if (m, tag, l, t) in filt and len(filt[(m, tag, l, t)])]
                n_l = sum(1 for l in lams if (m, tag, l, t) in runs)
                if n_l < len(lams):
                    continue  # λ がそろわない試行（途中で打ち切った設定）は HV に使わない
                vals.append(A.hypervolume(A.normalize_pts(np.concatenate(parts), norm), A.NORM_REF) if parts else 0.0)
                pf = A.pareto_front(np.concatenate(parts)) if parts else np.zeros((0, 2))
                hs.setdefault((m, tag), []).append(A.region_hv(pf, 0.0, P50[prob], 0.0, norm=norm)[0] if len(pf) else 0.0)
            hv[(m, tag)] = (np.asarray(vals), [t for t in trials])
            hs[(m, tag)] = np.asarray(hs.get((m, tag), []))
            tm[(m, tag)] = {(k[2], k[3]): v[1] for k, v in runs.items() if k[0] == m and k[1] == tag}
            ntr[(m, tag)] = len(vals)
        print(f'\n================ {prob}（λ = {lams}）================')
        print('  center の全域 HV の中央値と 1 回の実行の計算時間の中央値（秒）')
        for (m, tag) in cfgs:
            if tag == 'center':
                print(f'    {LBL[m]:14s} HV {np.median(hv[(m, tag)][0]):.4f}  高安定 HV {np.median(hs[(m, tag)]):.4f}  時間 {np.median(list(tm[(m, tag)].values())):8.1f}  n={ntr[(m, tag)]}')
        print('  設定ごとの比較（center に対する中央値の相対差 %，両側 U の p，δ，参考：対応のある符号付き順位検定の p）')
        axes = defaultdict(list)
        for (m, tag) in cfgs:
            if tag != 'center':
                axes[meta[(m, tag)][0]].append((m, tag))
        for ax, lst in axes.items():
            print(f'   [{ax}]')
            for (m, tag) in sorted(lst):
                c = hv.get((m, 'center'))
                v = hv[(m, tag)]
                if c is None or len(v[0]) == 0:
                    print(f'     {LBL[m]:14s} {meta[(m, tag)][1]!s:>6s}  n={len(v[0])}（比較なし）')
                    continue
                a, b = v[0], c[0]
                rel = 100 * (np.median(a) / np.median(b) - 1)
                p = st6.mwu_p(a, b)
                dl = st6.cliffs_delta(a, b)
                pw = float('nan')
                if len(a) == len(b):
                    try:
                        pw = wilcoxon(a, b, alternative='two-sided').pvalue
                    except ValueError:
                        pw = float('nan')
                t_ratio = np.median(list(tm[(m, tag)].values())) / np.median(list(tm[(m, 'center')].values()))
                mark = '＊' if p < 0.05 else ''
                ha, hb = hs[(m, tag)], hs[(m, 'center')]
                hp = st6.mwu_p(ha, hb); hd = st6.cliffs_delta(ha, hb)
                hrel = 100 * (np.median(ha) / np.median(hb) - 1) if np.median(hb) > 0 else float('nan')
                hmark = '＊' if hp < 0.05 else ''
                print(f'     {LBL[m]:14s} {meta[(m, tag)][1]!s:>6s}  {rel:+7.2f}%  p={p:.4f}{mark:2s} δ={dl:+.2f}  '
                      f'(符号付き p={pw:.4f})  時間比 {t_ratio:.2f}  n={len(a)}'
                      f'  ‖ 高安定 HV {hrel:+7.2f}%  p={hp:.4f}{hmark:2s} δ={hd:+.2f}')
        # 表 5.4 の値の設定（Memetic＋PR は n_PR=3）との直接の比較
        ref = ('memetic_pr', 'pr_ls_top_k-3')
        if ref in hv:
            print('  Memetic＋PR の各設定を表 5.4 の値の設定（n_PR=3）と比べる（中央値の相対差 %，両側 U の p，δ）')
            for (m, tag) in cfgs:
                if m != ref[0] or tag == ref[1]:
                    continue
                if len(hv[(m, tag)][0]) == 0:
                    print(f'     {tag:24s} （比較なし）')
                    continue
                cells = []
                for x, y in ((hv[(m, tag)][0], hv[ref][0]), (hs[(m, tag)], hs[ref])):
                    p = st6.mwu_p(x, y)
                    cells.append(f'{100 * (np.median(x) / np.median(y) - 1):+6.2f}%  p={p:.4f}'
                                 f'{"＊" if p < 0.05 else "":2s} δ={st6.cliffs_delta(x, y):+.2f}')
                print(f'     {tag:24s} 全域 HV {cells[0]}  ‖ 高安定 HV {cells[1]}')
        # 手法間の差（center．Memetic＋PR は top-k=3 も）
        print('  手法間の差（中央値の相対差 %）')
        def med(m, tag='center'):
            return np.median(hv[(m, tag)][0]) if (m, tag) in hv else float('nan')
        rows = []
        for a, ta in (('memetic_pr', 'center'), ('memetic_pr', 'pr_ls_top_k-3')):
            for b in ('ga', 'ils_baseline', 'ils_pr', 'ils_repair', 'memetic_ls'):
                if (b, 'center') in hv and (a, ta) in hv:
                    rows.append((f'{LBL[a]}({ta}) 対 {LBL[b]}', 100 * (med(a, ta) / med(b) - 1)))
        for b in ('ils_baseline', 'ils_pr', 'ils_repair'):
            if ('ga', 'center') in hv:
                rows.append((f'{LBL[b]} 対 GA', 100 * (med(b) / med('ga') - 1)))
        for lab, r in rows:
            print(f'    {lab:40s} {r:+7.2f}')
        # 最良選択の計算時間（同じ λ・試行で比べる）
        for m in ('memetic_pr', 'ils_pr'):
            key = (m, 'pr_step_strategy-best')
            if key in tm:
                pairs = [(tm[key][k], tm[(m, 'center')][k]) for k in tm[key] if k in tm[(m, 'center')]]
                r = [x / y for x, y in pairs]
                print(f'  {LBL[m]} の最良選択／無作為の計算時間比（同じ λ・試行の {len(r)} 組）：中央値 {np.median(r):.2f}，'
                      f'範囲 {min(r):.2f}〜{max(r):.2f}；最良選択の 1 回の実行の時間の中央値 {np.median([x for x, _ in pairs]):.0f} 秒')
                if prob == 'la36L':
                    for k in sorted(tm[key]):
                        g = runs[(m, 'pr_step_strategy-best', k[0], k[1])]
                        print(f'     λ={k[0]} t={k[1]}: {tm[key][k]:.0f} 秒  実行した世代 {g[2]}（最良解の最後の更新は第 {g[3]} 世代）  center {tm[(m, "center")].get(k, float("nan")):.0f} 秒')


if __name__ == '__main__':
    main()
