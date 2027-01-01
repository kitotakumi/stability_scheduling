# -*- coding: utf-8 -*-
"""重みごとの最終解の MS と D（第 6 章 6.6 節・第 7 章 7.2 節）．

[1] λ=0 で各実行が返した解の MS の中央値（ILS と Memetic．7.2 節）．有意差の判定は 6.6 節の表 6.8 の
    λ=0 の列（λ=0 の F は MS の一次式なので，F の検定と MS の検定は同じ）．
[2] λ=0.9 で Memetic が返した解の (MS, D) と，初期集団の S_p の染色体を挿入型デコードした解
    （raw の baseline．4.1.3 項）の (MS, D) が一致した試行の数（6.6 節）．
[3] 最終解の F が right-shift による修正（raw の baseline_rsr，D=0）の F より大きい試行の数（6.6 節）．
入力は stats_ch6.load_raw と同じ raw（数分かかる）．
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import stats_ch6 as S  # noqa: E402


def main():
    R = S.load_raw()
    print('[1] λ=0 の最終解の MS（10 試行の中央値）')
    for s in S.SCEN:
        ms = {m: np.median([v[1] for k, v in R.items() if k[0] == s and k[1] == m and k[2] == 0.0])
              for m in ('ils_baseline', 'memetic_ls')}
        print(f'    {s:6s} ILS {ms["ils_baseline"]:.1f}  Memetic {ms["memetic_ls"]:.1f}')
    print('[2] λ=0.9 で Memetic が返した解と S_p の染色体をデコードした解')
    res = os.path.join(S.ROOT, 'experiments', 'core_comparison_v3', 'results', 'main_v1')
    for s in S.SCEN:
        f = sorted(glob.glob(os.path.join(res, S.PROB[s], 'raw', 'memetic_ls__w01_09__t*.json')))[0]
        base = tuple(json.load(open(f, encoding='utf-8'))['baseline'])
        got = Counter((v[1], v[2]) for k, v in R.items() if k[0] == s and k[1] == 'memetic_ls' and k[2] == 0.9)
        n = sum(c for x, c in got.items() if x == (base[0], float(base[1])))
        print(f'    {s:6s} S_p の染色体 (MS, D)=({base[0]}, {base[1]:g})  一致 {n}/10  返した解 {dict(got)}')
    print('[3] 最終解の F が right-shift による修正の F より大きい試行の数（10 試行中．シナリオの順は表 6.8 と同じ）')
    norm = json.load(open(os.path.join(res, 'norm_params.json'), encoding='utf-8'))
    frs = {}   # right-shift の F は (1-λ) に比例する（D=0）
    for s in S.SCEN:
        f = sorted(glob.glob(os.path.join(res, S.PROB[s], 'raw', 'memetic_ls__w01_09__t*.json')))[0]
        d = json.load(open(f, encoding='utf-8'))
        nm = norm[d['problem'] + '/' + d['scenario']]
        frs[s] = (d['baseline_rsr'][0] - nm['min_eff']) / (nm['max_eff'] - nm['min_eff'])
    lams = sorted({k[2] for k in R})
    for m, lb in (('memetic_ls', 'Memetic'), ('memetic_repair', 'Memetic＋PR-k'), ('memetic_pr', 'Memetic＋PR')):
        for lam in lams:
            c = [sum(v[0] > (1 - lam) * frs[s] + 1e-12 for k, v in R.items() if k[:3] == (s, m, lam)) for s in S.SCEN]
            print(f'    {lb:14s} λ={lam:.1f}  {c}  全試行で大きいシナリオ {sum(x == 10 for x in c)}')


if __name__ == '__main__':
    main()
