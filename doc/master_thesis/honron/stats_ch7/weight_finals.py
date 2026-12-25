# -*- coding: utf-8 -*-
"""重みごとの最終解の MS と D（第 6 章 6.6 節・第 7 章 7.2 節）．

[1] λ=0 で各実行が返した解の MS の中央値（ILS と Memetic．7.2 節）．有意差の判定は 6.6 節の表 6.8 の
    λ=0 の列（λ=0 の F は MS の一次式なので，F の検定と MS の検定は同じ）．
[2] λ=0.9 で Memetic が返した解の (MS, D) と，初期集団の S_p の染色体を挿入型デコードした解
    （raw の baseline．4.1.3 項）の (MS, D) が一致した試行の数（6.6 節）．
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
        print(f'    {s:6s} ILS {ms["ils_baseline"]:.0f}  Memetic {ms["memetic_ls"]:.0f}')
    print('[2] λ=0.9 で Memetic が返した解と S_p の染色体をデコードした解')
    res = os.path.join(S.ROOT, 'experiments', 'core_comparison_v3', 'results', 'main_v1')
    for s in S.SCEN:
        f = sorted(glob.glob(os.path.join(res, S.PROB[s], 'raw', 'memetic_ls__w01_09__t*.json')))[0]
        base = tuple(json.load(open(f, encoding='utf-8'))['baseline'])
        got = Counter((v[1], v[2]) for k, v in R.items() if k[0] == s and k[1] == 'memetic_ls' and k[2] == 0.9)
        n = sum(c for x, c in got.items() if x == (base[0], float(base[1])))
        print(f'    {s:6s} S_p の染色体 (MS, D)=({base[0]}, {base[1]:g})  一致 {n}/10  返した解 {dict(got)}')


if __name__ == '__main__':
    main()
