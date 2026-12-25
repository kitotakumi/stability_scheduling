#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本論の付録（chapters/付録.md）を主実験の記録から作る。

付録 A: 重みごとの最終解の F（各実行が返した解の F の 10 試行の中央値．6.6 節）
付録 B: 3 指標の検定の結果（両側 U・8 シナリオで Holm 補正・Cliff's δ．5.5 節）

入力は stats_ch6.py と同じ（試行ごとの 3 指標は analysis/_summary_data.pkl，最終解は
results/main_v1/<シナリオ>/raw/*.json．raw の読み込みに数分かかる）．
chapters/付録.md を上書きするので，付録の文章を直すときはこのスクリプトの文字列を直す．

usage: python stats_appendix.py
"""
import io
import os

import numpy as np

import stats_ch6 as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'chapters', '付録.md')
LAMS = [round(0.1 * i, 1) for i in range(10)]
LBL = {'ILS-baseline': 'ILS', 'ILS+repair': 'ILS＋PR-$k$', 'ILS+PR': 'ILS＋PR', 'GA': 'GA（参考）',
       'Memetic-LS': 'Memetic', 'Memetic+repair': 'Memetic＋PR-$k$', 'Memetic+PR': 'Memetic＋PR'}
PAIRS = [('ILS-baseline', 'Memetic-LS'), ('Memetic+repair', 'Memetic-LS'), ('Memetic+PR', 'Memetic-LS'),
         ('ILS+repair', 'ILS-baseline'), ('ILS+PR', 'ILS-baseline'), ('Memetic+repair', 'ILS-baseline'),
         ('Memetic+PR', 'ILS-baseline'), ('Memetic+PR', 'Memetic+repair'), ('ILS+PR', 'ILS+repair'),
         ('Memetic+repair', 'ILS+repair'), ('Memetic+PR', 'ILS+PR'),
         ('GA', 'ILS-baseline'), ('GA', 'Memetic-LS')]
SHORT = {'ILS-baseline': 'ILS', 'ILS+repair': 'ILS＋PR-$k$', 'ILS+PR': 'ILS＋PR', 'GA': 'GA',
         'Memetic-LS': 'Mem', 'Memetic+repair': 'Mem＋PR-$k$', 'Memetic+PR': 'Mem＋PR'}


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def num(x, nd):
    """負の数の符号は本文の表と同じ − にする．"""
    t = f'{x:.{nd}f}'
    return t.replace('-', '−')


def table_A(R):
    out = []
    for i, s in enumerate(S.SCEN, 1):
        out.append(f'**表 A.{i}．** {s} の重みごとの最終解の $F$（10 試行の中央値．各行で最小の値を太字にした）')
        out.append('')
        out.append('| $\\lambda$ | ' + ' | '.join(LBL[m] for m, _ in S.METHODS) + ' |')
        out.append('| --- | ' + ' | '.join('---' for _ in S.METHODS) + ' |')
        for lam in LAMS:
            meds = []
            for m, _ in S.METHODS:
                v = [x[0] for k, x in R.items() if k[0] == s and k[1] == S.KEY[m] and k[2] == lam]
                meds.append(float(np.median(v)))
            best = min(meds)
            cells = [f'**{num(x, 4)}**' if abs(x - best) < 5e-5 else num(x, 4) for x in meds]
            out.append(f'| {lam:.1f} | ' + ' | '.join(cells) + ' |')
        out.append('')
    return out


def table_B(D):
    out = []
    n = 0
    halves = (S.SCEN[:4], S.SCEN[4:])
    for key, name in S.METRICS:
        res = {(a, b): S.compare(D, key, a, b) for a, b in PAIRS}   # Holm 補正は 8 シナリオで行う
        for half in halves:
            n += 1
            out.append(f'**表 B.{n}．** {name} の検定（{half[0]}〜{half[-1]}．Cliff\'s $\\delta$．括弧内は Holm 補正後の $p$ 値．'
                       '$\\delta$ は，「対」の左の手法の値のほうが大きい傾向にあるとき正．Mem は Memetic）')
            out.append('')
            out.append('| 比較 | ' + ' | '.join(half) + ' |')
            out.append('| --- | ' + ' | '.join('---' for _ in half) + ' |')
            for a, b in PAIRS:
                rows = {r[0]: r for r in res[(a, b)]}
                cells = [f'{num(rows[s][6], 2)}（{fmt_p(rows[s][5])}）' for s in half]
                out.append(f'| {SHORT[a]} 対 {SHORT[b]} | ' + ' | '.join(cells) + ' |')
            out.append('')
    return out


def main():
    D = S.load()
    R = S.load_raw()
    L = ['# 付録', '',
         '> 「>」で始まる行は本論に入れないメモ．',
         '> このファイルは honron/stats_appendix.py が主実験の記録から作る（手で直さない．文章を直すときはスクリプトの文字列を直して作り直す）．',
         '> 付録 A は 6.6 節の表 6.8 の元の値，付録 B は第 6 章の表 6.2・6.6・6.7 と本文の検定に，第 6 章で示していない組合せを足したもの．',
         '',
         '## 付録 A　重みごとの最終解',
         '',
         '6.6 節で比べた，各実行が返した解（その実行で得た $F$ が最小の解）の $F$（式 (3.6)）の中央値を，'
         'シナリオごとに表 A.1〜A.8 に示す．$F$ は小さいほど良く，MS が $MS_{\\min}$ を下回る解では負になることがある（5.2 節）．',
         '']
    L += table_A(R)
    L += ['## 付録 B　検定の結果', '',
          '第 6 章で 3 つの指標について行った検定に，第 6 章で示していない組合せ（演算子を組み込んだ Memetic と，演算子なしの ILS または同じ演算子を組み込んだ ILS，GA と Memetic など）を加えて，指標ごとに表 B.1〜B.6 に示す．検定の方法は 5.5 節のとおりであり，'
          '同じ 2 手法の 8 シナリオでの比較を 1 つの族として Holm 補正した（表は 4 シナリオずつに分けた）．',
          '']
    L += table_B(D)
    with io.open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L).rstrip('\n') + '\n')
    print(f'書き出し: {OUT}')


if __name__ == '__main__':
    main()
