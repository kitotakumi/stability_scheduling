# -*- coding: utf-8 -*-
"""演算子の発動回数（第 6 章 6.3 節，第 7 章 7.5 節）と PR の経路の長さ．mech_stats から集計する．"""
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))   # SourceCode/
MAIN = os.path.join(SRC, "experiments", "core_comparison_v3", "results", "main_v1")
PROB = {'la36S': 'la36_la36_small', 'ta21S': 'ta21_ta21_delay97', 'la40': 'la40_la40_delay148',
        'la21': 'la21_la21_delay147', 'la36M': 'la36_la36_middle', 'mt10': 'mt10_mt10_delay60',
        'la36L': 'la36_la36_large', 'ta21L': 'ta21_ta21_high'}
METHODS = ['ils_pr', 'ils_repair', 'memetic_pr', 'memetic_repair']


def one(s):
    out = {}
    for m in METHODS:
        calls, eff, d0, steps, depth, plen, T = [], [], [], [], [], [], []   # eff：入れ替える作業がある発動（不一致の数 > 0）
        for path in glob.glob(os.path.join(MAIN, PROB[s], 'raw', f'{m}__w*.json')):
            with open(path, encoding='utf-8') as f:
                d = json.load(f)
            ms = d['mech_stats']
            T.append(d['convergence']['total_cpu_time'])
            if 'pr' in m:
                calls.append(ms['n_pr_calls'])
                eff.append(sum(x > 0 for x in ms['pr_d0']))
                d0.extend(ms['pr_d0'])
                steps.extend(ms['pr_steps'])
            else:
                calls.append(ms['n_repair_calls'])
                eff.append(sum(x > 0 for x in ms['repair_path_len']))
                depth.extend(ms['repair_depth'])
                plen.extend(ms['repair_path_len'])
        out[m] = dict(calls=np.median(calls), eff=np.median(eff), noop=1 - sum(eff) / sum(calls), d0=np.median(d0) if d0 else np.nan,
                      d0_mean=np.mean(d0) if d0 else np.nan, steps=np.median(steps) if steps else np.nan,
                      steps_mean=np.mean(steps) if steps else np.nan,
                      depth=np.mean(depth) if depth else np.nan, plen=np.median(plen) if plen else np.nan,
                      T=np.median(T), n=len(T))
    return s, out


def main():
    with ProcessPoolExecutor(max_workers=4) as ex:
        R = dict(ex.map(one, list(PROB)))
    print('ILS 系の 1 回の実行あたりの発動回数（中央値）と，入れ替える作業がない発動を除いた回数（中央値），その発動の割合（6.3 節）')
    for s in PROB:
        print(f'  {s:6s} ' + ' | '.join(f'{lb} {R[s][m]["calls"]:.0f}→{R[s][m]["eff"]:.0f}（{100 * R[s][m]["noop"]:.0f}%）'
                                    for m, lb in (('ils_pr', 'ILS＋PR'), ('ils_repair', 'ILS＋PR-k'))))
    print('1 回の実行あたりの発動回数（中央値），PR の経路の長さ（入れ替えの回数），PR-k の深さ')
    for s in PROB:
        r = R[s]
        print(f'  {s:6s} ILS＋PR 発動 {r["ils_pr"]["calls"]:.0f}・経路 中央値 {r["ils_pr"]["steps"]:.0f}（平均 {r["ils_pr"]["steps_mean"]:.1f}，開始時の不一致 {r["ils_pr"]["d0"]:.0f}）'
              f' | ILS＋PR-k 発動 {r["ils_repair"]["calls"]:.0f}・深さの平均 {r["ils_repair"]["depth"]:.1f}'
              f' | Memetic＋PR 発動 {r["memetic_pr"]["calls"]:.0f}・経路 中央値 {r["memetic_pr"]["steps"]:.0f}（平均 {r["memetic_pr"]["steps_mean"]:.1f}，不一致 {r["memetic_pr"]["d0"]:.0f}）'
              f' | Memetic＋PR-k 発動 {r["memetic_repair"]["calls"]:.0f}・深さの平均 {r["memetic_repair"]["depth"]:.1f}（不一致の中央値 {r["memetic_repair"]["plen"]:.0f}）')


if __name__ == '__main__':
    main()
