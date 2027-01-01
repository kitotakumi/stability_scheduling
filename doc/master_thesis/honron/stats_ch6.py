#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本論 第 6 章（結果）の数値を，試行ごとの 3 指標から計算する。

入力: experiments/core_comparison_v3/results/main_v1/analysis/_summary_data.pkl（git 管理外）
      の試行ごとの全域 HV・高安定 HV・AUC（キーの aoc は AUC）．8 シナリオ × 7 手法 × 10 試行．
      pkl がないときは doc/paper_apiems2026_v2/data/per_trial_metrics.csv（小数第 6 位で丸めた値）を読む．
検定: 両側の Mann–Whitney の U 検定（連続性の補正と同順位の補正をした正規近似），
      Holm 法（8 シナリオでの同じ 2 手法の比較を 1 つの族とする），Cliff の δ（第 5 章 5.5 節）．
      MS と D は整数なので，非劣解の集合が違っても HV がちょうど同じ値になることがある．浮動小数点の
      計算ではその値に 1e-17 程度の差が付き，同順位として扱われなくなるので，検定と δ の計算の前に
      値を小数第 9 位に丸める（第 6〜15 位のどこで丸めても，全ての比較で p 値と δ は同じ）．
最良に並ぶ: 各シナリオで，中央値が 7 手法の最良の中央値の 98% 以上（第 5 章 5.5 節）

--raw を付けると，results/main_v1/<シナリオ>/raw/*.json（git 管理外．約 2 GB）から次も出す（数分かかる）．
  [11] 1 回の実行の計算時間（壁時計）の中央値と手法間の比
  [12] 重みごとの最終解の F（式 (3.6)．正規化の定数は norm_params.json＝表 5.2）の比較
       （両側 U．各 λ で 8 シナリオの同じ 2 手法の比較を 1 つの族として Holm 補正）

usage: python stats_ch6.py [--raw]
"""
import csv
import os

import numpy as np
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
PKL = os.path.join(ROOT, 'experiments', 'core_comparison_v3', 'results', 'main_v1', 'analysis', '_summary_data.pkl')
CSV = os.path.join(ROOT, 'doc', 'paper_apiems2026_v2', 'data', 'per_trial_metrics.csv')
PROB = {'la36S': 'la36_la36_small', 'ta21S': 'ta21_ta21_delay97', 'la40': 'la40_la40_delay148',
        'la21': 'la21_la21_delay147', 'la36M': 'la36_la36_middle', 'mt10': 'mt10_mt10_delay60',
        'la36L': 'la36_la36_large', 'ta21L': 'ta21_ta21_high'}
KEY = {'ILS-baseline': 'ils_baseline', 'ILS+repair': 'ils_repair', 'ILS+PR': 'ils_pr', 'GA': 'ga',
       'Memetic-LS': 'memetic_ls', 'Memetic+repair': 'memetic_repair', 'Memetic+PR': 'memetic_pr'}

SCEN = ['la36S', 'ta21S', 'la40', 'la21', 'la36M', 'mt10', 'la36L', 'ta21L']   # ρ の小さい順（表 5.1）
METHODS = [('ILS-baseline', 'ILS'), ('ILS+repair', 'ILS＋PR-k'), ('ILS+PR', 'ILS＋PR'), ('GA', 'GA'),
           ('Memetic-LS', 'Memetic'), ('Memetic+repair', 'Memetic＋PR-k'), ('Memetic+PR', 'Memetic＋PR')]
LB = dict(METHODS)
METRICS = [('highstab_hv', '高安定 HV'), ('union_hv', '全域 HV'), ('aoc', 'AUC')]
NEAR_BEST = 0.98


def load():
    if os.path.exists(PKL):
        import pickle
        with open(PKL, 'rb') as f:
            S = pickle.load(f)
        print(f'入力: {PKL}')
        return {(s, m, key): np.asarray(S[PROB[s]][key + '_pt'][KEY[m]], float)
                for s in SCEN for m, _ in METHODS for key, _ in METRICS}
    print(f'入力: {CSV}（pkl がないため）')
    data = {}
    with open(CSV, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            for key, _ in METRICS:
                data.setdefault((r['scenario'], r['method'], key), []).append(float(r[key]))
    return {k: np.asarray(v) for k, v in data.items()}


def rnd(x):
    """同じ値に付いた浮動小数点の計算の差を除く（検定と δ で同順位として扱うため）。"""
    return np.round(np.asarray(x, float), 9)


def cliffs_delta(a, b):
    a, b = rnd(a), rnd(b)
    return ((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b))


def mwu_p(a, b):
    a, b = rnd(a), rnd(b)
    if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
        return 1.0   # 全試行が同じ値（検定できない）
    return mannwhitneyu(a, b, alternative='two-sided', method='asymptotic', use_continuity=True).pvalue


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(run, 1.0)
    return adj


def compare(D, key, a, b):
    """8 シナリオで a と b を比べる。行: (シナリオ, a の中央値, b の中央値, 相対差 %, p, p_adj, δ)。"""
    rows = []
    for s in SCEN:
        va, vb = D[(s, a, key)], D[(s, b, key)]
        ma, mb = np.median(va), np.median(vb)
        rel = 100 * (ma / mb - 1) if mb > 0 else float('inf')
        rows.append([s, ma, mb, rel, mwu_p(va, vb), None, cliffs_delta(va, vb)])
    for r, pa in zip(rows, holm([r[4] for r in rows])):
        r[5] = pa
    return rows


def print_compare(D, key, a, b, title):
    rows = compare(D, key, a, b)
    print(f'\n  {title}: {LB[a]} 対 {LB[b]}（{dict(METRICS)[key]}）')
    print(f'    {"シナリオ":8s}{LB[a]:>14s}{LB[b]:>14s}{"比":>8s}{"差%":>9s}{"p":>10s}{"p_adj":>10s}{"δ":>7s}')
    for s, ma, mb, rel, p, pa, d in rows:
        ratio = ma / mb if mb > 0 else float('inf')
        print(f'    {s:8s}{ma:14.4f}{mb:14.4f}{ratio:8.2f}{rel:+9.2f}{p:10.5f}{pa:10.5f}{d:+7.2f}')
    sig_pos = [r[0] for r in rows if r[5] < 0.05 and r[6] > 0]
    sig_neg = [r[0] for r in rows if r[5] < 0.05 and r[6] < 0]
    print(f'    Holm 補正後に有意：{LB[a]} が高い {len(sig_pos)} {sig_pos}，低い {len(sig_neg)} {sig_neg}；'
          f'p_adj の最大 {max(r[5] for r in rows):.4f}')
    return rows


def main():
    D = load()

    print('[1] 指標ごとの中央値［最小，最大］と値が 0 の試行の数')
    for key, name in METRICS:
        print(f'\n  {name}')
        print('    ' + f'{"シナリオ":8s}' + ''.join(f'{lb:>22s}' for _, lb in METHODS))
        for s in SCEN:
            cells = []
            for m, _ in METHODS:
                v = D[(s, m, key)]
                z = int((v == 0).sum())
                cells.append(f'{np.median(v):.4f}[{v.min():.3f},{v.max():.3f}]' + (f'z{z}' if z else ''))
            print('    ' + f'{s:8s}' + ''.join(f'{c:>22s}' for c in cells))

    print('\n[2] 最良値（7 手法の中央値の最大）に対する中央値の割合 %（図 6.2 の縦軸．高安定 HV）')
    print('    ' + f'{"シナリオ":8s}{"最良値":>9s}' + ''.join(f'{lb:>15s}' for _, lb in METHODS))
    for s in SCEN:
        med = {m: np.median(D[(s, m, 'highstab_hv')]) for m, _ in METHODS}
        best = max(med.values())
        print('    ' + f'{s:8s}{best:9.4f}' + ''.join(f'{100 * med[m] / best:15.1f}' for m, _ in METHODS))

    print('\n[3] 仮説 1（高安定 HV）')
    print_compare(D, 'highstab_hv', 'ILS-baseline', 'Memetic-LS', '仮説 1')
    print('\n[4] 仮説 2（高安定 HV）')
    print_compare(D, 'highstab_hv', 'Memetic+repair', 'Memetic-LS', '仮説 2')
    print_compare(D, 'highstab_hv', 'Memetic+PR', 'Memetic-LS', '仮説 2')
    print('\n[5] 単点探索での演算子の効果（高安定 HV）')
    print_compare(D, 'highstab_hv', 'ILS+repair', 'ILS-baseline', '単点探索')
    print_compare(D, 'highstab_hv', 'ILS+PR', 'ILS-baseline', '単点探索')
    print('\n[6] 演算子を組み込んだ Memetic と ILS（高安定 HV）')
    for a in ('Memetic+repair', 'Memetic+PR'):
        for b in ('ILS-baseline', 'ILS+repair', 'ILS+PR'):
            print_compare(D, 'highstab_hv', a, b, '構造の間')

    for key in ('union_hv', 'aoc'):
        name = dict(METRICS)[key]
        print(f'\n[7] 演算子の効果（{name}）')
        for a, b in (('ILS+repair', 'ILS-baseline'), ('ILS+PR', 'ILS-baseline'),
                     ('Memetic+repair', 'Memetic-LS'), ('Memetic+PR', 'Memetic-LS')):
            print_compare(D, key, a, b, '演算子の効果')
        print(f'\n[8] 探索構造の比較（{name}）')
        for a, b in (('Memetic-LS', 'ILS-baseline'), ('Memetic+repair', 'ILS-baseline'),
                     ('Memetic+PR', 'ILS-baseline'), ('GA', 'ILS-baseline'), ('GA', 'Memetic-LS')):
            print_compare(D, key, a, b, '探索構造')

    print('\n[9] PR と PR-k（3 指標．PR 対 PR-k）')
    for key, _ in METRICS:
        for a, b in (('ILS+PR', 'ILS+repair'), ('Memetic+PR', 'Memetic+repair')):
            rows = print_compare(D, key, a, b, 'PR と PR-k')
            up = sum(r[1] > r[2] for r in rows)
            dn = sum(r[1] < r[2] for r in rows)
            print(f'    中央値の向き：PR が高い {up}，低い {dn}，同じ {8 - up - dn}')

    print(f'\n[10] 最良に並ぶ手法（中央値が最良の中央値の {100 * NEAR_BEST:.0f}% 以上）')
    for key, name in METRICS:
        cnt = {m: [] for m, _ in METHODS}
        for s in SCEN:
            med = {m: np.median(D[(s, m, key)]) for m, _ in METHODS}
            best = max(med.values())
            for m, _ in METHODS:
                if med[m] >= NEAR_BEST * best:
                    cnt[m].append(s)
        print(f'  {name}: ' + '；'.join(f'{LB[m]} {len(v)}' for m, v in cnt.items()))
        for m, v in cnt.items():
            print(f'      {LB[m]:14s} {v}')
        grp = {'ILS 系': ('ILS-baseline', 'ILS+repair', 'ILS+PR'),
               '演算子を組み込んだ Memetic': ('Memetic+repair', 'Memetic+PR')}
        for g, ms in grp.items():
            u = sorted({s for m in ms for s in cnt[m]}, key=SCEN.index)
            print(f'      {g} のいずれかが並ぶ：{len(u)} {u}')
    print('\n[10b] 基準を 95〜99% に変えた場合の，最良に並ぶシナリオの数（5.5 節）')
    for key, name in METRICS:
        for th in (0.95, 0.96, 0.97, 0.98, 0.99):
            n = {m: 0 for m, _ in METHODS}
            for s in SCEN:
                med = {m: np.median(D[(s, m, key)]) for m, _ in METHODS}
                for m, _ in METHODS:
                    n[m] += bool(med[m] >= th * max(med.values()))
            print(f'  {name} {100 * th:.0f}%: ' + '；'.join(f'{LB[m]} {n[m]}' for m, _ in METHODS))


def load_raw():
    """各実行の (シナリオ, 手法, λ, 試行) → (最終解の F, MS, D, 計算時間)。"""
    import glob
    import json
    import re
    res = os.path.join(ROOT, 'experiments', 'core_comparison_v3', 'results', 'main_v1')
    norm = json.load(open(os.path.join(res, 'norm_params.json'), encoding='utf-8'))
    pat = re.compile(r'([a-z_]+)__w\d\d_\d\d__t(\d+)\.json$')
    out = {}
    for s in SCEN:
        for path in glob.glob(os.path.join(res, PROB[s], 'raw', '*.json')):
            m = pat.search(os.path.basename(path))
            d = json.load(open(path, encoding='utf-8'))
            nm = norm[d['problem'] + '/' + d['scenario']]
            lam = round(d['weights'][1], 1)
            ms, st = d['finals']['makespan'], d['finals']['stability']
            F = ((1 - lam) * (ms - nm['min_eff']) / (nm['max_eff'] - nm['min_eff'])
                 + lam * st / nm['max_stab'])
            out[(s, m.group(1), lam, int(m.group(2)))] = (F, ms, st, d['convergence']['total_cpu_time'])
    return out


def main_raw():
    R = load_raw()
    key_of = {v: k for k, v in KEY.items()}
    lams = [round(0.1 * i, 1) for i in range(10)]

    print('\n[11] 1 回の実行の計算時間（壁時計，秒）の中央値')
    print('    ' + f'{"シナリオ":8s}' + ''.join(f'{lb:>15s}' for _, lb in METHODS))
    med = {}
    for s in SCEN:
        for m, _ in METHODS:
            med[(s, m)] = np.median([v[3] for k, v in R.items() if k[0] == s and k[1] == KEY[m]])
        print('    ' + f'{s:8s}' + ''.join(f'{med[(s, m)]:15.1f}' for m, _ in METHODS))
    for a, b in (('Memetic+PR', 'ILS-baseline'), ('Memetic+repair', 'ILS-baseline'), ('Memetic-LS', 'ILS-baseline'),
                 ('Memetic+PR', 'Memetic-LS'), ('Memetic+repair', 'Memetic-LS'), ('Memetic+PR', 'Memetic+repair'),
                 ('ILS+PR', 'ILS-baseline'), ('ILS+repair', 'ILS-baseline'), ('GA', 'ILS-baseline')):
        r = [med[(s, a)] / med[(s, b)] for s in SCEN]
        print(f'    {LB[a]} / {LB[b]}: {min(r):.2f}〜{max(r):.2f}（' + '，'.join(f'{s} {x:.2f}' for s, x in zip(SCEN, r)) + '）')

    print('\n[12] 重みごとの最終解の F（10 試行の中央値．小さいほど良い）と比較')
    pairs = (('ILS-baseline', 'Memetic-LS'), ('Memetic+repair', 'Memetic-LS'), ('Memetic+PR', 'Memetic-LS'),
             ('Memetic+repair', 'ILS-baseline'), ('Memetic+PR', 'ILS-baseline'))
    for a, b in pairs:
        print(f'\n  {LB[a]} 対 {LB[b]}：記号は Holm 補正後に有意で F が小さい側（a＝{LB[a]}，b＝{LB[b]}），－は有意差なし')
        print('    ' + f'{"シナリオ":8s}' + ''.join(f'{"λ=" + str(l):>7s}' for l in lams))
        table = {s: [] for s in SCEN}
        for lam in lams:
            ps, ds = [], []
            for s in SCEN:
                va = np.array([v[0] for k, v in R.items() if k[0] == s and k[1] == KEY[a] and k[2] == lam])
                vb = np.array([v[0] for k, v in R.items() if k[0] == s and k[1] == KEY[b] and k[2] == lam])
                ps.append(mwu_p(va, vb))
                ds.append(cliffs_delta(va, vb))
            for s, pa, d in zip(SCEN, holm(ps), ds):
                table[s].append('a' if (pa < 0.05 and d < 0) else ('b' if (pa < 0.05 and d > 0) else '－'))
        for s in SCEN:
            print('    ' + f'{s:8s}' + ''.join(f'{c:>7s}' for c in table[s]))
        for lam_i, lam in enumerate(lams):
            na = sum(table[s][lam_i] == 'a' for s in SCEN)
            nb = sum(table[s][lam_i] == 'b' for s in SCEN)
            print(f'    λ={lam}: a が小さい {na}，b が小さい {nb}')

    print('\n  最終解（MS, D）の最頻値（λ=0.9）')
    from collections import Counter
    for s in SCEN:
        cells = []
        for m in ('ILS-baseline', 'GA', 'Memetic-LS', 'Memetic+PR'):
            c = Counter((v[1], int(v[2])) for k, v in R.items() if k[0] == s and k[1] == KEY[m] and k[2] == 0.9)
            (ms, dd), n = c.most_common(1)[0]
            cells.append(f'{LB[m]} ({ms}, {dd})×{n}')
        print(f'    {s:8s}' + '；'.join(cells))


if __name__ == '__main__':
    import sys
    main()
    if '--raw' in sys.argv:
        main_raw()
