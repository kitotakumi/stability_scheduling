# -*- coding: utf-8 -*-
"""計算時間を揃えた場合の仮説 2 の比較（第 5 章 5.3 節・第 7 章 7.5 節）．

安定性誘導演算子を組み込んだ Memetic の各実行を，同じ λ・同じ試行番号の Memetic の計算時間で打ち切り，
その時刻までに記録した解の高安定 HV を，Memetic（打ち切らない）と比べる．
除外・正規化の基準値・境界 P50 は主実験のもの（表 5.3），検定は stats_ch6.py と同じ（5.5 節）．
"""
import glob
import importlib.util
import json
import os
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
PROB, SCEN = st6.PROB, st6.SCEN
PAT = re.compile(r'([a-z_]+)__w(\d\d)_(\d\d)__t(\d+)\.json$')
OPS = (('memetic_repair', 'Memetic＋PR-k'), ('memetic_pr', 'Memetic＋PR'))


def analyze(s):
    runs, bl = {}, {}
    for path in glob.glob(os.path.join(MAIN, PROB[s], 'raw', '*.json')):
        m = PAT.search(os.path.basename(path))
        meth, lam, t = m.group(1), m.group(3), int(m.group(4))
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        if meth not in bl:
            b = []
            if d.get('baseline') is not None:
                b.append(list(d['baseline']))
            if d.get('baseline_rsr') is not None and list(d['baseline_rsr']) not in b:
                b.append(list(d['baseline_rsr']))
            bl[meth] = b
        pts = np.asarray(d.get('uea_points') or [], float).reshape(-1, 2)
        ts = np.asarray(d.get('uea_points_t') or [], float)
        keep = np.ones(len(pts), bool)
        for bb in bl[meth]:
            keep &= ~((pts[:, 0] >= bb[0] - 1e-9) & (pts[:, 1] >= bb[1] - 1e-9))
        runs[(meth, lam, t)] = (pts[keep], ts[keep], float(d['convergence']['total_cpu_time']))
    lams = sorted({k[1] for k in runs})
    assert len(lams) == 10 and len(runs) == 700
    norm = A.make_norm(np.concatenate([p for p, _, _ in runs.values() if len(p)]))
    stab = [x for p, _, _ in runs.values() if len(p) for x in A.pareto_front(p)[:, 1].tolist()]
    p50 = float(np.percentile(stab, 50))

    def hs(parts):
        parts = [p for p in parts if len(p)]
        if not parts:
            return 0.0
        return A.region_hv(A.pareto_front(np.concatenate(parts)), 0.0, p50, 0.0, norm=norm)[0]

    out = {'memetic_ls': np.asarray([hs([runs[('memetic_ls', w, t)][0] for w in lams]) for t in range(10)])}
    for m, _ in OPS:
        v = []
        for t in range(10):
            parts = []
            for w in lams:
                p, ts, _ = runs[(m, w, t)]
                parts.append(p[ts <= runs[('memetic_ls', w, t)][2]])
            v.append(hs(parts))
        out[m] = np.asarray(v)
    return s, out


def main():
    with ProcessPoolExecutor(max_workers=3) as ex:
        H = dict(ex.map(analyze, SCEN))
    print('Memetic の計算時間で打ち切った場合の高安定 HV（10 試行の中央値）と，Memetic との比較（Cliff の δ，Holm 補正後の p）')
    for m, lb in OPS:
        ps = [st6.mwu_p(H[s][m], H[s]['memetic_ls']) for s in SCEN]
        ds = [st6.cliffs_delta(H[s][m], H[s]['memetic_ls']) for s in SCEN]
        for s, d, q in zip(SCEN, ds, st6.holm(ps)):
            print(f'  {lb:14s} {s:6s} {np.median(H[s][m]):.4f}  Memetic {np.median(H[s]["memetic_ls"]):.4f}  δ={d:+.2f}  p_adj={q:.4f}')


if __name__ == '__main__':
    main()
