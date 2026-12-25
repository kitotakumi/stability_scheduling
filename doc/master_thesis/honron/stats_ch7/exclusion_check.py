# -*- coding: utf-8 -*-
"""除外の決め方の感度：GA・Memetic 系でも right-shift の解のみを除いた場合の高安定 HV（境界・正規化は主実験の P50・表 5.3 のまま）．"""
import glob, json, os, re, sys, pickle, importlib.util
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))   # SourceCode/
CV3 = os.path.join(SRC, "experiments", "core_comparison_v3")
sys.path.insert(0, CV3)
import analyze_v3 as A
spec = importlib.util.spec_from_file_location('st6', os.path.join(SRC, 'doc', 'master_thesis', 'honron', 'stats_ch6.py'))
st6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(st6)
MAIN = os.path.join(CV3, "results", "main_v1")
PROB = st6.PROB; SCEN = st6.SCEN
METHODS = ['ils_baseline', 'ils_repair', 'ils_pr', 'ga', 'memetic_ls', 'memetic_repair', 'memetic_pr']
PAT = re.compile(r'([a-z_]+)__w(\d\d)_(\d\d)__t(\d+)\.json$')

def one(s):
    runs, bl, rsr, spd = {}, {}, {}, {}
    for path in glob.glob(os.path.join(MAIN, PROB[s], 'raw', '*.json')):
        m = PAT.search(os.path.basename(path)); meth, t = m.group(1), int(m.group(4))
        d = json.load(open(path, encoding='utf-8'))
        runs[(meth, m.group(2), t)] = np.asarray(d.get('uea_points') or [], float).reshape(-1, 2)
        if meth not in bl:
            b = []
            if d.get('baseline') is not None: b.append(list(d['baseline']))
            if d.get('baseline_rsr') is not None and list(d['baseline_rsr']) not in b: b.append(list(d['baseline_rsr']))
            bl[meth] = b
            rsr[meth] = [list(d['baseline_rsr'])] if d.get('baseline_rsr') is not None else [list(d['baseline'])]
            spd[meth] = list(d['baseline']) if meth in ('ga', 'memetic_ls', 'memetic_repair', 'memetic_pr') else None
    # 主実験と同じ正規化と P50（本来の除外で）
    allp, stab = [], []
    for k, p in runs.items():
        q = A.filter_baselines(p, bl[k[0]]) if len(p) else p
        if len(q):
            allp.append(q); stab.extend(A.pareto_front(q)[:, 1].tolist())
    norm = A.make_norm(np.concatenate(allp)); p50 = float(np.percentile(stab, 50))
    out = {}
    for meth in METHODS:
        for mode in ('main', 'rsr'):
            b = bl[meth] if mode == 'main' else rsr[meth]
            vals = []
            for t in range(10):
                parts = [A.filter_baselines(p, b) for (mm, w, tt), p in runs.items() if mm == meth and tt == t and len(p)]
                parts = [p for p in parts if len(p)]
                pf = A.pareto_front(np.concatenate(parts)) if parts else np.zeros((0, 2))
                vals.append(A.region_hv(pf, 0.0, p50, 0.0, norm=norm)[0] if len(pf) else 0.0)
            out[(meth, mode)] = np.asarray(vals)
    return s, out, spd.get('memetic_ls'), p50

def main():
    with ProcessPoolExecutor(max_workers=4) as ex:
        R = list(ex.map(one, SCEN))
    H = {s: o for s, o, _, _ in R}
    print('S_p の染色体をデコードした解 (MS, D) と P50')
    for s, _, sp, p50 in R:
        print(f'  {s}: {sp}  P50={p50}')
    for a, b in (('ils_baseline', 'memetic_ls'), ('memetic_repair', 'memetic_ls'), ('memetic_pr', 'memetic_ls'),
                 ('memetic_repair', 'ils_baseline'), ('memetic_pr', 'ils_baseline')):
        for mode in ('main', 'rsr'):
            ps = [st6.mwu_p(H[s][(a, mode)], H[s][(b, mode)]) for s in SCEN]
            ds = [st6.cliffs_delta(H[s][(a, mode)], H[s][(b, mode)]) for s in SCEN]
            adj = st6.holm(ps)
            print(f'{a} 対 {b} [{mode}]: ' + '  '.join(f'{s}:{d:+.2f}({q:.3f})' for s, d, q in zip(SCEN, ds, adj)))
    print('\nMemetic の高安定 HV の中央値（除外を right-shift のみにした場合 / 主実験）と 0 の試行の数')
    for s in SCEN:
        v1, v0 = H[s][('memetic_ls', 'rsr')], H[s][('memetic_ls', 'main')]
        print(f'  {s}: mem_rsr={np.median(v1):.6f} mem_main={np.median(v0):.6f} ils={np.median(H[s][("ils_baseline","main")]):.6f} ratio={np.median(H[s][("ils_baseline","main")])/max(np.median(v1),1e-12):.4f}')
main() if __name__ == '__main__' else None
