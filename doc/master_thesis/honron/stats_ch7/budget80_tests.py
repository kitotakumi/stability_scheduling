# -*- coding: utf-8 -*-
"""計算時間の 8 割で打ち切った記録での検定（第 7 章 7.5 節）．全 21 組の手法の比較を 8 シナリオで行い，
全予算と判定が変わった比較を出す．先に threshold_sensitivity.py を実行して thr_sens.pkl を作っておく．"""
import pickle, importlib.util, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))   # SourceCode/
spec = importlib.util.spec_from_file_location('st6', os.path.join(SRC, 'doc', 'master_thesis', 'honron', 'stats_ch6.py'))
st6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(st6)
D = pickle.load(open(os.path.join(HERE, 'thr_sens.pkl'), 'rb'))   # threshold_sensitivity.py の出力
HS = D['hs']; SCEN = st6.SCEN
M = ['ils_baseline','ils_repair','ils_pr','ga','memetic_ls','memetic_repair','memetic_pr']
pairs = [(a, b) for i, a in enumerate(M) for b in M[i+1:]]
for lab, k80, k100 in (('高安定 HV', 'hs80', 50), ('全域 HV', 'un80', 'un100')):
    nchg = 0; ntot = 0; chg = []
    for a, b in pairs:
        sig = {}
        for kk in (k80, k100):
            ps = [st6.mwu_p(HS[s][kk][a], HS[s][kk][b]) for s in SCEN]
            ds = [st6.cliffs_delta(HS[s][kk][a], HS[s][kk][b]) for s in SCEN]
            adj = st6.holm(ps)
            sig[kk] = ['+' if (q < 0.05 and d > 0) else ('-' if (q < 0.05 and d < 0) else '.') for d, q in zip(ds, adj)]
        for s, x, y in zip(SCEN, sig[k80], sig[k100]):
            ntot += 1
            if x != y:
                nchg += 1; chg.append(f'{a} 対 {b} {s}: 8割 {x} / 全 {y}')
    print(f'{lab}: 全 {len(pairs)} 組 × 8 シナリオ = {ntot} のうち判定が変わったもの {nchg}')
    for c in chg: print('   ', c)

print('\n最良に並ぶ（中央値が 7 手法の最良の中央値の 98% 以上）シナリオの数（8 割／全予算）')
for lab, k80, k100 in (('高安定 HV', 'hs80', 50), ('全域 HV', 'un80', 'un100')):
    for kk, name in ((k80, '8 割'), (k100, '全予算')):
        cnt = {m: [] for m in M}
        for s in SCEN:
            med = {m: np.median(HS[s][kk][m]) for m in M}
            best = max(med.values())
            for m in M:
                if med[m] >= st6.NEAR_BEST * best:
                    cnt[m].append(s)
        print(f'  {lab} {name}: ' + '，'.join(f'{m} {len(v)}' for m, v in cnt.items()))
        if kk == 'un80' or kk == 'un100':
            print(f'      memetic_ls: {cnt["memetic_ls"]}')
