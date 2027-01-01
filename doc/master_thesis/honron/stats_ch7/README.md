# stats_ch7：本論 第 7 章の数値を出すスクリプト

主実験（`experiments/core_comparison_v3/results/main_v1`）と掃引（`experiments/param_sweep_v1/results`）の記録から，第 7 章の数値を計算する．検定・Holm 補正・Cliff の δ・「最良に並ぶ」の基準は `../stats_ch6.py` の関数を使う（5.5 節と同じ）．raw の記録（git 管理外）を読むので，どのスクリプトも数分〜十数分かかる．

実行は SourceCode の仮想環境で `python -X utf8 <スクリプト>`．出力は標準出力．`*.pkl` は途中結果（git 管理外）．

| 節 | 数値 | スクリプト |
| --- | --- | --- |
| 7.1 | 表 7.1・本文の $p_{\mathrm{adj}}$・$\delta$・向上の割合・計算時間の比 | `experiments/core_comparison_v3/results/random_kick_control_matched/analysis_mt10.txt`・`analysis_la36S.txt` の値．$p$ 値を 2 シナリオで Holm 補正した（`stats_ch6.holm`）．深さの記録は同じフォルダの `*_repair_depth_pools.json` |
| 7.2 | 表 7.2 の $\rho$・$n\times m$・$\lvert\mathcal{O}_{\mathrm{opt}}\rvert$・改善の幅 | 表 5.1・表 5.3 の値（改善の幅 ＝ right-shift の MS － $\underline{MS}$） |
| 7.2 | 表 7.2 の相対差 | `../stats_ch6.py`（全域 HV の ILS 対 Memetic） |
| 7.2 | $\lambda=0$ の MS の中央値 | `weight_finals.py` の [1]（有意差は `../stats_ch6.py --raw` の [12]，表 6.8） |
| 7.3 | 表 7.3・表 7.4・$\delta$・最良に並ぶ数・最良値に対する割合 | `threshold_sensitivity.py` |
| 7.3 | 除外の決め方を変えた高安定 HV | `exclusion_check.py` |
| 7.4 | 表 7.6・計算時間の比・最良の選び方の計算時間と世代・Memetic＋PR の各設定と表 5.4 の値の設定（$n_{\mathrm{PR}}=3$）の比較 | `param_sweep.py` |
| 7.5 | 表 7.7 | `../stats_ch6.py --raw` の [11] |
| 6.3，7.5 | 演算子の適用の回数（入れ替える作業がない発動を除いた回数を含む）・PR の経路の長さ | `operator_stats.py` |
| 7.5 | 最終値の 99% に達する割合 $f$・最後の 2 割の増加（10% を超えた試行の数を含む） | `budget_union.py` |
| 7.5 | 計算時間の 8 割での検定と最良に並ぶ数 | `budget80_tests.py`（先に `threshold_sensitivity.py` を実行して `thr_sens.pkl` を作る） |
| 5.3，7.5 | 安定性誘導演算子を組み込んだ Memetic を Memetic の計算時間で打ち切った場合の高安定 HV と検定 | `equal_time.py` |
| 5.5 | 「最良に並ぶ」の基準を 95〜99% に変えた場合のシナリオの数 | `../stats_ch6.py` の [10b] |
| 6.6 | $\lambda=0.9$ で Memetic が返した解と $S_p$ の染色体をデコードした解の一致 | `weight_finals.py` の [2] |
| 6.6 | 最終解の $F$ が right-shift による修正の $F$ より大きい試行の数 | `weight_finals.py` の [3] |

照合：`threshold_sensitivity.py` の $P_{50}$ の高安定 HV と，`budget_union.py` の全予算の全域 HV は，解析結果の pkl（`analysis/_summary_data.pkl` の `highstab_hv_pt`・`union_hv_pt`）と一致する（全域 HV は la36M のみ最大 5.5×10⁻⁴ の差）．
