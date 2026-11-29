# APIEMS 2026 想定問答（英語版 v2）

対象のスライドは `APIEMS2026_presentation_v2.pptx`（本編 1〜25 枚目，予備 26〜36 枚目）です。
答えの中身は，論文（`doc/paper_apiems2026_v2/apiems2026_manuscript_v2_en.md`）と予備スライドにある事実と数値だけで書いています。

**この資料の読み方**
- ★ は聞かれやすい質問です。
- 各問は「英語の質問 → 要点（日本語）→ 英語の答え → 見せるスライド」の順です。
- 英語の答えは，そのまま声に出して言える長さにしています。$S_p$ は原稿と同じく「S p」と書きます。

---

## 質疑で使う決まり文句

| 場面 | 英語 |
|---|---|
| 質問を受けたとき | Thank you for the question. |
| 聞き取れなかった | Sorry, could you repeat the question, please? |
| ゆっくり言ってほしい | Could you say that again a little more slowly? |
| 質問の意味を確かめる | Let me make sure I understand. Are you asking whether …? |
| 予備スライドを見せる | I have a backup slide on this. |
| 調べていないことを聞かれた | We have not examined that yet. It is an important point, and we would like to study it in future work. |
| 答え終わったとき | Does that answer your question? |

---

## 1. 問題設定

### Q1 ★ Why do you measure stability by sequence deviation, not by start-time deviation?

**要点**：変化の測り方は開始時刻偏差と順序偏差の 2 つ。探索の移動がすべて順序の入れ替えで，MS とほぼ独立なので順序偏差を選んだ。開始時刻偏差での確認は今後の課題（限界 ii）。

> There are two ways to measure the change: start-time deviation and sequence deviation. We use sequence deviation for two reasons. All the moves in our search, the N5 neighborhood and the swap moves of the operators, change the order of operations. And sequence deviation is largely independent of the makespan. Checking the results with start-time deviation is future work.

**見せる**：予備 27 枚目

### Q2 ★ Why only a single operation delay? What about machine breakdowns or new jobs?

**要点**：作業遅延は作業の集合を変えず，順序の組み直しだけで対応できる。初期スケジュールの近くに保つという前提が最も自然に成り立つ外乱。ほかの外乱は今後の課題（限界 iii）。

> An operation delay does not change the set of operations, so it can be handled by re-sequencing alone. This is the disruption under which staying close to S p is most natural. Other disruptions, such as machine breakdowns or new job arrivals, are future work.

**見せる**：予備 27 枚目

### Q3 How is the rescheduling time decided, and what is fixed?

**要点**：$t_r$ は遅延が解消する時刻。それまでは $S_p$ の機械順序のまま右へずらして実行し，$t_r$ までに始まった作業は凍結。$t_r$ 以降の作業の機械ごとの順序だけが決定変数。

> The rescheduling time, t r, is the time at which the delay is resolved. Until then, the shop floor keeps the machine sequences of S p and shifts the operations to the right. Operations that have started by t r are fixed. Only the sequences of the operations after t r are decision variables.

**見せる**：予備 27 枚目

### Q4 ★ Why a weighted sum, and not a Pareto-based method such as NSGA-II?

**要点**：理由は 3 つ。実務では重みが事前に与えられる。この問題の先行研究も重み付き和。両構造に同じ目的と同じ演算子を持たせられ，統制比較に要る。凹部に届かない限界はあるが全手法で共通，訪問した解はすべて記録。NSGA-II は今後の課題。

> There are three reasons. First, in practice, the priority between efficiency and stability is given in advance as a weight. Second, prior studies on this problem also use a weighted sum. Third, it lets both search structures share the same objective and the same operators, which our controlled comparison needs. A weighted sum cannot reach concave parts of the front, but all methods share this, and we record every solution visited during the search. Testing NSGA-II is future work.

**見せる**：予備 28 枚目

### Q5 How should the weight λ be chosen in practice?

**要点**：重みは現場での変更コストの大きさを表し，意思決定者が事前に与える。重みを固定した 1 回の探索が，実務の 1 回の再スケジューリングに当たる。10 点の掃引でトレードオフ全体が見える。

> The weight expresses how costly schedule changes are on the shop floor, and the decision maker gives it in advance. One search with a fixed weight corresponds to one rescheduling in practice. Our sweep over ten weights shows the whole trade-off.

**見せる**：予備 28 枚目

---

## 2. 手法と比較の公平さ

### Q6 ★ Why ILS and Memetic? Why not tabu search, simulated annealing, or NSGA-II?

**要点**：ILS は摂動と局所探索が別の段階なので，局所探索と受理を変えずに演算子を摂動の段階に置ける。Memetic はこの問題の先行研究の標準。各構造を 1 手法で代表させたのは限界 v。

> In ILS, perturbation and local search are separate steps, so we could place the operators in the perturbation step without changing the local search or the acceptance. Memetic, a GA with local search, is the standard choice in prior work on this problem. Each structure is represented by one method, which is a limitation. Testing other methods is future work.

**見せる**：予備 29 枚目

### Q7 ★ Is the comparison fair? The budgets and the computation times differ.

**要点**：予算は ILS 3000 反復，Memetic 500 世代。壁時計で Memetic＋PR は ILS の 4.8〜9.4 倍かかる。ただ全手法の中央値の試行が予算の 70% 以内で最終 HV の 99% に達するので，差は予算不足によるものではない。

> The budgets are 3000 iterations for ILS and 500 generations for Memetic. In wall-clock time, Memetic with PR takes 4.8 to 9.4 times as long as ILS. But the median run of every method reaches 99 percent of its final HV within 70 percent of its budget. So the differences are not due to a short budget.

**見せる**：予備 36 枚目（計算時間），予備 32 枚目（設定）

### Q8 Memetic also has S p in its initial population. Why does it still fail near S p?

**要点**：$S_p$ は 50 個体の 1 つとして入れている。だが子は 2 つの親の交叉で作られ，$S_p$ からの小さな変化では表せない大きな移動になるので，$S_p$ の近くの解をほとんど作れない（仮説 1 の理由）。3 シナリオでは高安定領域に非劣解がほぼない。

> Yes, S p is one of the 50 individuals. But offspring are made by crossover between two parents, and this recombination makes large moves that cannot be expressed as small changes from S p. So Memetic can hardly generate solutions near S p. In three scenarios, it had almost no non-dominated solution in the high-stability region.

**見せる**：10 枚目（仮説），18 枚目（ta21L のフロント）

### Q9 Were the parameters tuned? Are the results sensitive to them?

**要点**：標準値に固定し，調整していない（交叉率 0.85・突然変異率 0.1・個体数 50 など）。2 シナリオで 11 軸を 1 つずつ上下に振ると，全域 HV の変化は +0.5〜2% で，手法間の差（+7〜54%）より 1 桁小さい。

> We fixed them at standard values and did not tune them, for example a crossover rate of 0.85, a mutation rate of 0.1, and a population of 50. In two scenarios, we varied 11 parameters one at a time. The overall HV changed by only 0.5 to 2 percent, an order of magnitude smaller than the differences among methods, 7 to 54 percent.

**見せる**：予備 32 枚目（設定），予備 36 枚目（感度）

### Q10 Why is the guiding solution of PR fixed to S p, and not to an elite solution?

**要点**：$S_p$ は順序偏差 $D$ を最小にする解なので，$S_p$ へ向かう移動は「$D$ を減らす」という一つの意味を持つ。その経路上には $D$ が小さく MS の損失も小さい解が期待でき，それが高安定領域の非劣解になる。

> S p minimizes the sequence deviation D, so moving toward S p has one clear meaning: reducing D. And on the path to S p, we can expect solutions with small D and only a small loss in makespan. These are exactly the solutions we want in the high-stability region.

**見せる**：予備 30 枚目

### Q11 ★ Is the gain from the operators just an effect of extra perturbation, not of the direction toward S p?

**要点**：2 シナリオ（mt10・la36S）で，強さをそろえて方向だけランダムにした対照を試した。ランダムな方向は向上の約 70% しか再現せず，高安定 HV で演算子に重なりなく及ばず，同じ高安定 HV に達するのに 1.7〜2.4 倍かかる。

> We checked this with a control experiment in two scenarios, mt10 and la36S. We kept the same strength but made the direction random. The random direction gave only about 70 percent of the gain, stayed below the operators with no overlap, and needed 1.7 to 2.4 times as long to reach the same high-stability HV. So the direction toward S p matters.

**見せる**：予備 36 枚目

### Q12 What is the difference between PR and PR-k? Which should we use?

**要点**：PR は $S_p$ までの経路を評価して最良の中間解を返すので 1 回が重い。PR-$k$ は $k$ 回だけ動かして局所探索をかける。Memetic では最終の HV は PR がわずかに上，AUC は軽い PR-$k$ が上（8 シナリオ中 6 で有意）。ILS では 3 指標とも差は 2% 以内。

> PR follows the path to S p and keeps the best intermediate solution, so each call is more expensive. PR-k moves only k steps and then applies local search. In Memetic, PR is slightly better in the final HV, while PR-k is better in AUC, in six of the eight scenarios, because each call is cheaper. In ILS, the two differ by at most 2 percent on all three metrics.

**見せる**：予備 33 枚目

### Q13 Why don't you compare with state-of-the-art methods?

**要点**：目的は最新手法に勝つことではなく，条件をそろえて探索構造と演算子の関係を切り分けること。そのため局所探索・目的関数・$S_p$ を両方で共通にしている。

> Our aim is not to beat state-of-the-art methods, but to isolate the effect of the search structure and the operators under controlled conditions. That is why both methods share the same local search, the same objective, and the same S p.

**見せる**：13 枚目（探索構造の比較）

---

## 3. 評価指標と統計

### Q14 ★ Why do you focus on the high-stability HV, rather than the HV of the whole front?

**要点**：変更コストが大きいときに要るのは $S_p$ の近くの解で，全域 HV ではそこでの差が埋もれる。全域 HV と AUC も別に報告している。

> When schedule changes are costly, the solutions needed are those close to S p. The HV of the whole front buries the differences in that region. So the high-stability HV is our main metric, and we also report the overall HV and the AUC.

**見せる**：6 枚目（着目点と評価指標）

### Q15 ★ How is the high-stability region defined? Doesn't it depend on the compared methods?

**要点**：全手法・全試行の非劣解を合わせ，$S_p$ に近い側の半分（$D$ の中央値 $P_{50}$ より小さい範囲）。比べる手法の集まりに依存するのはそのとおり。ただ境界を 33〜67 パーセンタイルに動かしても，仮説 1・2 の結論は変わらない（全シナリオで重なりなし）。

> It is the half of all non-dominated solutions that are closest to S p, pooled over all methods and trials. So yes, it depends on the pool of methods. But when we moved the boundary from the median to the 33rd or the 67th percentile, the conclusions for both hypotheses did not change.

**見せる**：予備 31 枚目（定義），予備 36 枚目（境界を動かした結果）

### Q16 Why are the solutions with D = 0 excluded from the HV?

**要点**：$S_p$ の機械順序を保った解（$D=0$）は，全手法が探索せずに得る。探索の良し悪しを何も表さないので除く。

> Every method obtains that solution without any search, simply by keeping the sequences of S p. It says nothing about the search, so we exclude it.

**見せる**：予備 31 枚目

### Q17 Are ten trials enough? Which tests did you use?

**要点**：各シナリオ・各手法 10 試行。両側の Mann–Whitney U 検定，効果量は Cliff's δ，8 シナリオにわたる同じ比較を Holm 補正。仮説 1・2 は全 8 シナリオで重なりなし（δ = 1.0）なので十分。有意水準の境目にある比較は n=10 では決まらない（限界 i）。

> We ran ten trials per method and scenario. We used two-sided Mann–Whitney U tests, Cliff's delta as the effect size, and Holm correction over the eight scenarios. For both hypotheses the differences are clear: every trial of one method exceeds every trial of the other in all eight scenarios. For comparisons near the significance level, ten trials are not enough, and we list this as a limitation.

**見せる**：15 枚目（検定の手順），予備 33 枚目

### Q18 How do you measure the speed of rise?

**要点**：論文では AUC（重みごとの HV の推移を対数時間で平均し，全重みで平均）で測る。対数時間なので序盤の立ち上がりを重く見る。ILS 系は 8 シナリオ中 6 で最良に並ぶ。AUC は本編の図（全重みの解を合わせた曲線）の面積とは一致しない。

> In the paper, we measure it by the AUC. For the search at each weight, we average the HV curve over log time, and then we average over the weights. Because the time axis is logarithmic, the early rise counts heavily. The ILS variants are level with the best AUC in six of the eight scenarios.

**見せる**：予備 31 枚目（定義），予備 35 枚目（全 8 シナリオの集計）

---

## 4. 結果の解釈と実務

### Q19 ★ Why do the operators barely help ILS?

**要点**：ILS は演算子なしで既に上限の近くにいるから。全シナリオで 7 手法のうち 3〜5 個が最良値から 2% 以内にあり，これが上限の帯。ILS は 6 シナリオで既に帯の中にいて，向上は帯の外だった残り 2 つだけ（中央値で約 6%）。効果を分けるのは構造の違いではなく，上限に達しているかどうか。

> Because ILS is already near the upper limit without the operators. In every scenario, three to five of the seven methods are within 2 percent of the best value, and this band is the upper limit reached by the compared methods. ILS is already in this band in six scenarios. It improves only in the other two, where it was below the band, by about 6 percent in the median. So the effect depends on whether the search has reached the upper limit, not on the structure itself.

**見せる**：20 枚目，予備 33 枚目

### Q20 ILS is better near S p. Then why is it not better in the overall HV?

**要点**：高安定 HV は $S_p$ の近くだけを，全域 HV はフロント全体を見ている。全域 HV で最良に並ぶのは，演算子を組み込んだ Memetic が 8 シナリオ中 7，ILS 系は 4（残り 4 つでは 5〜38% 下回る）。$S_p$ の近くで ILS が上でも，全体で上とは限らない。

> The high-stability HV looks only at the region near S p, while the overall HV looks at the whole front. In the overall HV, Memetic with the operators is level with the best in seven of the eight scenarios, while the ILS variants are level in only four. So ILS's lead near S p does not mean that it is better overall.

**見せる**：予備 35 枚目

### Q21 ★ Which method would you recommend in practice?

**要点**：何を重視するかで決まる。フロント全体の品質で，計算時間を許せるなら Memetic＋演算子。変更の少ない解を短い時間で得たいなら ILS。高安定領域の品質だけなら，ILS と Memetic＋演算子のどちらでもよい。

> It depends on what matters. For the quality of the whole front, when computation time is affordable, Memetic with the operators. For a schedule that changes little, within a short time, ILS. For the quality near S p alone, either ILS or Memetic with the operators.

**見せる**：23 枚目（まとめ）

### Q22 Is the computation time acceptable for real rescheduling?

**要点**：ILS は速い。たとえば ta21S で ILS は約 2.5 秒で最終値に達し，Memetic＋演算子は 6.6〜7.8 秒かかる。全体で Memetic＋PR は ILS の 4.8〜9.4 倍。時間が短い場面では ILS が安全。

> ILS is fast. For example, in ta21S, ILS reaches its final value in about 2.5 seconds, while Memetic with the operators needs 6.6 to 7.8 seconds. Overall, Memetic with PR takes 4.8 to 9.4 times as long as ILS. So when the time for rescheduling is short, ILS is the safer choice.

**見せる**：21 枚目，予備 34 枚目（ta21S の推移），予備 36 枚目

### Q23 Does the quality of S p affect the results?

**要点**：$S_p$ は各インスタンスで 500 世代の GA で作った。$S_p$ の最適化の度合いが結果に与える影響は調べておらず，限界 iv。

> S p was generated by a GA with 500 generations for each instance. We have not examined how the quality of S p affects the results; this is one of our limitations.

**見せる**：24 枚目（限界と今後の課題）

### Q24 Would the results hold for larger instances or other shop types?

**要点**：最大のインスタンスは ta21（20 ジョブ × 20 機械）。より大きいインスタンスや FJSP などは今後の課題。PR は 1 回あたり $S_p$ までの距離に比例して評価が増えるので，大きいインスタンスでは軽い PR-$k$ が向くと考えられる。

> Our largest instance is ta21, with 20 jobs and 20 machines. Larger instances and other shop types, such as the flexible job shop, are future work. For larger instances, each call of PR becomes more expensive as the solution gets farther from S p, so the cheaper PR-k may be preferable.

**見せる**：24 枚目（限界と今後の課題）
