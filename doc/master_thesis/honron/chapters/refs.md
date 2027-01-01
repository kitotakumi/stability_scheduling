# 本論 参考文献リスト（キー → 書誌）

> 「>」で始まる行は本論に入れないメモ．
> 本文では `[@キー]`・`[@キー1; @キー2]` で引用し，Word に流し込むときに初出順の番号 [1]，[1, 2] に置き換える．
> 書式は予稿と同じ（著者, 題名, 誌名, 巻, 頁 (年).）．
> 書誌は公開の記録（DOI のあるものは Crossref）で確かめた（2026-12-23）．

## 再スケジューリング・安定性

- wu1993: Wu, S. D., Storer, R. H. and Chang, P.-C., One-machine rescheduling heuristics with efficiency and stability as criteria, Comput. Oper. Res., Vol. 20, pp. 1-14 (1993).
- hall2004: Hall, N. G. and Potts, C. N., Rescheduling for new orders, Oper. Res., Vol. 52, pp. 440-453 (2004).
- rangsaritratsamee2004: Rangsaritratsamee, R., Ferrell Jr, W. G. and Kurz, M. B., Dynamic rescheduling that simultaneously considers efficiency and stability, Comput. Ind. Eng., Vol. 46, pp. 1-15 (2004).
- zhang2013: Zhang, L., Gao, L. and Li, X., A hybrid genetic algorithm and tabu search for a multi-objective dynamic job shop scheduling problem, Int. J. Prod. Res., Vol. 51, pp. 3516-3531 (2013).
- fattahi2010: Fattahi, P. and Fallahi, A., Dynamic scheduling in flexible job shop systems by considering simultaneously efficiency and stability, CIRP J. Manuf. Sci. Technol., Vol. 2, pp. 114-123 (2010).
- pfeiffer2007: Pfeiffer, A., Kádár, B. and Monostori, L., Stability-oriented evaluation of rescheduling strategies, by using simulation, Comput. Ind., Vol. 58, pp. 630-643 (2007).
- katragjini2013: Katragjini, K., Vallada, E. and Ruiz, R., Flow shop rescheduling under different types of disruption, Int. J. Prod. Res., Vol. 51, pp. 780-797 (2013).
- valledor2022: Valledor, P., Gomez, A., Puente, J. and Fernandez, I., Solving rescheduling problems in dynamic permutation flow shop environments with multiple objectives using the hybrid dynamic non-dominated sorting genetic II algorithm, Mathematics, Vol. 10, Article 2395 (2022).
- luo2025: Luo, J., El Baz, D., Xue, R., Hu, J. and Shi, L., A fully parallel multi-objective genetic algorithm for optimization of flexible shop floor production performance and schedule stability under dynamic environments, Ann. Oper. Res., Vol. 351, pp. 489-524 (2025).
- bean1991: Bean, J. C., Birge, J. R., Mittenthal, J. and Noon, C. E., Matchup scheduling with multiple resources, release dates and disruptions, Oper. Res., Vol. 39, pp. 470-483 (1991).
- abumaizar1997: Abumaizar, R. J. and Svestka, J. A., Rescheduling job shops under random disruptions, Int. J. Prod. Res., Vol. 35, pp. 2065-2082 (1997).
- zakaria2012: Zakaria, Z. and Petrovic, S., Genetic algorithms for match-up rescheduling of the flexible manufacturing systems, Comput. Ind. Eng., Vol. 62, pp. 670-686 (2012).
- sun2026: Sun, R., Cheng, G., Ding, Q. and Zhao, X., Impact of optimization scope on solution quality and stability in dynamic flexible job shop rescheduling, Comput. Ind. Eng., Vol. 215, Article 111943 (2026).
- vieira2003: Vieira, G. E., Herrmann, J. W. and Lin, E., Rescheduling manufacturing systems: a framework of strategies, policies, and methods, J. Sched., Vol. 6, pp. 39-62 (2003).
- ouelhadj2009: Ouelhadj, D. and Petrovic, S., A survey of dynamic scheduling in manufacturing systems, J. Sched., Vol. 12, pp. 417-431 (2009).
- tanimizu2013: 谷水義隆, 小松悠介, 小澤知里, 岩村幸治, 杉村延広, 共進化遺伝的アルゴリズムを用いたリアクティブスケジューリング手法の拡張（オープンショップスケジューリング問題への適用と実験的評価）, 日本機械学会論文集 C 編, Vol. 79, pp. 2207-2220 (2013).
- andersson2006: Andersson, T., Solving the flight perturbation problem with meta heuristics, J. Heuristics, Vol. 12, pp. 37-53 (2006).

> ouelhadj2009 は「再スケジューリングには主にメタヒューリスティクスが用いられる」の根拠に使わない．zhang2013 の引用では，ouelhadj2009 は動的スケジューリングでメタヒューリスティクスを扱った研究は少ないと指摘している（原典は未確認）．予測リアクティブスケジューリングの定義と動的スケジューリングの分類の出典として使う．三つの分類（completely reactive，predictive-reactive，robust pro-active）は，これを引く Priore ら（AI EDAM, 2014）の序論の記述で確かめた．vieira2003 は著者の公開している原稿で確かめた．
> tanimizu2013 は，動的スケジューリングをローリング，リアルタイム，リアクティブに分ける文（緒言）と，ジョブ，リソース，オペレーションの定義（2・1）の出典として使う．J-STAGE で公開されている全文と書誌のページで確かめた．

## JSP とメタヒューリスティクス

- garey1976: Garey, M. R., Johnson, D. S. and Sethi, R., The complexity of flowshop and jobshop scheduling, Math. Oper. Res., Vol. 1, pp. 117-129 (1976).
- blum2003: Blum, C. and Roli, A., Metaheuristics in combinatorial optimization: overview and conceptual comparison, ACM Comput. Surv., Vol. 35, pp. 268-308 (2003).
- vanlaarhoven1992: van Laarhoven, P. J. M., Aarts, E. H. L. and Lenstra, J. K., Job shop scheduling by simulated annealing, Oper. Res., Vol. 40, pp. 113-125 (1992).
- nowicki1996: Nowicki, E. and Smutnicki, C., A fast taboo search algorithm for the job shop problem, Manage. Sci., Vol. 42, pp. 797-813 (1996).
- taillard1994: Taillard, É. D., Parallel taboo search techniques for the job shop scheduling problem, ORSA J. Comput., Vol. 6, pp. 108-117 (1994).
- lourenco1995: Lourenço, H. R., Job-shop scheduling: computational study of local search and large-step optimization methods, Eur. J. Oper. Res., Vol. 83, pp. 347-364 (1995).
- lourenco2019: Lourenço, H. R., Martin, O. C. and Stützle, T., Iterated local search: framework and applications, Handbook of Metaheuristics, 3rd ed., Springer, pp. 129-168 (2019).
- mladenovic1997: Mladenović, N. and Hansen, P., Variable neighborhood search, Comput. Oper. Res., Vol. 24, pp. 1097-1100 (1997).
- bierwirth1995: Bierwirth, C., A generalized permutation approach to job shop scheduling with genetic algorithms, OR Spektrum, Vol. 17, pp. 87-92 (1995).
- bierwirth1996: Bierwirth, C., Mattfeld, D. C. and Kopfer, H., On permutation representations for scheduling problems, Parallel Problem Solving from Nature—PPSN IV, LNCS 1141, Springer, pp. 310-318 (1996).
- giffler1960: Giffler, B. and Thompson, G. L., Algorithms for solving production-scheduling problems, Oper. Res., Vol. 8, pp. 487-503 (1960).
- neri2012: Neri, F. and Cotta, C., Memetic algorithms and memetic computing optimization: a literature review, Swarm Evol. Comput., Vol. 2, pp. 1-14 (2012).

> vanlaarhoven1992 は，JSP の定式化（3.1 節）の出典としても使う．著者らの公開している報告書（CWI Report OS-R8809，1988）の 1 節で確かめた．掲載版の全文は未確認．
> 4.1.1 項の「JSP の GA で一般的な active スケジュール」は，Mattfeld の著書 Evolutionary Search and the Job Shop の公開されている PDF で確かめた．Fang ら（1993）と Bierwirth（1995）が Giffler と Thompson の方法でデコードしていること，MS が最小のスケジュールの少なくとも 1 つは active であること，active のほうが semi-active より MS が小さくなりやすいことが書かれている（2026-12-30）．

## path relinking

- glover2000: Glover, F., Laguna, M. and Martí, R., Fundamentals of scatter search and path relinking, Control Cybern., Vol. 29, pp. 653-684 (2000).
- peng2015: Peng, B., Lü, Z. and Cheng, T. C. E., A tabu search/path relinking algorithm to solve the job shop scheduling problem, Comput. Oper. Res., Vol. 53, pp. 154-164 (2015).
- gonzalez2015: González, M. A., Vela, C. R. and Varela, R., Scatter search with path relinking for the flexible job shop scheduling problem, Eur. J. Oper. Res., Vol. 245, pp. 35-45 (2015).

## 多目的最適化と評価

- emmerich2018: Emmerich, M. T. M. and Deutz, A. H., A tutorial on multiobjective optimization: fundamentals and evolutionary methods, Nat. Comput., Vol. 17, pp. 585-609 (2018).
- audet2021: Audet, C., Bigeon, J., Cartier, D., Le Digabel, S. and Salomon, L., Performance indicators in multiobjective optimization, Eur. J. Oper. Res., Vol. 292, pp. 397-422 (2021).
- zhang2007: Zhang, Q. and Li, H., MOEA/D: a multiobjective evolutionary algorithm based on decomposition, IEEE Trans. Evol. Comput., Vol. 11, pp. 712-731 (2007).
- zitzler1999: Zitzler, E. and Thiele, L., Multiobjective evolutionary algorithms: a comparative case study and the strength Pareto approach, IEEE Trans. Evol. Comput., Vol. 3, pp. 257-271 (1999).
- marler2010: Marler, R. T. and Arora, J. S., The weighted sum method for multi-objective optimization: new insights, Struct. Multidiscip. Optim., Vol. 41, pp. 853-862 (2010).
- ishibuchi2020: Ishibuchi, H., Pang, L. M. and Shang, K., A new framework of evolutionary multi-objective algorithms with an unbounded external archive, Proc. 24th European Conf. on Artificial Intelligence (ECAI 2020), IOS Press, pp. 283-290 (2020).
- tanabe2024: Tanabe, R. and Li, K., Quality indicators for preference-based evolutionary multiobjective optimization using a reference point: a review and analysis, IEEE Trans. Evol. Comput., Vol. 28, pp. 1575-1589 (2024).
- mohammadi2013: Mohammadi, A., Omidvar, M. N. and Li, X., A new performance metric for user-preference based multi-objective evolutionary algorithms, Proc. 2013 IEEE Congress on Evolutionary Computation (CEC 2013), pp. 2825-2832 (2013).
- li2018: Li, K., Deb, K. and Yao, X., R-metric: evaluating the performance of preference-based evolutionary multiobjective optimization using reference points, IEEE Trans. Evol. Comput., Vol. 22, pp. 821-835 (2018).
- lopezibanez2014: López-Ibáñez, M. and Stützle, T., Automatically improving the anytime behaviour of optimisation algorithms, Eur. J. Oper. Res., Vol. 235, pp. 569-582 (2014).
- deb2002: Deb, K., Pratap, A., Agarwal, S. and Meyarivan, T., A fast and elitist multiobjective genetic algorithm: NSGA-II, IEEE Trans. Evol. Comput., Vol. 6, pp. 182-197 (2002).

## 実験（ベンチマーク問題・統計）

- fisher1963: Fisher, H. and Thompson, G. L., Probabilistic learning combinations of local job-shop scheduling rules, Industrial Scheduling, Prentice-Hall, pp. 225-251 (1963).
- lawrence1984: Lawrence, S., Resource constrained project scheduling: an experimental investigation of heuristic scheduling techniques (Supplement), Graduate School of Industrial Administration, Carnegie-Mellon University (1984).
- taillard1993: Taillard, E., Benchmarks for basic scheduling problems, Eur. J. Oper. Res., Vol. 64, pp. 278-285 (1993).
- mann1947: Mann, H. B. and Whitney, D. R., On a test of whether one of two random variables is stochastically larger than the other, Ann. Math. Stat., Vol. 18, pp. 50-60 (1947).
- holm1979: Holm, S., A simple sequentially rejective multiple test procedure, Scand. J. Stat., Vol. 6, pp. 65-70 (1979).
- cliff1993: Cliff, N., Dominance statistics: ordinal analyses to answer ordinal questions, Psychol. Bull., Vol. 114, pp. 494-509 (1993).
