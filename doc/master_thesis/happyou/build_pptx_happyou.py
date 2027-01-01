# -*- coding: utf-8 -*-
"""修士論文審査会（2027-02-01・発表 12 分＋質疑 7 分）の発表スライドを生成する。

構成は APIEMS 2026 の英語版 v2（doc/presentation_materials/build_pptx_en_v2.py・約 12 分）と同じにし，文字は日本語で
組む。日本語の文と組み方は JIMA2026 秋 v2（build_pptx_v2.py）のスライド関数をそのまま使い，英語版 v2 で変えた
箇所だけを日本語で置き換える。発表の資料の側のスクリプトと出力は変えない。

JIMA2026 秋 v2 からの変更（英語版 v2 と同じ変更）:
  - 本文を短くする（外乱と再スケジューリング・研究の出発点・3 つの課題・問題設定・提案手法の通常の PR との違い・
    Pareto フロント・高安定 HV）
  - Pareto フロントと HV・目的と評価指標：段落の文を，「● 見出し：句」の項目に組み直す（このファイルの関数）
  - 仮説：主張を太字で先に書き，理由は字下げした一段小さい「－ 」の行で添える
  - 比較する手法と仮説の判定・実験設定：本編では参考の GA（局所探索なし）を挙げない（GA の結果は予備にだけ出る）
  - 高安定 HV：安定性誘導演算子の効果：Memetic が 8 シナリオ中 7 つで ILS と同程度以上になることを足し，ILS の向上の
    Holm 補正後の有意性は図の下の注に書く
  - 追加の評価：AUC を説明するスライドを置かず，全域 HV の推移（ta21S・ta21L・la36S・la36L）の 1 枚にする
    （AUC による全 8 シナリオの集計と AUC の定義は予備）。3 章の章扉の項目もこれに合わせる
  - 予備の評価指標の詳細：AUC の項目で文献（López-Ibáñez & Stützle）を引く
英語版 v2 で英語のために変えた箇所（H1/H2 の札・Segoe UI・ILS を選んだ理由の「PR」・英語の行の長さでの改行など）は，
JIMA2026 秋 v2 のままにする。

予稿（doc/master_thesis/yokou/yokou.md）に合わせた箇所:
  - 1 章の話の順：求められる解 → 目的 → 高安定 HV → 対象と 2 つの探索構造 → 先行研究（多点探索に集中）→ 3 つの課題 →
    特殊性 → 優劣への影響の問い → 仮説（統制比較と安定性誘導演算子はここで言う）。そのため，目的を「目的と評価指標」に書き，
    探索構造の説明を特殊性のスライドから分けて先行研究の前に置き，特殊性を 3 つの課題の後に移す
  - 表紙：題目・所属・学籍番号・氏名・指導教員
  - 用語：予測リアクティブスケジューリング，正規化，有意水準，試行（10 点全ての重みの探索を 1 試行とする）。
    安定性誘導演算子は「演算子」と略さない（交叉・突然変異も演算子なので区別がつかない）。図の中の文字も同じ
  - 研究の出発点：探索せずに得られるのは，S_p の処理順序を保った解
  - 先行研究：Fattahi & Fallahi (2010) を挙げず，文献の番号を詰める
  - 3 つの課題：手法の比較に使われる指標と，範囲を限定するアプローチでの安定性の扱い。課題 1 は特殊性より前に出るので
    S_p の存在に触れない
  - 比較する探索構造：揃えるもの（局所探索と目的関数）と，どちらにも与えるもの（S_p）を分けて書く
  - ta21L の Pareto フロントの (a)：安定性誘導演算子なしの Memetic は高安定領域のうち境界付近にしか解がなく，その解も MS で ILS に劣る
  - 限界：4 項目
  - 実験設定の「妥当性」と予備の結論の妥当性：境界，計算時間，パラメータ，無作為な方向の対照実験（k の値を揃える）
  - 予備の問題設定の根拠：再スケジューリング時刻は遅延した作業が完了する時刻．順序偏差は MS と連動しにくい
  - 予備の重み付き和：単点探索と多点探索に同じ比べ方を適用できることを，用いる理由とする
  - 予備の評価指標の詳細・手法のパラメータ：評価から除く解と，記録する解
  - 予備の結果の補足：PR と PR-k の差（有意差があるのは全域 HV で 2，高安定 HV で 1 シナリオのみ）
本論（doc/master_thesis/honron/chapters/）に合わせた箇所（予稿に書いていないこと）:
  - 予備の安定性誘導演算子の設計：全候補を評価する選び方の計算時間（7.4 節）
  - 予備の評価指標の詳細：高安定 HV の参照点（5.4.3 項）
  - 予備の手法のパラメータ：染色体のデコードは挿入型（4.1.1 項）
  - 予備の結論の妥当性：計算時間の 8 割の時点で打ち切った場合の判定（7.5 節）

前提:  python make_figures_happyou.py を先に実行（figures/ に全域 HV の推移と ta21L の Pareto フロントの図を生成）。
       ほかの図は発表の資料の図（doc/presentation_materials/assets/ の日本語版）を使う。
再生成:  python build_pptx_happyou.py          （pptx と，氏名のファイル名の PDF も書き出す．PDF 不要なら --no-pdf）
"""
import inspect
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
TALK = os.path.normpath(os.path.join(HERE, "..", "..", "presentation_materials"))
FIG = os.path.join(HERE, "figures")
sys.path.insert(0, TALK)

from pptx.dml.color import RGBColor   # noqa: E402
from pptx.enum.text import MSO_ANCHOR   # noqa: E402
from pptx.util import Inches, Pt   # noqa: E402

import build_pptx as B      # noqa: E402
import build_pptx_v2 as V2  # noqa: E402  import すると JIMA2026 秋 v2 の差し替えが B に当たる
from build_pptx import ML, CW, SW, SH, TOP, BOT, FS_BODY, FS_HEAD, FS_IN, FS_NOTE   # noqa: E402

B.OUT = os.path.join(HERE, "happyou.pptx")
PDF = os.path.join(HERE, "鬼頭拓海.pdf")   # 配る PDF は氏名のファイル名にする

# このフォルダの図（発表の図の名前 → figures/ の名前）と，組むたびに作る数式の画像は figures/ に置く（発表の資料の図の
# フォルダには書かない）
LOCAL_FIGS = {"anytime4.png": "anytime4.png", "front_ta21L_v2.png": "front_ta21L.png", "anytime.png": "anytime.png"}
_asset_talk = B.asset


def _asset(name):
    if name in LOCAL_FIGS or name.startswith("eq_"):
        return os.path.join(FIG, LOCAL_FIGS.get(name, name))
    return _asset_talk(name)


B.asset = _asset


# ================================================================ 文字列定数の置き換え

def _rewrite(fn, pairs):
    """関数 fn のコードの文字列定数（docstring を除く）に，(置き換え元, 置き換え先) を当てる。置き換え元が文字列なら
    定数の中の部分文字列を置き換え，タプルなら同じタプルの定数をまるごと置き換える（行の数を変えるとき）。
    小数なら同じ値の定数を置き換える（箱の大きさを変えるとき）。
    関数そのものを書き換えるので，B と V2 のどちらから呼ばれても置き換えた文で組まれる。
    置き換え元がちょうど 1 回ずつ現れなければ止める（元の文言が変わったときに黙って素通りしないように）。"""
    hits = [0] * len(pairs)

    def rep(c):
        if isinstance(c, str):
            for i, (old, new) in enumerate(pairs):
                if isinstance(old, str) and old in c:
                    hits[i] += c.count(old)
                    c = c.replace(old, new)
            return c
        if isinstance(c, tuple):
            for i, (old, new) in enumerate(pairs):
                if isinstance(old, tuple) and c == old:
                    hits[i] += 1
                    return new
            return tuple(rep(e) for e in c)
        if isinstance(c, float):
            for i, (old, new) in enumerate(pairs):
                if isinstance(old, float) and c == old:
                    hits[i] += 1
                    return new
            return c
        if isinstance(c, types.CodeType):   # 入れ子の関数
            return c.replace(co_consts=tuple(rep(e) for e in c.co_consts))
        return c

    co = fn.__code__
    consts = [c if (i == 0 and fn.__doc__ is not None and c == fn.__doc__) else rep(c)
              for i, c in enumerate(co.co_consts)]
    fn.__code__ = co.replace(co_consts=tuple(consts))
    bad = [(old, n) for (old, _new), n in zip(pairs, hits) if n != 1]
    if bad:
        raise RuntimeError(f"_rewrite({fn.__name__}): 置き換え元が 1 回ずつ現れない: {bad}")


# ================================================================ 参考文献：引かない文献を除き，番号を詰める

DROPPED_REF = "Fattahi & Fallahi (2010)"   # 予稿の参考文献にない
_kept = [n for n in sorted(B.REFS) if B.REFS[n][0] != DROPPED_REF]
if len(_kept) != len(B.REFS) - 1:
    raise RuntimeError(f"参考文献に「{DROPPED_REF}」が 1 件でない")
RENUM = {old: new for new, old in enumerate(_kept, 1)}   # 発表の資料の番号 → このスライドの番号
B.REFS = {RENUM[n]: B.REFS[n] for n in _kept}
B.RELATED = [(head, [r for r in refs if r[0] != DROPPED_REF], common) for head, refs, common in B.RELATED]


def _renumbered(fn, i):
    """fn の i 番目の引数（文献番号のリスト）を，このスライドの番号に直してから呼ぶ。コードの中の番号（このファイルの
    [[5]] などを含む）は発表の資料の番号のままにし，出すときに直す。除いた文献を引いていれば KeyError で止まる。"""
    def wrapped(*args):
        args = list(args)
        args[i] = [RENUM[n] for n in args[i]]
        return fn(*args)
    wrapped.__name__ = fn.__name__
    return wrapped


B._cite_text = _renumbered(B._cite_text, 0)   # 文中の [n]
B._cite_note = _renumbered(B._cite_note, 1)   # スライドの下の出典


# ================================================================ 本文の置き換え

# ---------------------------------------------------------------- 1 章
_rewrite(B.s_intro, [
    # 要点の文（メモ欄）を先に置き換える（見出しの文字列を含むため）
    ("を修正する（予測リアクティブ再スケジューリング）", "を修正する（予測リアクティブスケジューリング）"),
    ("予測リアクティブ再スケジューリング", "予測リアクティブスケジューリング"),
    ("製造現場では，機械故障や\n作業遅延などにより，\nスケジュール通りに作業を\n実行できないことがある",
     "機械故障や作業遅延などで\nスケジュール通りに作業を\n実行できない"),
    (("外乱が起きたら，外乱前の", "スケジュール（**初期スケジュール $S_p$**）", "を修正する"),
     ("外乱前のスケジュール", "（**初期スケジュール $S_p$**）を修正する")),
])
_rewrite(B.s_gaps, [
    # 課題は特殊性より前に出すので，課題 1 では S_p の存在に触れない。単点探索の手法と比べた研究はあるので
    # （Zhang ら．本論の表 2.1），「条件を揃えて」を付ける
    ("$S_p$ の存在が単点探索と多点探索の優劣に与える影響は，\n分析されていない",
     "単点探索と多点探索の優劣は，\n条件を揃えて**分析されていない**"),
    ("比較は少数の重みでのスカラー値や，Pareto フロント全体の\nHV で行われ，安定性の高い解の品質は\n詳細に分析されていない",
     "比較は少数の重みでのスカラー値や，\nPareto フロント全体の指標で行われる\n"
     "→ 安定性の高い解の品質は**詳しく分析されていない**"),
    ("**範囲を限定する**：安定性は探索空間の制限にだけ入る", "**範囲を限定する**：安定性は主に探索空間の制限に入る"),
    ("→ どちらも，安定性の高い解を作り出す操作を持たない", "→ **どちらも，安定性の高い解を作り出す操作を持たない**"),
])
# 仮説：主張（判定のスライドと同じ文）を太字で先に書き，理由を「－ 」の行で添える（字下げと大きさは _indent_reasons）
_rewrite(B.s_hypotheses, [
    ("交叉で 2 親の染色体を組み替える**多点探索**は，\n$S_p$ からの小さな変更では表せない飛躍を伴う．\n"
     "そのため，$S_p$ を初期解として少しずつ変更する\n**単点探索**のほうが，**高安定 HV が大きい**",
     "**単点探索のほうが，多点探索より**\v**高安定 HV が大きい**\n"
     "－ 単点探索は $S_p$ を少しずつ変更するが，\v多点探索は交叉で一度に大きく変更するため，\v"
     "高安定領域の解をほとんど生成できない"),
    ("多点探索に，解を $S_p$ に近づける移動\n（**安定性誘導演算子**）を組み込めば，\n"
     "その経路上に変更量の小さい解が現れるため，\n**多点探索の高安定 HV は向上する**",
     "**安定性誘導演算子を組み込めば，**\v**多点探索の高安定 HV は向上する**\n"
     "－ 安定性誘導演算子は解を $S_p$ に近づけ，\vその経路上に変更量の小さい解が現れる"),
    ("探索構造と演算子の関係を切り分けること", "探索構造と安定性誘導演算子の影響を切り分けること"),
    (1.85, 2.0),   # 箱の高さ（理由が 3 行の仮説 1 にも上下のゆとりを取る。その分だけ下の図が小さくなる）
])

# ---------------------------------------------------------------- 2 章
_rewrite(B.s_problem, [
    ("再スケジューリング時刻 $t_r$ より前に開始した作業は\n凍結し，以降の作業集合 $O_{opt}$ の**機械ごとの処理順序**\n"
     "を決定変数とする",
     "決定変数：再スケジューリング時刻以降の\n**機械ごとの処理順序**"),
    ("二目的（$MS$, $D$）は重み付き和 $F$ にまとめ，重み $λ$ を\n生産効率重視から安定性重視まで掃引し，得られた\n"
     "全非劣解の HV で評価する",
     "$MS$ と $D$ を重み付き和 $F$ にまとめ，重み $λ$ を掃引\n→ 得られた全非劣解を HV で評価する"),
])
_rewrite(B.s_structures, [
    ("演算子を摂動に組み込める", "安定性誘導演算子を摂動に組み込める"),
    ("探索構造の差だけを比較するため，局所探索（N5 近傍[[17]]）・目的関数 $F$・初期解 $S_p$ を両者で揃える",
     "探索構造を比較するため，局所探索（N5 近傍[[17]]）と目的関数 $F$ を揃え，どちらにも $S_p$ を与える"),
])
_rewrite(B.s_design, [
    ("仮説 2 は Memetic と演算子を組み込んだ", "仮説 2 は Memetic と安定性誘導演算子を組み込んだ"),   # ノート
    ("両側 Mann–Whitney の $U$ 検定．", "有意水準 5% の両側 Mann–Whitney $U$ 検定．"),
])
# 通常の PR との違い。V2 は本文の一部を組むときに置き換える関数で元の関数を包んでいるので，包まれた元の関数に当てる
# （V2 が置き換える文はここでは変えない）
_rewrite(inspect.getclosurevars(V2._s_operators_v2).nonlocals["fn"], [
    ("探索中に得た良い解どうしを結び，その間に現れるより良い解を探す[[18,19]]",
     "2 つの良い解を結び，その間でより良い解を探す[[18,19]]"),
    ("**現在解と $S_p$ を結ぶ** → 解を $S_p$ に近づける操作になる", "**現在解と $S_p$ を結ぶ** → 解を $S_p$ に近づける"),
])

# ---------------------------------------------------------------- 3 章
_rewrite(V2.s_setup, [
    ("ILS 系 3000 反復，GA・Memetic 系 500 世代", "ILS 系 3000 反復，Memetic 系 500 世代"),
    ("各手法・各重みで 10 試行（全乱数シード固定）", "10 点全ての探索を 1 試行とし，各手法で 10 試行（全乱数シード固定）"),
    ("**妥当性**：高安定領域の境界・パラメータを変えても，結論は変わらない",
     "**妥当性**：高安定領域の境界を変えても，仮説の判定は変わらない\n"
     "主なパラメータを変えても，用いた値より有意に良い値はない"),
    (0.5, 0.75),   # 表の下の注の位置（妥当性の項目が 2 行になった分だけ下げる）
])
_rewrite(V2.s_front, [
    ("ta21L では，演算子なしの Memetic は高安定領域にほとんど入らず，PR を組み込むと演算子なしの ILS と重なる",
     "ta21L では，安定性誘導演算子なしの Memetic は高安定領域の境界付近にしか解がなく，PR を組み込むと ILS と重なるまで向上する"),
    ("(a) 演算子なし：Memetic は高安定領域にほとんど入らず，入った解も $MS$ で ILS に劣る",
     "(a) 安定性誘導演算子なし：Memetic は高安定領域のうち境界付近にしか解がなく，\nその解も $MS$ で ILS に劣る"),
    ("(b) PR を組み込む：Memetic も高安定領域に広がり，演算子なしの ILS（薄い橙）と重なる",
     "(b) PR を組み込む：Memetic のフロントは ILS と重なるまで向上し，ILS の向上はわずか"),
    (12.0, 11.3), (0.25, 0.2),   # 図の幅と，図の下の間隔（(a) の項目が 2 行になった分だけ詰める）
])
# V2 は本文の一部を組むときに置き換える関数で元の関数を包んでいるので，包まれた元の関数に当てる
_rewrite(inspect.getclosurevars(V2._s_highstab_v2).nonlocals["fn"], [
    ("演算子なしで ILS > Memetic", "安定性誘導演算子なしで ILS > Memetic"),
    ("演算子を組み込んだ Memetic > Memetic（", "安定性誘導演算子を組み込んだ Memetic > Memetic\n（"),
    (0.55, 0.47),   # 2 つの項目の位置（仮説 2 の項目が 2 行になった分だけ上げる）
])
_rewrite(V2.s_band, [
    ("**Memetic**：演算子を組み込むと，最良値の 0〜48% から 90〜100% まで大幅に向上",
     "**Memetic**：安定性誘導演算子を組み込むと，最良値の 0〜48% から 90〜100% まで向上し，\n"
     "8 シナリオ中 7 つで ILS と同程度以上になる"),
    ("**ILS**：演算子なしで，8 シナリオ中 6 つがすでに最良値の 98.5% 以上．\n"
     "最良値に届いていなかった la36L・ta21L だけ，演算子で向上（94% → 100%）．\nHolm 補正後も有意なのは ta21L",
     "**ILS**：安定性誘導演算子なしで，8 シナリオ中 6 つがすでに最良値の 98.5% 以上．\n"
     "向上したのは残る 2 シナリオのみ（94% → 100%）"),   # Holm 補正の結果は図の下の注（_holm_note）
    ("→ 演算子の効果は，**探索構造だけでは最良値に届かない場合に，その差を埋める形で現れる**",
     "→ 安定性誘導演算子の効果は，**組み込まない状態で最良値に達しない場合にのみ現れる**"),
    ("高安定 HV の比較：演算子の効果", "高安定 HV の比較：安定性誘導演算子の効果"),
    ("演算子を組み込むと両構造とも", "安定性誘導演算子を組み込むと両構造とも"),   # ノート
])

# ---------------------------------------------------------------- 4 章
_rewrite(B.s_limits, [
    (("(i) $p$ が有意水準に近い比較は，$n$ = 10 では決着していない",
      "(ii) 安定性を開始時刻偏差で測る場合の妥当性は検証していない",
      "(iii) 外乱は単一作業の遅延に限る",
      "(iv) 初期スケジュール $S_p$ の最適化の程度が結果に与える影響は検証していない",
      "(v) 各探索構造の代表は 1 手法ずつである"),
     ("(i) $p$ が有意水準に近い比較は，10 試行では決着していない",
      "(ii) 安定性を開始時刻偏差で測る場合の妥当性は検証していない",
      "(iii) 外乱は単一作業の遅延に限る",
      "(iv) 各探索構造の代表は 1 手法ずつである")),
    # 限界が 4 項目になった分だけ，今後の課題（見出しと項目）を上げる
    (4.0, 3.8),
    (4.47, 4.27),
])

# ---------------------------------------------------------------- 予備
_rewrite(B.s_backup_problem, [
    ("**再スケジューリング時刻 $t_r$**：遅延の解消時刻．", "**再スケジューリング時刻 $t_r$**：遅延した作業が完了する時刻．"),
    ("および $MS$ との独立性が高いことから，", "および $MS$ と連動しにくいことから，"),
])
_rewrite(B.s_backup_scalar, [
    ("は min-max 正規化値．", "は正規化した値．"),
    ("Rangsaritratsamee ら (2004)・Zhang ら (2013)・Fattahi & Fallahi (2010) も，"
     "生産効率と安定性を重みで 1 つのスカラーにまとめる",
     "Rangsaritratsamee ら (2004)・Zhang ら (2013) も，生産効率と安定性の重み付き和を目的関数とする"),
    ("**統制比較の共通基盤**：単点探索と多点探索に同じ目的 $F$ を共有させ，同じ安定性誘導演算子を"
     "変更なしで組み込める → 構造間で条件を揃えて比較できる",
     "**統制比較の共通基盤**：任意の 2 つの解の優劣が $F$ で決まるため，単点探索と多点探索に同じ比べ方を"
     "適用できる（NSGA-II 系の手法は解の優劣を集団の中で決めるため，単点探索に適用できない）"),
])
_rewrite(B.s_backup_why, [
    ("先行研究（Rangsaritratsamee ら 2004，Fattahi & Fallahi 2010）で用いられる，",
     "先行研究（Rangsaritratsamee ら 2004，Zhang ら 2013）で用いられる，"),
])
_rewrite(B.s_backup_operator, [
    ("予備実験では全域 HV が約 +1% 増えるのに対し，最大で約 8 倍の時間を要したため採らない",
     "予備実験では，la21 での全域 HV の向上が 1% 未満であるのに対し，計算時間は la21 で 2.9 倍になり，"
     "la36L では 1 回の実行に 3.3〜9.9 時間を要したため採らない"),
])
_rewrite(B.s_backup_metrics, [
    ("**共通**：各シナリオで [0, 1]² に正規化し，参照点 (1.1, 1.1) で算出する．$D$ = 0 の解（$S_p$）は除く",
     "**共通**：各シナリオで [0, 1]² に正規化する．参照点は (1.1, 1.1) とし，高安定 HV では $D$ の座標を $P_{θ}$ の "
     "1.02 倍とする．探索せずに得る解（$S_p$ の処理順序を保った $D$ = 0 の解など）は除く"),
    ("**AUC**：時間窓は各重みで全手法共通", "**AUC**[[20]]：時間窓は各重みで全手法共通"),
])
_rewrite(B.s_backup_params, [
    ("operation-based 表現，GT 法でデコード．", "operation-based 表現，挿入型デコード．"),
    ("選択の前に生成した全解から非劣解を保存（両構造で記録点を揃える）",
     "局所探索の前後の解と安定性誘導演算子の出力を記録し，その非劣解を評価する（両構造で記録点を揃える）"),
    ("演算子（Memetic 系）", "安定性誘導演算子\n（Memetic 系）"),
    ("演算子（ILS 系）", "安定性誘導演算子\n（ILS 系）"),
])
_rewrite(V2._s_backup_results_v1, [
    ("ILS で演算子により有意に", "ILS で安定性誘導演算子により有意に"),
    ("Memetic では全域 HV・高安定 HV は PR がわずかに上回り（有意差は各 2 シナリオ），"
     "AUC は 1 回の計算が軽い PR-$k$ が 8 シナリオ中 6 つで有意に上回る",
     "Memetic では，有意差があるのは全域 HV で 2，高安定 HV で 1 シナリオのみで（いずれも PR が高い），"
     "AUC は 1 回あたりの計算量が少ない PR-$k$ が 8 シナリオ中 6 つで有意に上回る"),
])
_rewrite(V2._s_anytime_v1, [   # 予備の代表 2 シナリオの推移（本編の全域 HV の推移は，このファイルの s_anytime）
    ("ta21S：演算子を組み込んだ Memetic も", "ta21S：Memetic＋PR-$k$，Memetic＋PR も"),
    ("到達値は演算子を組み込んだ Memetic が最大", "到達値は Memetic＋PR-$k$，Memetic＋PR が最大"),
    ("到達した全域 HV は演算子を組み込んだ", "到達した全域 HV は安定性誘導演算子を組み込んだ"),
])
_rewrite(V2._s_union_auc_v1, [
    ("Memetic＋演算子は 7 シナリオで最良に並ぶ", "Memetic＋安定性誘導演算子は\n7 シナリオで最良に並ぶ"),
    ("演算子は Memetic の全域 HV を\n", "安定性誘導演算子は Memetic の全域 HV を\n"),
    ("Memetic では演算子が各個体に発動して\n計算時間が増え，", "Memetic では安定性誘導演算子が各個体に\n発動して計算時間が増え，"),
    ("全域 HV は Memetic＋演算子，", "全域 HV は Memetic＋安定性誘導演算子，"),
])
_rewrite(B.s_backup_validity, [
    ("仮説 1・仮説 2 の結論は変わらない（全シナリオで完全分離）", "仮説 1・仮説 2 の判定は変わらない（全シナリオで完全分離）"),
    ("**計算時間**：壁時計は Memetic＋PR が ILS の 4.8〜9.4 倍．ただし中央値の試行は，全手法とも予算の 7 割以内で"
     "最終の全域 HV の 99% に達する → 全域 HV の差は計算予算の不足によらない",
     "**計算時間**：Memetic は ILS の 0.8〜1.2 倍，Memetic＋PR は 4.8〜9.4 倍だが，全手法とも，各実行の計算時間の"
     "約 8 割までに全域 HV が最終値の 99% に達する（10 試行の中央値）．8 割の時点で打ち切って検定しても，"
     "仮説 1・仮説 2 の判定は変わらない"),
    ("**パラメータ感度**：手法パラメータは標準値で固定した．挙動を定める 11 軸（ベースの探索構造側を含む）を "
     "2 シナリオで一要因ずつ上下に振ったが，全域 HV の変化は +0.5〜2% で，手法間の差（+7〜54%）より一桁小さい",
     "**パラメータ感度**：手法のパラメータは全シナリオで同じ値に固定した．la21 と la36L で，ILS 系と Memetic 系の"
     "主なパラメータを 1 つずつ変えても，用いた値より全域 HV や高安定 HV が有意に大きくなる値はない"),
    ("**ランダム方向の対照実験**：Memetic に組み込んだ演算子による向上が，摂動一般の効果か，"
     "$S_p$ に近づける方向に固有の効果かを確かめるため，強度を揃えて方向だけをランダム化した対照を "
     "2 シナリオ（mt10・la36S）で実行した",
     "**無作為な方向の対照実験**：Memetic での安定性誘導演算子の効果が，個体を swap で変えたこと自体によるものか，"
     "$S_p$ へ向かう方向によるものかを確かめるため，PR-$k$ と $k$ の値を揃え，方向のみを無作為にした対照を "
     "2 シナリオ（mt10・la36S）で実行した"),
    ("ランダム方向は向上幅の 7 割前後しか再現せず，高安定 HV では演算子に完全分離で及ばない",
     "PR-$k$ による高安定 HV の向上の約 7 割は無作為な方向でも得られるが，PR と PR-$k$ の両方に完全分離で及ばない"),
    ("同じ高安定 HV に達するには，1.7〜2.4 倍の時間を要する",
     "1 回の実行の計算時間も PR-$k$ の 1.7〜2.4 倍であり，方向にも効果がある"),
])

# ---------------------------------------------------------------- 章扉：1 章と 3 章の項目を本編のスライドに合わせる
# 1 章の項目は V2.chapter が _SUB1_BREAK の後ろで 2 行に分けるので，V2 の側の文字列も合わせて替える
CH1_ITEMS = ("高安定領域・高安定 HV・特殊性・先行研究・課題・仮説",
             "目的・高安定領域・高安定 HV・探索構造・先行研究・課題・特殊性・仮説")
if CH1_ITEMS[0] not in V2._SUB1:
    raise RuntimeError(f"章扉の項目に「{CH1_ITEMS[0]}」がない")
_sub1 = V2._SUB1
V2._SUB1 = _sub1.replace(*CH1_ITEMS)
CH3_ITEMS = ("追加の評価（全域 HV と AUC）", "追加の評価（全域 HV の推移）")
_chapters = [(n, t, V2._SUB1 if sub == _sub1 else sub.replace(*CH3_ITEMS)) for n, t, sub in B.CHAPTERS]
if sum(a != b for a, b in zip(_chapters, B.CHAPTERS)) != 2:
    raise RuntimeError("章扉の 1 章と 3 章の項目が置き換わっていない")
B.CHAPTERS = _chapters


# ================================================================ 組み直すスライド

TITLE = ["ジョブショップ再スケジューリングにおける",
         "安定性を重視した探索手法に関する研究"]   # 予稿・本論の題目と同じ文字列を 2 行に分ける
TITLE_ROWS = [("早稲田大学大学院　創造理工学研究科　経営システム工学専攻", 15, "LTBLUE", False),
              ("5225C013-7　鬼頭 拓海", 19, "WHITE", True),
              ("指導教員　谷水 義隆", 15, "LTBLUE", False),
              ("修士論文審査会　2027年2月1日", 12.5, "EN_BLUE", False)]


def title_slide():
    """表紙。配置は JIMA の表紙と同じで，題目を 2 行にし，下に所属・学籍番号と氏名・指導教員・審査会を置く。"""
    if "".join(TITLE) != "ジョブショップ再スケジューリングにおける安定性を重視した探索手法に関する研究":
        raise RuntimeError("表紙の題目が予稿・本論の題目と一致しない")
    slide = B.prs.slides.add_slide(B.BLANK)
    B._rect(slide, 0, 0, SW, SH, B.COVER)
    B._hline(slide, 0.95, 2.05, 2.6, color=B.BLUESOFT, weight=2.0)
    tb, tf = B.add_textbox(slide, 0.95, 2.05, SW - 1.9, 4.75 - 2.05, anchor=MSO_ANCHOR.MIDDLE)
    for i, t in enumerate(TITLE):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.15
        B._run(p, t, 30, color=B.WHITE, bold=True)
    B._hline(slide, 0.97, 4.75, 3.4, color=B.BLUESOFT, weight=1.0)
    tb, tf = B.add_textbox(slide, 0.97, 4.9, SW - 1.9, 1.8)
    for i, (txt, sz, col, bold) in enumerate(TITLE_ROWS):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(6 if i else 0)
        B._run(p, txt, sz, color=getattr(B, col), bold=bold)
    B._page["n"] = 1   # 表紙を 1 枚目として数え，以降はスライド番号＝通し番号


def s_pareto():
    """Pareto フロントと HV（1 章）。図と配置は JIMA2026 秋 v2 と同じで，本文を定義の項目（非劣解・Pareto フロント・HV）と
    「→ 帰結」に分ける。両目的とも最小化で左下が良いことは図（軸の min と「良い」の矢印）が示し，二目的では
    最良の解が 1 つに定まらないことは口で言うので書かない。"""
    s = B.slide_frame("Pareto フロントと hypervolume（HV）",
                      "両目的とも最小化であるため Pareto フロントは左下にあるほど良く，本研究はその品質を HV で測る",
                      "1. 研究背景と仮説")
    _w, h = B.pic(s, "concept_pareto_v2.png", ML - 0.05, TOP, w=5.8)
    tx = ML + 5.9
    tw = SW - ML - tx
    # 語の途中で折り返さないよう，区切りのよい所で改行する
    tb, tf = B.add_textbox(s, tx, TOP + 0.1, tw, 1.3)
    B._paras(tf, [
        ("● **非劣解**：両方の目的で同時に上回る解が\n他にない解（図では，左下に他の解がない点）", FS_BODY, 0),
        ("● **Pareto フロント**：非劣解の集合", FS_BODY, 8),
    ])
    B._divider(s, tx, TOP + 1.52, tw)
    tb, tf = B.add_textbox(s, tx, TOP + 1.87, tw, h - 1.87)
    B._paras(tf, [
        ("● **hypervolume（HV）**[[5]]：非劣解が支配する\n領域（参照点まで）の面積", FS_BODY, 0),
        ("→ **HV が大きいほど，Pareto フロントの品質が高い**", FS_BODY, 14),
    ])
    B._cite_note(s, [5])


def s_focus():
    """目的と評価指標（1 章）。図と配置は JIMA2026 秋 v2 と同じで，本文を「求められる解 → 目的」と「高安定領域 →
    高安定 HV」の 2 組にし，区切り線で分ける。目的の文と高安定領域の言い換え（全手法の非劣解のうち変更量が小さい半分の
    範囲）は予稿に合わせる。"""
    s = B.slide_frame("本研究の目的と評価指標：高安定 HV",
                      "スケジュール変更コストが無視できない場面では変更量が小さい解が求められる．本研究の目的は，この解を"
                      "得るのに適した探索手法を明らかにすることであり，高安定領域に限った HV（高安定 HV）で手法を評価する",
                      "1. 研究背景と仮説")
    _w, h = B.pic(s, "concept_hv_v2.png", ML - 0.05, TOP, w=5.8)
    tx = ML + 5.9
    tw = SW - ML - tx
    tb, tf = B.add_textbox(s, tx, TOP + 0.1, tw, 1.7)
    B._paras(tf, [
        ("● スケジュール変更コストが無視できない場面では，\n**安定性の高い解**（変更量が小さい解）が求められる",
         FS_BODY, 0),
        ("→ **本研究の目的**：この解を得るのに適した\n**探索手法を明らかにする**", FS_BODY, 14),
    ])
    B._divider(s, tx, TOP + 1.95, tw)
    tb, tf = B.add_textbox(s, tx, TOP + 2.3, tw, h - 2.3)
    B._paras(tf, [
        ("● **高安定領域**：全手法の非劣解のうち，\n変更量が小さい半分の範囲", FS_BODY, 0),
        ("→ **高安定 HV**：この領域の HV（主な評価指標）", FS_BODY, 14),
    ])


def _tint(color, a):
    """color を白で薄めた色（a = 1 で元の色）。"""
    return RGBColor(*(round(255 - (255 - c) * a) for c in color))


STEPS = 4                                          # 探索構造の模式図に描く段の数
PARENTS = [(0, 1), (0, 2), (1, 3), (2, 3)]         # 多点探索の模式図で，次の段の各解を作る 2 つの解


def s_search_structures():
    """対象とする解法と 2 つの探索構造（1 章）。先行研究（解法は多点探索に集中）と，特殊性の問い（探索構造の優劣への影響）が
    使う単点探索・多点探索の定義をここで与える。カードの文と例は JIMA2026 秋 v2 の研究の出発点のスライドと同じ。
    模式図は解の数と次の解の作り方のみを描き，S_p や高安定領域は描かない（どちらの構造が良いかは仮説の役目）。
    色と形は，後の図の単点探索（橙の丸）・多点探索（緑の四角）と同じにする。"""
    s = B.slide_frame("本研究の対象：メタヒューリスティクスの探索構造",
                      "本研究は JSP の再スケジューリングにおけるメタヒューリスティクス解法を対象とする．"
                      "その探索構造は，単点探索と多点探索に大別される",
                      "1. 研究背景と仮説")
    tb, tf = B.add_textbox(s, ML, TOP, CW, 0.9)
    B._paras(tf, [
        ("● 対象：ジョブショップ問題（JSP）の再スケジューリングにおける**メタヒューリスティクス解法**", FS_BODY, 0),
        ("● その探索構造は，**単点探索**と**多点探索**に大別される[[6]]", FS_BODY, 8),
    ])
    gap = 0.3
    cw = (CW - gap) / 2
    y = TOP + 1.1
    h = BOT - y
    pitch, row = 1.4, 0.6                          # 模式図の段の間隔と，解の縦の間隔
    cy = y + 2.55                                  # 模式図の縦の中央（定義の行と例の行の間）
    for k, (name, col, body, ex) in enumerate([
            ("単点探索", B.ORANGE, "1 つの解を少しずつ変更しながら進む", "例：TS，SA，ILS"),
            ("多点探索", B.GREEN, "複数の解を保持し，互いに組み替えて進む", "例：GA，NSGA-II，Memetic")]):
        x = ML + k * (cw + gap)
        B._rrect(s, x, y, cw, h, B.WHITE, line=B.CARDLINE, radius=0.05)
        B._rect(s, x, y, cw, 0.52, col)
        B._text(s, x + 0.2, y, cw - 0.4, 0.52, name, FS_HEAD, color=B.WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        B._text(s, x + 0.2, y + 0.68, cw - 0.4, 0.4, body, FS_BODY, anchor=MSO_ANCHOR.MIDDLE)
        B._text(s, x + 0.2, y + h - 0.6, cw - 0.4, 0.4, ex, FS_IN, anchor=MSO_ANCHOR.MIDDLE)
        xs = [x + cw / 2 + (i - (STEPS - 1) / 2) * pitch for i in range(STEPS)]
        tints = [_tint(col, 0.35 + 0.65 * i / (STEPS - 1)) for i in range(STEPS)]   # 後の段ほど濃くする
        if k == 0:
            for i in range(1, STEPS):
                B._connector(s, xs[i - 1] + 0.26, cy, xs[i] - 0.26, cy, color=B.MUTE, wt=1.6, kind=1)
            for cx, c in zip(xs, tints):
                B._oval(s, cx, cy, 0.36, c)
        else:
            ys = [cy + (j - (len(PARENTS) - 1) / 2) * row for j in range(len(PARENTS))]
            for i in range(1, STEPS):
                for j, pair in enumerate(PARENTS):
                    for p in pair:
                        B._connector(s, xs[i - 1] + 0.2, ys[p], xs[i] - 0.2, ys[j], color=B.MUTE, wt=1.0, kind=1)
            for cx, c in zip(xs, tints):
                for yy in ys:
                    B._rect(s, cx - 0.15, yy - 0.15, 0.3, 0.3, c)
    B._cite_note(s, [6])


def s_special():
    """研究の出発点（1 章）。3 つの課題と仮説の間に置き，★ 特殊性 → 問いで終えて，次の仮説につなぐ。図と配置は
    JIMA2026 秋 v2 と同じ。どちらの構造が良いかと，統制比較・安定性誘導演算子は仮説のスライドが言うので，ここでは
    言わない。"""
    s = B.slide_frame("本研究の出発点：再スケジューリングの特殊性",
                      "$S_p$ の処理順序を保った解が探索せずに得られるという特殊性が，探索構造の優劣に大きな影響を与えるのでは"
                      "ないか",
                      "1. 研究背景と仮説")
    B.pic(s, "concept_sp.png", ML - 0.05, TOP, w=5.8)
    tx = ML + 5.9
    tw = SW - ML - tx
    # 語の途中で折り返さないよう，区切りのよい所で改行する
    tb, tf = B.add_textbox(s, tx, TOP + 0.1, tw, 2.3)
    B._paras(tf, [
        ("★ $S_p$ の処理順序を保った解は，**探索せずに得られる**\n－ 変更量 0 で安定性は最良\n"
         "－ $MS$ も外乱前に最適化済", FS_BODY, 0),
        ("→ この $S_p$ の存在が，**探索構造の優劣，特に**\n**高安定 HV に大きな影響を与えるのではないか**", FS_BODY, 14),
    ])


def s_anytime():
    """追加の評価（3 章）。左に 2 つの問題（ta21・la36）の外乱小・大の 4 シナリオの全域 HV の推移を 2×2 で置き
    （make_figures_happyou.py。図の高さは本文の下端まで），右の列に 4 つに共通する読み取りを，立ち上がりの速さと
    最終値の 1 項目ずつで書く。AUC は本編で説明しない（AUC による全 8 シナリオの集計と AUC の定義は予備）。"""
    s = B.slide_frame("追加の評価：全域 HV の推移",
                      "最良の手法は観点によって異なる：立ち上がりの速さは ILS，最終の全域 HV は安定性誘導演算子を組み込んだ Memetic",
                      "3. 数値実験")
    fx, fw = ML - 0.05, 8.05   # 縦軸の名前の左端を，他の図のスライドと同じく本文の左端より少し外に出す
    B.pic(s, "anytime4.png", fx, TOP, w=fw)
    rx = fx + fw + 0.3
    rw = SW - ML - rx
    # 語の途中で折り返さないよう，区切りのよい所で改行する（右の列は 1 行 14 字ほど）
    B._text(s, rx, TOP, rw, 0.42, "立ち上がりの速さ", FS_HEAD, color=B.BLUE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    B._bul(s, rx, TOP + 0.5, rw, ["ILS が最も早く立ち上がる．\nMemetic は遅れ，\n安定性誘導演算子で\nさらに遅れる"],
           size=FS_BODY, gap=6)
    B._divider(s, rx, TOP + 1.98, rw)
    B._text(s, rx, TOP + 2.15, rw, 0.42, "最終値", FS_HEAD, color=B.BLUE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    B._bul(s, rx, TOP + 2.65, rw, ["安定性誘導演算子で\nMemetic の最終値が上がり，\n最も高くなる．\nILS はほぼ変わらない"],
           size=FS_BODY, gap=6)


# ================================================================ 組んだ後に直す

def _after(fn, fix):
    """スライド関数 fn で組んだ後に，そのスライドへ fix を当てる。"""
    def wrapped():
        fn()
        fix(B.prs.slides[-1])
    wrapped.__name__ = fn.__name__
    return wrapped


GA_NOTE = "参考の GA（局所探索なし）も含めた 7 手法で比較"


def _drop_ga_note(slide):
    """比較する手法と仮説の判定：手法の表の下の参考の GA の注を置かない。"""
    hits = [sh for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text == GA_NOTE]
    if len(hits) != 1:
        raise RuntimeError(f"_drop_ga_note: GA の注が 1 つでない（{len(hits)} 個）")
    el = hits[0]._element
    el.getparent().remove(el)


def _holm_note(slide):
    """高安定 HV：安定性誘導演算子の効果。ILS の向上の Holm 補正後の有意性を，本文でなく図の下の注に書く。"""
    B._text(slide, ML, BOT - 0.36, SW - 2 * ML, 0.36, "ILS の向上のうち，Holm 補正後も有意なのは ta21L のみ",
            FS_NOTE, color=B.MUTE)


REASON_MARK = "－ "
REASON_FS = 16       # 仮説の理由の行の文字の大きさ（主張の 18 pt より一段小さく，図形の中の文字と同じ）
REASON_INDENT = 14   # 理由の行の字下げ（pt）


def _indent_reasons(slide):
    """仮説：「－ 」で始まる理由の段落を字下げし（2 行目は「－ 」の後ろにそろえる），主張より一段小さい文字にする。"""
    n = 0
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        for p in sh.text_frame.paragraphs:
            if not (p.runs and p.runs[0].text.startswith(REASON_MARK)):
                continue
            for r in p.runs:   # 添字（文字の 0.72 倍）も同じ比で縮める
                if r.font.size is not None:
                    r.font.size = Pt(r.font.size.pt * REASON_FS / FS_BODY)
            hang = B._text_pt(REASON_MARK, REASON_FS)
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Pt(REASON_INDENT + hang))))
            pPr.set("indent", str(-int(Pt(hang))))
            p.space_before = Pt(6)
            n += 1
    if n != 2:
        raise RuntimeError(f"_indent_reasons: 理由の段落が 2 つ見つからない（{n} 個）")


HYP_PAD_TOP = 0.11   # 仮説の箱の文字の上の余白（in）。行数の多い仮説 1 が箱の上下中央に来る値（PDF で測った）


def _top_align_hypotheses(slide):
    """仮説：2 つの箱の文字を上揃えにし，主張と理由の行の高さを左右でそろえる（上下中央揃えだと，行数の少ない
    仮説 2 だけ下がる）。上の余白は，行数の多い仮説 1 が箱の上下中央に来る値にする。"""
    frames = [sh.text_frame for sh in slide.shapes if sh.has_text_frame and any(
        p.runs and p.runs[0].text.startswith(REASON_MARK) for p in sh.text_frame.paragraphs)]
    if len(frames) != 2:
        raise RuntimeError(f"_top_align_hypotheses: 仮説の箱の文字が 2 つ見つからない（{len(frames)} 個）")
    for tf in frames:
        tf.vertical_anchor = MSO_ANCHOR.TOP
        tf.margin_top = Inches(HYP_PAD_TOP)


_s_gaps = B.s_gaps


def _s_gaps_and_special():
    """B.build() が 3 つの課題を置く位置に，3 つの課題と，その後に続ける特殊性の 2 枚を置く。"""
    _s_gaps()
    s_special()


B.title_slide_talk = title_slide
V2.s_pareto = s_pareto   # V2 の _s_pareto_and_focus が V2 の名前で呼ぶ
V2.s_focus = s_focus
B.s_special = s_search_structures      # B.build() が特殊性を置く位置（目的と評価指標の次）に，探索構造を置く
B.s_gaps = _s_gaps_and_special
B.s_hypotheses = _after(_after(B.s_hypotheses, _indent_reasons), _top_align_hypotheses)
B.s_design = _after(B.s_design, _drop_ga_note)
B.s_band = _after(B.s_band, _holm_note)
B.s_extra = lambda: None   # AUC を説明するスライドは置かない（AUC の定義と文献は予備の評価指標の詳細）
B.s_anytime = s_anytime
B.s_backup_metrics = _after(B.s_backup_metrics, lambda slide: B._cite_note(slide, [20]))


# ================================================================ 組む・確かめる

# 置き換えたはずの言い回し（残っていれば，置き換えの漏れ）
STALE = ["ほとんど入らず", "わずかに上回り", "同じ高安定 HV に達する", "11 軸", "ランダム方向", "摂動一般",
         "遅延の解消時刻", "GA・Memetic 系 500 世代", "全域 HV と AUC）", "その差を埋める形",
         "Fattahi", "予測リアクティブ再", "p は探索せず", "全体の HV で行われ", "制限にだけ", "差だけを比較", "関係を切り分け",
         "各手法・各重みで", "全体で ILS に劣り", "n = 10", "最適化の程度", "独立性が高い", "min-max", "変更なしで",
         "約 8 倍", "GT 法", "全解から", "それぞれ 2 シナリオ", "7 割以内", "標準的な値", "swap の回数を揃え", "しか再現せず", "着目点と評価指標"]


BARE_OPERATOR = re.compile("(?<!安定性誘導)演算子")   # 略した書き方


def _stale_left(prs):
    left = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for sh in slide.shapes:
            if sh.has_text_frame:
                texts.append(sh.text_frame.text)
            if sh.has_table:
                texts += [c.text_frame.text for row in sh.table.rows for c in row.cells]
        if slide.has_notes_slide:
            texts.append(slide.notes_slide.notes_text_frame.text)
        left += [(i, w) for t in texts for w in STALE if w in t]
        left += [(i, "演算子（略した書き方）") for t in texts if BARE_OPERATOR.search(t)]
    return left


def main():
    lost = [f for f in LOCAL_FIGS.values() if not os.path.exists(os.path.join(FIG, f))]
    if lost:
        sys.exit(f"figures/ に {lost} がない：先に python make_figures_happyou.py を実行する")
    os.makedirs(FIG, exist_ok=True)
    B.build()
    left = _stale_left(B.prs)
    if left:
        print("置き換えたはずの言い回しが残っている:")
        for i, w in left:
            print(f"  [{i}] {w}")
        sys.exit(1)
    if "--no-pdf" not in sys.argv:
        B.export_pdf(B.OUT, PDF)


if __name__ == "__main__":
    main()
