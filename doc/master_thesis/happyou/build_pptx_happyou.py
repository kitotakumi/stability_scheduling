# -*- coding: utf-8 -*-
"""修士論文審査会（2027-02-01・発表 12 分＋質疑 7 分）の発表スライドを生成する。

構成は APIEMS 2026 の英語版 v2（doc/presentation_materials/build_pptx_en_v2.py・約 12 分）と同じにし，文字は日本語で
組む。日本語の文と組み方は JIMA2026 秋 v2（build_pptx_v2.py）のスライド関数をそのまま使い，英語版 v2 で変えた
箇所だけを日本語で置き換える。発表の資料の側のスクリプトと出力は変えない。

JIMA2026 秋 v2 からの変更（英語版 v2 と同じ変更）:
  - 本文を短くする（外乱と再スケジューリング・研究の出発点・3 つの課題・問題設定・提案手法の通常の PR との違い・
    Pareto フロント・高安定 HV）
  - Pareto フロントと HV・着目点と評価指標：段落の文を，「● 見出し：句」の項目に組み直す（このファイルの関数）
  - 仮説：主張を太字で先に書き，理由は字下げした一段小さい「－ 」の行で添える
  - 比較する手法と仮説の判定・実験設定：本編では参考の GA（局所探索なし）を挙げない（GA の結果は予備にだけ出る）
  - 高安定 HV：演算子の効果：Memetic が 8 シナリオ中 7 つで ILS と同程度以上になることを足し，ILS の向上の
    Holm 補正後の有意性は図の下の注に書く
  - 追加の評価：AUC を説明するスライドを置かず，全域 HV の推移（ta21S・ta21L・la36S・la36L）の 1 枚にする
    （AUC による全 8 シナリオの集計と AUC の定義は予備）。3 章の章扉の項目もこれに合わせる
  - 予備の評価指標の詳細：AUC の項目で文献 [20] を引く
英語版 v2 で英語のために変えた箇所（H1/H2 の札・Segoe UI・ILS を選んだ理由の「PR」・英語の行の長さでの改行など）は，
JIMA2026 秋 v2 のままにする。

予稿（doc/master_thesis/yokou/yokou.md）に合わせた箇所:
  - 表紙：題目・所属・学籍番号・氏名・指導教員
  - ta21L の Pareto フロントの (a)：演算子なしの Memetic の解は，高安定領域の境界付近にしかない
  - 予備の結果の補足：PR と PR-k の差（有意差があるのは各 2 シナリオのみ）
  - 予備の結論の妥当性：パラメータの感度（変えたパラメータの数と向上の幅）と，無作為な方向の対照実験
    （何と揃えたか・1.7〜2.4 倍は 1 試行あたりの計算時間の比）
  - 予備の問題設定の根拠：再スケジューリング時刻は遅延した作業が完了する時刻

前提:  python make_figures_happyou.py を先に実行（figures/ に全域 HV の推移の図を生成）。
       ほかの図は発表の資料の図（doc/presentation_materials/assets/ の日本語版）を使う。
再生成:  python build_pptx_happyou.py          （pptx と，氏名のファイル名の PDF も書き出す．PDF 不要なら --no-pdf）
"""
import inspect
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
TALK = os.path.normpath(os.path.join(HERE, "..", "..", "presentation_materials"))
FIG = os.path.join(HERE, "figures")
sys.path.insert(0, TALK)

from pptx.enum.text import MSO_ANCHOR   # noqa: E402
from pptx.util import Inches, Pt   # noqa: E402

import build_pptx as B      # noqa: E402
import build_pptx_v2 as V2  # noqa: E402  import すると JIMA2026 秋 v2 の差し替えが B に当たる
from build_pptx import ML, SW, SH, TOP, BOT, FS_BODY, FS_HEAD, FS_NOTE   # noqa: E402

B.OUT = os.path.join(HERE, "happyou.pptx")
PDF = os.path.join(HERE, "鬼頭拓海.pdf")   # 配る PDF は氏名のファイル名にする

# このフォルダの図（全域 HV の推移）と，組むたびに作る数式の画像は figures/ に置く（発表の資料の図のフォルダには書かない）
LOCAL_FIGS = {"anytime4.png"}
_asset_talk = B.asset


def _asset(name):
    if name in LOCAL_FIGS or name.startswith("eq_"):
        return os.path.join(FIG, name)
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


# ---------------------------------------------------------------- 1 章
_rewrite(B.s_intro, [
    ("製造現場では，機械故障や\n作業遅延などにより，\nスケジュール通りに作業を\n実行できないことがある",
     "機械故障や作業遅延などで\nスケジュール通りに作業を\n実行できない"),
    (("外乱が起きたら，外乱前の", "スケジュール（**初期スケジュール $S_p$**）", "を修正する"),
     ("外乱前のスケジュール", "（**初期スケジュール $S_p$**）を修正する")),
])
_rewrite(B.s_special, [
    (("★ 再スケジューリングの特殊性：", "初期スケジュール $S_p$（処理順序を保って",
      "遅延を吸収した解）は，**探索せずに得られる**．", "変更量 0 で安定性は最良，$MS$ も外乱前に最適化済"),
     ("★ $S_p$ は**探索せずに得られる**", "－ 変更量 0 で安定性は最良", "－ $MS$ も外乱前に最適化済")),
])
_rewrite(B.s_gaps, [
    ("影響は，\n分析されていない", "影響は，\n**分析されていない**"),
    ("比較は少数の重みでのスカラー値や，Pareto フロント全体の\nHV で行われ，安定性の高い解の品質は\n詳細に分析されていない",
     "比較は少数の重みでのスカラー値や，\nPareto フロント全体の HV で行われる\n"
     "→ 安定性の高い解の品質は**詳しく分析されていない**"),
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
     "－ 演算子は解を $S_p$ に近づけ，その経路上に\v変更量の小さい解が現れる"),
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
# 通常の PR との違い。V2 は本文の一部を組むときに置き換える関数で元の関数を包んでいるので，包まれた元の関数に当てる
# （V2 が置き換える文はここでは変えない）
_rewrite(inspect.getclosurevars(V2._s_operators_v2).nonlocals["fn"], [
    ("探索中に得た良い解どうしを結び，その間に現れるより良い解を探す[[18,19]]",
     "2 つの良い解を結び，その間でより良い解を探す[[18,19]]"),
    ("**現在解と $S_p$ を結ぶ** → 解を $S_p$ に近づける操作になる", "**現在解と $S_p$ を結ぶ** → 解を $S_p$ に近づける"),
])

# ---------------------------------------------------------------- 3 章
_rewrite(V2.s_setup, [("ILS 系 3000 反復，GA・Memetic 系 500 世代", "ILS 系 3000 反復，Memetic 系 500 世代")])
_rewrite(V2.s_front, [
    ("ta21L では，演算子なしの Memetic は高安定領域にほとんど入らず，PR を組み込むと演算子なしの ILS と重なる",
     "ta21L では，演算子なしの Memetic は高安定領域の境界付近にしか解がなく，PR を組み込むと ILS と重なるまで向上する"),
    ("(a) 演算子なし：Memetic は高安定領域にほとんど入らず，入った解も $MS$ で ILS に劣る",
     "(a) 演算子なし：Memetic のフロントは全体で ILS に劣り，高安定領域には境界付近にしか解がない"),
    ("(b) PR を組み込む：Memetic も高安定領域に広がり，演算子なしの ILS（薄い橙）と重なる",
     "(b) PR を組み込む：Memetic のフロントは ILS と重なるまで向上し，ILS の向上はわずか"),
])
_rewrite(V2.s_band, [
    ("**Memetic**：演算子を組み込むと，最良値の 0〜48% から 90〜100% まで大幅に向上",
     "**Memetic**：演算子を組み込むと，最良値の 0〜48% から 90〜100% まで向上し，\n"
     "8 シナリオ中 7 つで ILS と同程度以上になる"),
    ("**ILS**：演算子なしで，8 シナリオ中 6 つがすでに最良値の 98.5% 以上．\n"
     "最良値に届いていなかった la36L・ta21L だけ，演算子で向上（94% → 100%）．\nHolm 補正後も有意なのは ta21L",
     "**ILS**：演算子なしで，8 シナリオ中 6 つがすでに最良値の 98.5% 以上．\n"
     "向上したのは残る 2 シナリオのみ（94% → 100%）"),   # Holm 補正の結果は図の下の注（_holm_note）
    ("→ 演算子の効果は，**探索構造だけでは最良値に届かない場合に，その差を埋める形で現れる**",
     "→ 演算子の効果は，**演算子なしで最良値に達しない場合にのみ現れる**"),
])

# ---------------------------------------------------------------- 予備
_rewrite(B.s_backup_problem, [
    ("**再スケジューリング時刻 $t_r$**：遅延の解消時刻．", "**再スケジューリング時刻 $t_r$**：遅延した作業が完了する時刻．"),
])
_rewrite(B.s_backup_metrics, [("**AUC**：時間窓は各重みで全手法共通", "**AUC**[[20]]：時間窓は各重みで全手法共通")])
_rewrite(V2._s_backup_results_v1, [
    ("Memetic では全域 HV・高安定 HV は PR がわずかに上回り（有意差は各 2 シナリオ），"
     "AUC は 1 回の計算が軽い PR-$k$ が 8 シナリオ中 6 つで有意に上回る",
     "Memetic では，全域 HV と高安定 HV で有意差があるのはそれぞれ 2 シナリオのみで（いずれも PR が高い），"
     "AUC は 1 回あたりの計算量が少ない PR-$k$ が 8 シナリオ中 6 つで有意に上回る"),
])
_rewrite(B.s_backup_validity, [
    ("**パラメータ感度**：手法パラメータは標準値で固定した．挙動を定める 11 軸（ベースの探索構造側を含む）を "
     "2 シナリオで一要因ずつ上下に振ったが，全域 HV の変化は +0.5〜2% で，手法間の差（+7〜54%）より一桁小さい",
     "**パラメータ感度**：手法のパラメータは標準的な値に固定した．ILS 系と Memetic 系のパラメータ"
     "（la21 で 9 個，la36L で 6 個）を 1 つずつ変えても，全域 HV が有意に向上したのは演算子のパラメータ 2 個"
     "（+1〜2%）のみであり，手法間の差（+7〜54%）より一桁小さい"),
    ("**ランダム方向の対照実験**：Memetic に組み込んだ演算子による向上が，摂動一般の効果か，"
     "$S_p$ に近づける方向に固有の効果かを確かめるため，強度を揃えて方向だけをランダム化した対照を "
     "2 シナリオ（mt10・la36S）で実行した",
     "**無作為な方向の対照実験**：Memetic での演算子の効果が，個体を swap で変えたこと自体によるものか，"
     "$S_p$ へ向かう方向によるものかを確かめるため，PR-$k$ と swap の回数を揃え，方向のみを無作為にした対照を "
     "2 シナリオ（mt10・la36S）で実行した"),
    ("ランダム方向は向上幅の 7 割前後しか再現せず，高安定 HV では演算子に完全分離で及ばない",
     "高安定 HV では，無作為な方向は PR-$k$ による向上の約 7 割しか再現せず，両演算子に完全分離で及ばない"),
    ("同じ高安定 HV に達するには，1.7〜2.4 倍の時間を要する", "1 試行あたりの計算時間も PR-$k$ の 1.7〜2.4 倍を要する"),
])

# ---------------------------------------------------------------- 章扉：3 章の項目を本編のスライドの題名に合わせる
CH3_ITEMS = ("追加の評価（全域 HV と AUC）", "追加の評価（全域 HV の推移）")
_chapters = [(n, t, sub.replace(*CH3_ITEMS)) for n, t, sub in B.CHAPTERS]
if _chapters == B.CHAPTERS:
    raise RuntimeError(f"章扉の項目に「{CH3_ITEMS[0]}」がない")
B.CHAPTERS = _chapters


# ================================================================ 組み直すスライド

TITLE = ["処理順序の変更量を考慮した",
         "ジョブショップ再スケジューリングにおける",
         "単点探索と多点探索の比較と path relinking の適用"]   # 予稿・本論の題目と同じ文字列を 3 行に分ける
TITLE_ROWS = [("早稲田大学大学院　創造理工学研究科　経営システム工学専攻", 15, "LTBLUE", False),
              ("5225C013-7　鬼頭 拓海", 19, "WHITE", True),
              ("指導教員　谷水 義隆", 15, "LTBLUE", False),
              ("修士論文審査会　2027年2月1日", 12.5, "EN_BLUE", False)]


def title_slide():
    """表紙。配置は JIMA の表紙と同じで，題目を 3 行にし，下に所属・学籍番号と氏名・指導教員・審査会を置く。"""
    if "".join(TITLE).replace(" ", "") != ("処理順序の変更量を考慮したジョブショップ再スケジューリングにおける"
                                           "単点探索と多点探索の比較とpathrelinkingの適用"):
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
    """着目点と評価指標（1 章）。図と配置は JIMA2026 秋 v2 と同じで，本文を「求められる解 → 高安定領域 → 高安定 HV」の
    3 項目にする。高安定領域の言い換えは予稿（全手法の非劣解のうち変更量が小さい半分の範囲）に合わせる。"""
    s = B.slide_frame("本研究の着目点と評価指標：高安定 HV",
                      "スケジュール変更コストが無視できない場面では高安定領域の解が求められるため，"
                      "本研究は高安定領域に限った HV（高安定 HV）で手法を評価する",
                      "1. 研究背景と仮説")
    _w, h = B.pic(s, "concept_hv_v2.png", ML - 0.05, TOP, w=5.8)
    tx = ML + 5.9
    tw = SW - ML - tx
    tb, tf = B.add_textbox(s, tx, TOP + 0.1, tw, h - 0.1)
    B._paras(tf, [
        ("● スケジュール変更コストが無視できない場面では，\n**安定性の高い解**（変更量が小さい解）が求められる",
         FS_BODY, 0),
        ("● **高安定領域**：全手法の非劣解のうち，\n変更量が小さい半分の範囲", FS_BODY, 8),
        ("→ **高安定 HV**：この領域の HV（主な評価指標）", FS_BODY, 14),
    ])


def s_anytime():
    """追加の評価（3 章）。左に 2 つの問題（ta21・la36）の外乱小・大の 4 シナリオの全域 HV の推移を 2×2 で置き
    （make_figures_happyou.py。図の高さは本文の下端まで），右の列に 4 つに共通する読み取りを，立ち上がりの速さと
    最終値の 1 項目ずつで書く。AUC は本編で説明しない（AUC による全 8 シナリオの集計と AUC の定義は予備）。"""
    s = B.slide_frame("追加の評価：全域 HV の推移",
                      "最良の手法は観点によって異なる：立ち上がりの速さは ILS，最終の全域 HV は Memetic＋演算子",
                      "3. 数値実験")
    fx, fw = ML - 0.05, 8.05   # 縦軸の名前の左端を，他の図のスライドと同じく本文の左端より少し外に出す
    B.pic(s, "anytime4.png", fx, TOP, w=fw)
    rx = fx + fw + 0.3
    rw = SW - ML - rx
    # 語の途中で折り返さないよう，区切りのよい所で改行する（右の列は 1 行 14 字ほど）
    B._text(s, rx, TOP, rw, 0.42, "立ち上がりの速さ", FS_HEAD, color=B.BLUE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    B._bul(s, rx, TOP + 0.5, rw, ["ILS が最も早く立ち上がる．\nMemetic は遅れ，\n演算子でさらに遅れる"],
           size=FS_BODY, gap=6)
    B._divider(s, rx, TOP + 1.65, rw)
    B._text(s, rx, TOP + 1.82, rw, 0.42, "最終値", FS_HEAD, color=B.BLUE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    B._bul(s, rx, TOP + 2.32, rw, ["演算子で Memetic の最終値が\n上がり，最も高くなる．\nILS は演算子でほぼ変わらない"],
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
    """高安定 HV：演算子の効果。ILS の向上の Holm 補正後の有意性を，本文でなく図の下の注に書く。"""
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


B.title_slide_talk = title_slide
V2.s_pareto = s_pareto   # V2 の _s_pareto_and_focus が V2 の名前で呼ぶ
V2.s_focus = s_focus
B.s_hypotheses = _after(_after(B.s_hypotheses, _indent_reasons), _top_align_hypotheses)
B.s_design = _after(B.s_design, _drop_ga_note)
B.s_band = _after(B.s_band, _holm_note)
B.s_extra = lambda: None   # AUC を説明するスライドは置かない（AUC の定義と文献は予備の評価指標の詳細）
B.s_anytime = s_anytime
B.s_backup_metrics = _after(B.s_backup_metrics, lambda slide: B._cite_note(slide, [20]))


# ================================================================ 組む・確かめる

# 置き換えたはずの言い回し（残っていれば，置き換えの漏れ）
STALE = ["ほとんど入らず", "わずかに上回り", "同じ高安定 HV に達する", "11 軸", "ランダム方向", "摂動一般",
         "遅延の解消時刻", "GA・Memetic 系 500 世代", "全域 HV と AUC）", "その差を埋める形"]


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
    return left


def main():
    if not os.path.exists(os.path.join(FIG, "anytime4.png")):
        sys.exit("figures/anytime4.png がない：先に python make_figures_happyou.py を実行する")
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
