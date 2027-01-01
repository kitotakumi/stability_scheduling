# -*- coding: utf-8 -*-
"""修論審査会の発表スライド（build_pptx_happyou.py）に貼る図のうち，発表の図（doc/presentation_materials/assets/）に
日本語版がないものと，図の中の文字を予稿の用語に合わせるものを figures/ に作る。

  figures/anytime4.png：追加の評価のスライドの全域 HV の推移（ta21S・ta21L・la36S・la36L の 2×2）。
    APIEMS 2026 の英語版 v2 の図と同じ関数（make_talk_figures_en.py の fig_anytime4）で，文字を日本語のまま描く。
  figures/front_ta21L.png：代表シナリオ ta21L の Pareto フロント（発表の図 front_ta21L_v2.png と同じ関数）。
  figures/anytime.png：予備の全域 HV の推移（ta21S・la36L．発表の図 anytime.png と同じ関数）。

図の中の「演算子」は，交叉や突然変異と区別するため「安定性誘導演算子」と書く（WORDS）。

他の図は発表の図の日本語版をそのまま使う。
usage: python make_figures_happyou.py [図の名前 ...]   （例：anytime4．省けば全て．データの読み込みに数分かかる）
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TALK = os.path.normpath(os.path.join(HERE, "..", "..", "presentation_materials"))
FIG = os.path.join(HERE, "figures")
sys.path.insert(0, TALK)

import matplotlib.text as mtext   # noqa: E402

import make_talk_figures as F      # noqa: E402
import make_talk_figures_v2 as F2  # noqa: E402
import make_talk_figures_en as FE  # noqa: E402  import すると図の文字を英語にする仕掛けがかかるので，すぐ外す

# 図の中の文字：発表の図の文字 → このスライドの文字
WORDS = {"(a) 演算子なし": "(a) 安定性誘導演算子なし", "演算子なし（a）": "(a) のフロント", "演算子なし": "安定性誘導演算子なし"}


def _set_text(self, s):
    FE._set_text_ja(self, WORDS.get(s, s))


mtext.Text.set_text = _set_text
F.style = FE._style_ja
# 発表の図の関数の保存名 → このフォルダでの名前
NAMES = {"anytime4_v2.png": "anytime4.png", "front_ta21L_v2.png": "front_ta21L.png"}
LEGEND_MAX = 0.985   # 図の上に 1 行で置く凡例の幅の上限（図の幅に対する比）


def _save(fig, name):
    """図の上の 1 行の凡例を，図の左右の中央に置き，図の幅に収まるまで文字を小さくしてから保存する。"""
    for lg in fig.legends:
        lg.set_bbox_to_anchor((0.5, 1.0), transform=fig.transFigure)
        while lg.get_window_extent(fig.canvas.get_renderer()).width > LEGEND_MAX * fig.bbox.width:
            for t in lg.get_texts():
                t.set_fontsize(t.get_fontsize() - 0.5)
    FE._save_ja(fig, NAMES.get(name, name))


F.save = F2.save = _save


def main():
    os.makedirs(FIG, exist_ok=True)
    F.OUT = FIG   # 保存先を figures/ にする（発表の図のフォルダには書かない）
    F.style()
    M, S = F.load()
    figs = {"anytime4": lambda: FE.fig_anytime4(M), "front_ta21L": lambda: F2.fig_front_v2(M, S), "anytime": lambda: F.fig_anytime(M, S)}
    for name in sys.argv[1:] or figs:
        figs[name]()
    print("done.")


if __name__ == "__main__":
    main()
