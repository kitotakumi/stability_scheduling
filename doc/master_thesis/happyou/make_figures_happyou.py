# -*- coding: utf-8 -*-
"""修論審査会の発表スライド（build_pptx_happyou.py）に貼る図のうち，発表の図（doc/presentation_materials/assets/）に
日本語版がないものを figures/ に作る。

  figures/anytime4.png：追加の評価のスライドの全域 HV の推移（ta21S・ta21L・la36S・la36L の 2×2）。
    APIEMS 2026 の英語版 v2 の図と同じ関数（make_talk_figures_en.py の fig_anytime4）で，文字を日本語のまま描く。

他の図は発表の図の日本語版をそのまま使う。
usage: python make_figures_happyou.py   （データの読み込みに数分かかる）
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

mtext.Text.set_text = FE._set_text_ja
F.style = FE._style_ja
NAMES = {"anytime4_v2.png": "anytime4.png"}   # fig_anytime4 の保存名 → このフォルダでの名前


def _save(fig, name):
    FE._save_ja(fig, NAMES.get(name, name))


F.save = F2.save = _save


def main():
    os.makedirs(FIG, exist_ok=True)
    F.OUT = FIG   # 保存先を figures/ にする（発表の図のフォルダには書かない）
    F.style()
    M, _S = F.load()
    FE.fig_anytime4(M)
    print("done.")


if __name__ == "__main__":
    main()
