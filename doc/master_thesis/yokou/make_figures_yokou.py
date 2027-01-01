#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修士論文 予稿（A4・2 段組・4 ページ）の図 1〜4 を生成する。

  figures/fig1_concept.png        図1 仮説の模式図（(a) 仮説 1・(b) 仮説 2）
  figures/fig2_front_ta21L.png    図2 ta21L の Pareto フロント（(a) 安定性誘導演算子なし・(b) PR を組み込む）
  figures/fig3_highstab_all8.png  図3 全 8 シナリオの高安定 HV（各シナリオの最良値＝1）
  figures/fig4_anytime.png        図4 全域 HV の時間推移（ta21S・la36L）
  figures/_gray/                  上の 4 点のグレースケール版（白黒印刷での見え方の確認用）

図は予稿の 1 段の幅（3.20in＝230.3pt）で描き，縮小せずに等倍で貼る前提にする。図中の文字は
印刷の大きさで目盛 7pt・軸ラベル 7.5pt（本文は 9pt）。保存後に上下の余白だけを 1pt に詰める
（幅は切らない＝貼るときの倍率が変わらない）。

データ・集計・配色は既存のスクリプトを import して使う（どちらも変更しない）:
  doc/paper_apiems2026_v2/make_figures_v2.py      読み込み・中央値の試行・試行ごとのフロント・全域 HV の推移
  doc/presentation_materials/make_talk_figures.py 模式図の座標・シナリオの略称と並び順
符号化（白黒でも区別できるよう，意味を 2 つ以上の手がかりで表す）:
  探索構造 = 色＋明度＋記号（ILS: 橙 L=130・○，Memetic: 緑 L=63・□，演算子の経路: 茶 L=31・◇）
  演算子   = 図4 では線種（なし: 実線，PR-k: 破線，PR: 点線）。図3 では横軸の 3 水準
  明度は L=0.299R+0.587G+0.114B（PIL の convert('L') と同じ式）。系列の色は L<=130・間隔 32 以上。
  細い描画（図4 の点線・破線）は明度だけでは白黒で見分けにくいので，線幅でも分ける
  （ILS 系＝太く淡い線，Memetic 系＝細く濃い線）。
  記号が重なる図2・図3 では ILS の○を Memetic の□より大きくし，重なっても○の縁が□の外に残るようにする。
  重ね順は系列で固定する（Memetic を上に描く）。
データ: experiments/core_comparison_v3/results/main_v1/（_summary_data.pkl と raw JSON。git 管理外）
usage: python make_figures_yokou.py
"""
import os
import sys

sys.dont_write_bytecode = True  # import する既存スクリプトのフォルダに .pyc を書かない

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(DOC, 'paper_apiems2026_v2'))
sys.path.insert(0, os.path.join(DOC, 'presentation_materials'))
import make_figures_v2 as M    # noqa: E402  （import 時に rcParams を英語論文用に書き換えるので style() で戻す）
import make_talk_figures as F  # noqa: E402

OUT = os.path.join(HERE, 'figures')
GRAY = os.path.join(OUT, '_gray')
DPI = 400
COLW = 3.20  # 予稿の 1 段の幅 (in)＝4606 twips＝230.3pt

C_ILS, C_MEM, C_MPR = M.C_ILS, M.C_MEM, M.C_MPR  # L = 130 / 63 / 31
M_ILS, M_MEM, M_MPR = M.M_ILS, M.M_MEM, M.M_MPR  # ○ / □ / ◇
BAND_FACE, BAND_EDGE = M.BAND_FACE, M.BAND_EDGE  # 高安定領域の網掛け（L=235）とその境界・ラベル（L=92）
GRID = '#DDDDDD'
FS = 7.0     # 目盛・凡例・図中のラベル
FS_L = 7.5   # 軸ラベル・パネルの見出し

# 図2・図3 の記号の大きさ（scatter の s＝pt²）。○の直径 4.2pt は□の対角線 4.0pt より大きいので，
# 同じ座標に重なっても○の縁が□の外に残る
S_ILS, S_MEM = 17.6, 8.0


def style():
    plt.rcParams.update({
        # 既存の日本語の図（発表・JIMA 予稿）と同じく Meiryo。数式は DejaVu Sans
        'font.family': 'Meiryo',
        'mathtext.fontset': 'dejavusans',
        'axes.unicode_minus': False,
        'font.size': FS,
        'axes.titlesize': FS_L,
        'axes.labelsize': FS_L,
        'xtick.labelsize': FS,
        'ytick.labelsize': FS,
        'legend.fontsize': FS,
        'text.color': 'black',
        'axes.labelcolor': 'black',
        'axes.edgecolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.minor.width': 0.4,
        'ytick.minor.width': 0.4,
        'xtick.major.size': 2.2,
        'ytick.major.size': 2.2,
        'xtick.minor.size': 1.3,
        'ytick.minor.size': 1.3,
        'xtick.major.pad': 1.5,
        'ytick.major.pad': 1.5,
        'axes.labelpad': 2.0,
        'axes.titlepad': 2.5,
        'legend.frameon': False,
        'legend.borderpad': 0.2,
        'legend.borderaxespad': 0.3,
        'legend.labelspacing': 0.3,
        'legend.handletextpad': 0.4,
        'legend.columnspacing': 1.2,
        'figure.dpi': DPI,
    })


def despine(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def save(fig, name):
    """保存してから上下の余白を 1pt に詰め，グレースケール版を _gray/ に書く。

    横幅は切らない（予稿には幅 3.20in で貼るので，幅を変えると図中の文字の大きさが変わる）。
    グレースケールは PIL の convert('L')＝L=0.299R+0.587G+0.114B（白黒印刷の変換と同じ式）。
    """
    os.makedirs(GRAY, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, facecolor='white')
    plt.close(fig)
    im = Image.open(path).convert('RGB')
    a = np.asarray(im.convert('L'))
    rows = np.where((a < 250).any(axis=1))[0]
    if len(rows):
        m = max(1, round(DPI / 72.0))
        top, bot = max(0, rows[0] - m), min(a.shape[0], rows[-1] + 1 + m)
        im = im.crop((0, top, im.width, bot))
    im.save(path, dpi=(DPI, DPI))
    im.convert('L').save(os.path.join(GRAY, name), dpi=(DPI, DPI))
    print(f' -> {name}  {im.width / DPI:.2f} x {im.height / DPI:.2f} in')


def legend_top(fig, handles, labels, ncol, **kw):
    """図の上端に凡例を置き，凡例の下端（図の割合）を返す（tight_layout の rect の上端に使う）。"""
    leg = fig.legend(handles, labels, loc='upper center', ncol=ncol, bbox_to_anchor=(0.5, 1.0),
                     borderaxespad=0.0, **kw)
    fig.canvas.draw()
    return leg.get_window_extent().transformed(fig.transFigure.inverted()).y0


# ====================================================================== 図1 仮説の模式図

# 座標は発表の模式図（make_talk_figures の _front_curve・MX/MY・IX/IY・_pr_path・BAND_HI）をそのまま使う。
# APIEMS 論文の図1 と同じ乱数・同じ点で，帯の端だけ 0.30 → 0.40（段幅でも「高安定領域」が 1 行で入る）
BAND_HI = F.BAND_HI
S_CON = 9.0  # 模式図の記号（pt²）


def _arrow_chain(ax, xs, ys, color, alpha=1.0, first_shrink=2.4):
    for i in range(len(xs) - 1):
        ax.annotate('', xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=0.5, mutation_scale=4.2,
                                    alpha=alpha, shrinkA=first_shrink if i == 0 else 2.0,
                                    shrinkB=2.3),
                    zorder=5)


FRONT_INK = '#6F6F6F'  # 模式図の Pareto フロント（破線）とその名前


def _concept_plane(ax, title):
    ax.axvspan(0, BAND_HI, facecolor=BAND_FACE, lw=0, zorder=0)
    ax.axvline(BAND_HI, color=BAND_EDGE, lw=0.6, ls=':', zorder=1)
    ax.text(BAND_HI / 2, 0.0, '高安定領域', ha='center', va='bottom', fontsize=FS, color=BAND_EDGE)
    xs = np.linspace(0, 1, 200)
    ax.plot(xs, F._front_curve(xs), ls=(0, (4.0, 2.6)), color=FRONT_INK, lw=0.7, zorder=1)
    ax.plot([0], [0.95], marker='*', ms=7.5, color='black', mew=0, zorder=7, clip_on=False)
    ax.text(0.04, 0.975, '$S_p$', ha='left', va='bottom', fontsize=FS_L)
    ax.set_xlim(-0.02, 1.02)
    # 下端は発表の模式図（0.05）より下げ，曲線の右下にフロントの名前を置く余白をとる
    ax.set_ylim(-0.04, 1.10)
    ax.set_xticks([0])
    ax.set_xticklabels(['0'])
    ax.set_yticks([])
    ax.set_xlabel('順序偏差 $D$')
    ax.set_title(title, loc='left')
    despine(ax)


def _concept_mem(ax, alpha):
    # 集団は 1 つの点群として同じ大きさ・同じ濃さで描く（非劣解かどうかで区別しない）
    ax.scatter(np.r_[F.MX, F.MEM_FX], np.r_[F.MY, F.MEM_FY], s=S_CON, marker=M_MEM, color=C_MEM,
               alpha=alpha, lw=0, zorder=3)


def _concept_ils(ax, alpha):
    ax.scatter(F.IX, F.IY, s=S_CON, marker=M_ILS, color=C_ILS, alpha=alpha, lw=0, zorder=4)
    _arrow_chain(ax, np.r_[0.0, F.IX], np.r_[0.95, F.IY], C_ILS, alpha, first_shrink=3.2)  # ★から出発


def fig1_concept():
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.80), sharey=True)
    for ax, title in zip(axes, ('(a) 仮説 1', '(b) 仮説 2')):
        _concept_plane(ax, title)

    # (a) 仮説 1：単点探索は S_p から少しずつ変える（★から続く軌道），多点探索の解は S_p から離れて散らばる
    ax = axes[0]
    _concept_mem(ax, 0.9)
    _concept_ils(ax, 1.0)
    ax.text(0.03, 0.47, '単点探索\n（ILS）', ha='left', va='top', fontsize=FS, color=C_ILS,
            linespacing=1.15)
    ax.text(0.99, 1.07, '多点探索\n（Memetic）', ha='right', va='top', fontsize=FS, color=C_MEM,
            linespacing=1.15)

    # (b) 仮説 2：多点探索の個体から S_p へ向かう安定性誘導演算子の経路（◇は経路上の解）
    ax = axes[1]
    _concept_mem(ax, 0.26)
    _concept_ils(ax, 0.30)
    pr_x, pr_y = F._pr_path()  # 始点は多点探索の個体（黒縁の□）にスナップ済み
    ax.scatter(pr_x[1:], pr_y[1:], s=S_CON + 1.0, marker=M_MPR, color=C_MPR, lw=0, zorder=6)
    ax.scatter([pr_x[0]], [pr_y[0]], s=S_CON, marker=M_MEM, color=C_MEM, edgecolor='black', lw=0.5,
               zorder=6)
    _arrow_chain(ax, pr_x, pr_y, C_MPR)
    ax.text(0.99, 1.07, '安定性誘導\n演算子', ha='right', va='top', fontsize=FS, color=C_MPR,
            linespacing=1.15)

    axes[0].set_ylabel('総所要時間 $MS$')
    fig.tight_layout(pad=0.3, w_pad=0.9)
    # 破線の名前は (a) だけに付ける（(b) は同じ曲線）。配置が決まってから置く（角度を表示座標で測るため）
    _curve_label(axes[0], 'Pareto フロント', xc=0.70, gap_pt=2.0)
    save(fig, 'fig1_concept.png')


def _curve_label(ax, text, xc, gap_pt):
    """模式図の Pareto フロント（破線）の名前を，x=xc での接線に沿わせて曲線のすぐ下に置く。

    文字の中心を接点に合わせて接線の向きに回す。曲線は下に凸なので接線より上にあり，
    文字の両端でも曲線とは重ならない（端ほど曲線から離れる）。
    """
    ax.figure.canvas.draw()
    h = 0.01
    p0 = ax.transData.transform((xc - h, F._front_curve(xc - h)))
    p1 = ax.transData.transform((xc + h, F._front_curve(xc + h)))
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    nx, ny = np.sin(np.radians(ang)), -np.cos(np.radians(ang))  # 接線に垂直で下向き（表示座標）
    ax.annotate(text, xy=(xc, F._front_curve(xc)), xytext=(gap_pt * nx, gap_pt * ny),
                textcoords='offset points', rotation=ang, rotation_mode='anchor', ha='center',
                va='top', fontsize=FS, color=FRONT_INK)


# ====================================================================== 図2 ta21L の Pareto フロント

FRONT_PROB = 'ta21_ta21_high'  # ta21L
GHOST_LW, GHOST_ALPHA = 3.2, 0.30  # (b) に重ねる演算子なしの ILS・Memetic（薄い帯）
FRONT_LW = 0.9


def _stair(ax, pf, xr, **kw):
    """非劣解（D 昇順）を階段で結び，最後の点から軸の右端の外まで水平に延ばす。"""
    ax.step(np.r_[pf[:, 1], 10 * xr], np.r_[pf[:, 0], pf[-1, 0]], where='post',
            solid_capstyle='butt', **kw)


def fig2_front(S, prob=FRONT_PROB):
    """発表 v2 の fig_front_v2 と同じ中身（各手法で全域 HV が中央値の試行の非劣解）を段幅で左右に並べる。

    横軸は (b) の非劣解がすべて入る範囲で切る（(a) の Memetic の D が大きい側の点は右端の外に出て，
    線だけが続く）。両パネルは同じ軸で，縦軸の目盛の数字と軸ラベルは左のパネルにだけ付ける。(b) には (a) の
    2 手法を薄い帯で重ね，Memetic が演算子でどこから動いたかと，演算子なしの ILS との重なりを読めるように
    する（発表 v2 の図と同じ）。凡例は 2 本の帯を 1 項目（(a) のフロント）にまとめる。パネルの幅が段の半分ほどで
    高安定領域の帯が狭いので，「高安定領域」は 2 行に分けて帯の見えている部分の中央に置く。
    """
    keys = ('ils_baseline', 'memetic_ls', 'ils_pr', 'memetic_pr')
    mt = {k: M.median_trial(S, prob, k) for k in keys}
    pf = {k: M.trial_pareto(prob, k, mt[k]) for k in keys}
    p50 = S[prob]['thresholds']['P50']
    init_ms = float(S[prob]['init_ms'])
    xhi = 1.08 * max(pf[k][:, 1].max() for k in ('ils_pr', 'memetic_pr'))
    ymin = min(p[:, 0].min() for p in pf.values())
    span = init_ms - ymin

    print(f'  [図2] {F.TAG[prob]}: P50={p50:g}, S_p の順序を保った解の MS={init_ms:g}, '
          f'横軸の右端 D={xhi:.1f}')
    for k in keys:
        hv = np.asarray(S[prob]['union_hv_pt'][k], float)
        print(f'    {k:14s} 中央値の試行 t{mt[k]:03d}（全域 HV {hv[mt[k]]:.4f}＝昇順 {len(hv) // 2 + 1} 番目／'
              f'{len(hv)}） 非劣解 {len(pf[k])} 点（D<P50: {int((pf[k][:, 1] < p50).sum())} 点，'
              f'右端の外: {int((pf[k][:, 1] > xhi).sum())} 点） D={pf[k][:, 1].min():g}〜'
              f'{pf[k][:, 1].max():g}, MS={pf[k][:, 0].min():g}〜{pf[k][:, 0].max():g}')

    panels = [('(a) 安定性誘導演算子なし',
               [('ils_baseline', 'ILS', C_ILS, M_ILS, S_ILS), ('memetic_ls', 'Memetic', C_MEM, M_MEM, S_MEM)],
               []),
              ('(b) PR を組み込む',
               [('ils_pr', 'ILS＋PR', C_ILS, M_ILS, S_ILS), ('memetic_pr', 'Memetic＋PR', C_MEM, M_MEM, S_MEM)],
               [('ils_baseline', C_ILS), ('memetic_ls', C_MEM)])]
    xlo = -0.03 * xhi
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.85), sharex=True, sharey=True)
    for ax, (title, strong, ghost) in zip(axes, panels):
        hs, ls_ = [], []
        for key, label, color, mk, s in strong:
            _stair(ax, pf[key], xhi, color=color, lw=FRONT_LW, zorder=3)
            ax.scatter(pf[key][:, 1], pf[key][:, 0], s=s, marker=mk, color=color, edgecolor='black',
                       lw=0.3, zorder=6 if mk == M_MEM else 5)
            hs.append(Line2D([], [], color=color, lw=FRONT_LW, marker=mk, ms=np.sqrt(s), mfc=color,
                             mec='black', mew=0.3))
            ls_.append(label)
        for key, color in ghost:
            _stair(ax, pf[key], xhi, color=color, lw=GHOST_LW, alpha=GHOST_ALPHA, zorder=2)
        if ghost:
            hs.append(tuple(Line2D([], [], color=c, lw=GHOST_LW, alpha=GHOST_ALPHA, solid_capstyle='butt')
                            for _k, c in ghost))
            ls_.append('(a) のフロント')
        ax.axvspan(-1e9, p50, facecolor=BAND_FACE, lw=0, zorder=0)
        ax.axvline(p50, color=BAND_EDGE, lw=0.6, ls=':', zorder=1)
        ax.text((xlo + p50) / 2, ymin - 0.085 * span, '高安定\n領域', ha='center', va='bottom',
                fontsize=FS, color=BAND_EDGE, linespacing=1.1)
        ax.plot([0], [init_ms], marker='*', ms=7.5, color='black', mew=0, zorder=7, clip_on=False)
        # ★の右に 5pt 離して置く（データ座標で離すとパネルの幅で間隔が変わる）
        ax.annotate('$S_p$', xy=(0, init_ms), xytext=(5, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=FS_L)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ymin - 0.10 * span, init_ms + 0.10 * span)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(title, loc='left')
        ax.set_xlabel('順序偏差 $D$')
        ax.grid(color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        despine(ax)
        ax.legend(hs, ls_, loc='upper right', handlelength=1.8,
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    axes[0].set_ylabel('総所要時間 $MS$')
    fig.tight_layout(pad=0.3, w_pad=0.5)
    save(fig, 'fig2_front_ta21L.png')


# ====================================================================== 図3 全 8 シナリオの高安定 HV

HOSTS3 = [('ILS', ['ils_baseline', 'ils_repair', 'ils_pr'], C_ILS, M_ILS, np.sqrt(S_ILS), 3),
          ('Memetic', ['memetic_ls', 'memetic_repair', 'memetic_pr'], C_MEM, M_MEM, np.sqrt(S_MEM), 4)]
TABLE_METHODS = [('ils_baseline', 'ILS'), ('ils_repair', 'ILS＋PR-k'), ('ils_pr', 'ILS＋PR'),
                 ('ga', 'GA'), ('memetic_ls', 'Memetic'), ('memetic_repair', 'Memetic＋PR-k'),
                 ('memetic_pr', 'Memetic＋PR')]


def highstab_table(S):
    """各シナリオで 7 手法（参考の GA を含む）の中央値の最大を 1 とした高安定 HV の中央値を返す。

    {prob: (best, {method: 正規化した中央値})}。正規化は定数倍なので，正規化値の中央値＝中央値/best。
    """
    tab = {}
    for prob in F.ORDER:
        per = S[prob]['highstab_hv_pt']
        meds = {m: float(np.median(np.asarray(per[m], float))) for m in F.ALL7 if len(per.get(m, []))}
        best = max(meds.values())
        tab[prob] = (best, {m: v / best for m, v in meds.items()})
    return tab


def print_highstab_table(tab):
    print('  [図3] 高安定 HV の中央値（各シナリオで 7 手法の中央値の最大＝100%）')
    print('    | シナリオ | 最良値（正規化 HV） | ' + ' | '.join(lb for _, lb in TABLE_METHODS) + ' |')
    print('    |---|---|' + '---|' * len(TABLE_METHODS))
    for prob, (best, nm) in tab.items():
        arg = max(nm, key=nm.get)
        print(f'    | {F.TAG[prob]} | {best:.4f}（{dict(TABLE_METHODS)[arg]}） | '
              + ' | '.join(f'{100 * nm[m]:.1f}' for m, _ in TABLE_METHODS) + ' |')


def fig3_highstab(S):
    """発表 v2 の fig_highstab_v2 と同じ中身（最良値＝1 に正規化，中央値と四分位範囲，有意記号なし）。"""
    tab = highstab_table(S)
    print_highstab_table(tab)
    x = np.arange(3)
    fig, axes = plt.subplots(2, 4, figsize=(COLW, 2.10), sharex=True, sharey=True)
    for ax, prob in zip(axes.flat, F.ORDER):
        per = S[prob]['highstab_hv_pt']
        best = tab[prob][0]
        for host, keys, color, mk, ms, z in HOSTS3:
            vals = [np.asarray(per[m], float) / best for m in keys]
            med = np.array([np.median(v) for v in vals])
            lo = np.array([np.percentile(v, 25) for v in vals])
            hi = np.array([np.percentile(v, 75) for v in vals])
            ax.errorbar(x, med, yerr=[med - lo, hi - med], marker=mk, ms=ms, color=color, mec='white',
                        mew=0.4, lw=1.1, capsize=1.6, capthick=0.6, elinewidth=0.6, zorder=z)
        ax.set_title(F.TAG[prob], pad=2.0)
        ax.set_xticks(x)
        ax.set_xticklabels(['なし', 'PR-$k$', 'PR'])
        ax.set_xlim(-0.32, 2.32)
        ax.set_ylim(0, 1.22)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(['0', '0.5', '1'])
        ax.grid(axis='y', color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', length=1.6)
        despine(ax)
    hs = [Line2D([], [], color=c, lw=1.1, marker=mk, ms=ms, mec='white', mew=0.4)
          for _h, _k, c, mk, ms, _z in HOSTS3]
    top = legend_top(fig, hs, [h[0] for h in HOSTS3], ncol=2, handlelength=2.2, columnspacing=2.5)
    left, bottom = 0.20 / COLW, 0.135 / 2.10  # 図の縦軸ラベル・横軸ラベルのぶん
    fig.tight_layout(pad=0.25, h_pad=0.5, w_pad=0.35, rect=(left, bottom, 1, top - 0.01))
    p0, p1 = axes[0, 0].get_position(), axes[1, 3].get_position()
    fig.text(0.004, (p0.y1 + p1.y0) / 2, '高安定 HV（最良値＝1）', rotation=90, ha='left', va='center',
             fontsize=FS_L)
    fig.text((p0.x0 + p1.x1) / 2, 0.004, '安定性誘導演算子', ha='center', va='bottom', fontsize=FS_L)
    save(fig, 'fig3_highstab_all8.png')
    return tab


# ====================================================================== 図4 全域 HV の時間推移

ANYTIME_PROBS = M.ANYTIME_PROBS  # ('ta21_ta21_delay97', 'la36_la36_large')＝ta21S・la36L
LW_ILS, LW_MEM = 1.5, 0.95       # ILS 系＝太く淡い線，Memetic 系＝細く濃い線
ANYTIME_STYLE = [('ils_baseline', 'ILS', C_ILS, 'none'), ('ils_repair', 'ILS＋PR-$k$', C_ILS, 'repair'),
                 ('ils_pr', 'ILS＋PR', C_ILS, 'pr'),
                 ('memetic_ls', 'Memetic', C_MEM, 'none'),
                 ('memetic_repair', 'Memetic＋PR-$k$', C_MEM, 'repair'),
                 ('memetic_pr', 'Memetic＋PR', C_MEM, 'pr')]


def _op_style(op, lw):
    """演算子の線種を，線幅によらない pt 単位の長さで返す（matplotlib は線種の長さを線幅倍するので割り戻す）。

    PR-k: 長さ 3.6pt の破線（間隔 1.6pt，端は平ら）。PR: 直径＝線幅の丸い点を周期 3.0pt で並べる。
    """
    if op == 'none':
        return dict(ls='-', solid_capstyle='butt')
    if op == 'repair':
        return dict(ls=(0, (3.6 / lw, 1.6 / lw)), dash_capstyle='butt')
    per = 3.0 / lw
    return dict(ls=(0, (0.05, per - 0.05)), dash_capstyle='round')


def fig4_anytime(S):
    """APIEMS v2 の fig_anytime と同じ計算（時刻 t までに 10 重みの探索が訪問した点を合わせた全域 HV を
    試行ごとに求め，10 試行の中央値をとる）。横軸は描く 6 手法がすべて最終値の 99.5% に達した時刻の
    1.25 倍で切る（M._anytime_cut）。GA は曲線を描かず，正規化と時間の格子の母集団にだけ入れる。"""
    methods = [k for k, *_ in ANYTIME_STYLE]
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.80))
    for ax, prob, tag in zip(axes, ANYTIME_PROBS, 'ab'):
        t, cur = M._anytime_curves(prob, methods + ['ga'])
        cut = M._anytime_cut(t, cur)
        print(f'  [図4] {F.TAG[prob]}: 横軸 {t[0]:.2f}〜{cut:.1f} s（格子の終端 {t[-1]:.1f} s）')
        for key, _label, color, op in ANYTIME_STYLE:
            med = cur[key][0]
            hv = np.asarray(S[prob]['union_hv_pt'][key], float)
            print(f'    {key:14s} 曲線の終点 {med[-1]:.4f}／全域 HV の中央値 {np.median(hv):.4f}')
        for key, label, color, op in ANYTIME_STYLE:  # ILS 系を先に，Memetic 系を上に描く
            lw = LW_ILS if color == C_ILS else LW_MEM
            ax.plot(t, cur[key][0], color=color, lw=lw, label=label,
                    zorder=3 if color == C_ILS else 4, **_op_style(op, lw))
        ax.set_xscale('log')
        ax.set_xlim(t[0], cut)
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=10))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f'{v:g}'))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f'{v:g}'))
        ax.set_title(f'({tag}) {F.TAG[prob]}', loc='left')
        ax.set_xlabel('計算時間 [s]')
        ax.grid(color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        despine(ax)
    axes[0].set_ylabel('全域 HV')
    hs, ls_ = axes[0].get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]  # 3 列×2 行で，列＝演算子（なし・PR-k・PR），行＝探索構造（ILS・Memetic）
    top = legend_top(fig, [hs[i] for i in order], [ls_[i] for i in order], ncol=3, handlelength=2.4,
                     columnspacing=1.0)
    fig.tight_layout(pad=0.25, w_pad=0.8, rect=(0, 0, 1, top - 0.01))
    save(fig, 'fig4_anytime.png')


# ====================================================================== 白黒の確認

def check_lightness():
    """系列の色の明度（L=0.299R+0.587G+0.114B）を表示する。約束: L<=130，系列間 32 以上。"""
    def L(hexc):
        r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
        return 0.299 * r + 0.587 * g + 0.114 * b
    vals = {'ILS': L(C_ILS), 'Memetic': L(C_MEM), '演算子の経路': L(C_MPR)}
    print('  明度 L: ' + '，'.join(f'{k} {v:.0f}' for k, v in vals.items())
          + f'（間隔 {vals["ILS"] - vals["Memetic"]:.0f}・{vals["Memetic"] - vals["演算子の経路"]:.0f}）')


if __name__ == '__main__':
    style()
    check_lightness()
    fig1_concept()
    S = M.load_pkl()
    fig2_front(S)
    fig3_highstab(S)
    fig4_anytime(S)
    print('done.')
