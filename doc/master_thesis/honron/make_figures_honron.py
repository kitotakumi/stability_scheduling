#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修士論文 本論の図を生成する（figures/ に PNG，figures/_gray/ にグレースケール版）。

  第 1 章  fig1_1_gantt.png          図 1.1 作業の遅延と再スケジューリングの例（3 ジョブ・3 機械）
           fig1_2_plane.png          図 1.2 処理順序の変更量と MS の平面（模式図）
  第 2 章  fig2_1_hypotheses.png     図 2.1 仮説の模式図（(a) 仮説 1・(b) 仮説 2）
  第 3 章  fig3_1_d_example.png      図 3.1 順序偏差 D の計算例（1 台の機械）
  第 4 章  fig4_1_pr_path.png        図 4.1 PR の経路の例（1 台の機械）
  第 6 章  fig6_1_front_ta21L.png    図 6.1 ta21L の Pareto フロント（(a) 演算子なし・(b) PR）
           fig6_2_highstab_all8.png  図 6.2 全 8 シナリオの高安定 HV（各シナリオの最良値＝1）
           fig6_3_anytime.png        図 6.3 全域 HV の時間推移（ta21S・la36L）
  第 7 章  fig7_*.png                第 7 章の図（make_figures_ch7 を参照）

本論の本文幅は 150mm（A4・左右余白 30mm）＝5.91in。結果の図は幅 FIG_W（5.6in）で描き，等倍で貼る
（保存後に上下の余白だけを詰める＝幅は変えない）。図中の文字は目盛・凡例 9pt，軸ラベル 9.5pt（本文は 11pt）。

第 6 章の図は予稿の図 2〜4（yokou/make_figures_yokou.py）と同じデータ・同じ符号化で，本論の大きさに描き直す
（予稿のスクリプトは import して部品と配色を使い，変更しない）。符号化：
  探索構造 = 色＋明度＋記号（ILS: 橙・○，Memetic: 緑・□，演算子の経路: 茶・◇）
  演算子   = 図 6.3 では線種（なし: 実線，PR-k: 破線，PR: 点線）。図 6.2 では横軸の 3 水準
データ: experiments/core_comparison_v3/results/main_v1/（_summary_data.pkl と raw JSON。git 管理外）
usage: python make_figures_honron.py [図の名前の一部 ...]   （引数なしで全部）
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
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', 'yokou')))
import make_figures_yokou as Y  # noqa: E402  （M＝make_figures_v2・F＝make_talk_figures も Y 経由で使う）

M, F = Y.M, Y.F
OUT = os.path.join(HERE, 'figures')
GRAY = os.path.join(OUT, '_gray')
DPI = 400
FIG_W = 5.6          # 結果の図の幅 (in)．本文幅 5.91in より少し狭い
FS, FS_L = 9.0, 9.5  # 目盛・凡例・図中のラベル／軸ラベル・パネルの見出し

C_ILS, C_MEM, C_MPR = Y.C_ILS, Y.C_MEM, Y.C_MPR
M_ILS, M_MEM, M_MPR = Y.M_ILS, Y.M_MEM, Y.M_MPR
BAND_FACE, BAND_EDGE, GRID = Y.BAND_FACE, Y.BAND_EDGE, Y.GRID
FRONT_INK = Y.FRONT_INK

# 記号の大きさ（pt²）。予稿（7pt の図）の (9/7)² 倍。○の直径は□の対角線より大きく，重なっても○の縁が残る
S_ILS, S_MEM = 29.0, 13.2


def style():
    """予稿の rcParams を本論の文字の大きさで設定する（Y の部品が参照する Y.FS・Y.FS_L も合わせる）。"""
    Y.FS, Y.FS_L = FS, FS_L
    Y.style()
    plt.rcParams.update({
        'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8, 'xtick.minor.size': 1.6,
        'ytick.minor.size': 1.6, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0,
        'axes.labelpad': 3.0, 'axes.titlepad': 3.5,
    })


despine = Y.despine


def save(fig, name):
    """保存してから上下の余白を 1pt に詰め，グレースケール版を _gray/ に書く（幅は変えない）。"""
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


# ====================================================================== 図 1.1 遅延と再スケジューリングの例

# 3 ジョブ・3 機械の例（総当たりで探した例．S_p の MS=14 はこの問題の最適値）。番号は 0 始まり
ROUTES = [[0, 1, 2], [2, 0, 1], [0, 2, 1]]       # J1: M1→M2→M3，J2: M3→M1→M2，J3: M1→M3→M2
PTIME = [[2, 3, 5], [5, 2, 2], [5, 2, 2]]
SP_ORDER = {0: [(0, 0), (2, 0), (1, 1)], 1: [(0, 1), (1, 2), (2, 2)], 2: [(1, 0), (0, 2), (2, 1)]}
DELAY_OP, DELAY = (0, 1), 2                      # M2 の J1 が 2 だけ長くかかる
SWAP_ORDER = {0: SP_ORDER[0], 1: SP_ORDER[1], 2: [(1, 0), (2, 1), (0, 2)]}  # M3 で J1 と J3 を入れ替え


def _schedule(orders, dur=None, frozen=None, tr=0):
    """semi-active に開始時刻を決める。frozen の作業は時刻を固定し，それ以外は tr 以降に置く。"""
    dur = dur or {}
    frozen = frozen or {}
    start, end = {}, {}
    mpos = {m: 0 for m in orders}
    jpos = [0] * len(ROUTES)
    mfree = {m: 0 for m in orders}
    jfree = [0] * len(ROUTES)
    total = sum(len(r) for r in ROUTES)
    while len(end) < total:
        moved = False
        for m, seq in orders.items():
            if mpos[m] >= len(seq):
                continue
            j, k = seq[mpos[m]]
            if jpos[j] != k:
                continue
            if (j, k) in frozen:
                s, e = frozen[(j, k)]
            else:
                s = max(mfree[m], jfree[j], tr)
                e = s + dur.get((j, k), PTIME[j][k])
            start[(j, k)], end[(j, k)] = s, e
            mfree[m] = jfree[j] = e
            mpos[m] += 1
            jpos[j] += 1
            moved = True
        if not moved:
            raise ValueError('実行不可能な処理順序')
    return start, end


def _seq_dev(o1, o2, ops):
    tot = 0
    for m in o1:
        r1 = {op: i for i, op in enumerate([x for x in o1[m] if x in ops])}
        r2 = {op: i for i, op in enumerate([x for x in o2[m] if x in ops])}
        tot += sum(abs(r1[op] - r2[op]) for op in r1)
    return tot


JOB_FACE = {0: '#FFFFFF', 1: '#C8C8C8', 2: '#7A7A7A'}   # J1 白・J2 淡い灰・J3 濃い灰（白黒でも区別できる）
JOB_TEXT = {0: 'black', 1: 'black', 2: 'white'}


def fig1_1_gantt():
    sp = _schedule(SP_ORDER)
    dur = {DELAY_OP: PTIME[DELAY_OP[0]][DELAY_OP[1]] + DELAY}
    rs = _schedule(SP_ORDER, dur=dur)
    tr = rs[1][DELAY_OP]
    frozen = {op: (rs[0][op], rs[1][op]) for op in rs[0] if rs[0][op] < tr}
    sw = _schedule(SWAP_ORDER, dur=dur, frozen=frozen, tr=tr)
    free = set(rs[0]) - set(frozen)
    ms = [max(s[1].values()) for s in (sp, rs, sw)]
    print(f'  [図1.1] MS: S_p {ms[0]}，right-shift {ms[1]}，入れ替え {ms[2]}．t_r={tr}，'
          f'凍結 {len(frozen)} 作業・対象 {len(free)} 作業，入れ替えの D={_seq_dev(SP_ORDER, SWAP_ORDER, free)}')

    panels = [('(a) 初期スケジュール $S_p$', sp, SP_ORDER, False),
              ('(b) $S_p$ の処理順序を保った修正', rs, SP_ORDER, True),
              ('(c) M3 で J1 と J3 の処理順序を入れ替えた修正', sw, SWAP_ORDER, True)]
    fig, axes = plt.subplots(3, 1, figsize=(FIG_W, 3.55), sharex=True)
    xmax = 18.0
    for ax, (title, (st, en), orders, delayed), msv in zip(axes, panels, ms):
        for m in range(3):
            y = 2 - m  # M1 を上に
            for (j, k) in orders[m]:
                s, e = st[(j, k)], en[(j, k)]
                ax.add_patch(Rectangle((s, y - 0.34), e - s, 0.68, facecolor=JOB_FACE[j],
                                       edgecolor='black', lw=0.7, zorder=3))
                if delayed and (j, k) == DELAY_OP:  # 予定より長くかかった部分に斜線
                    ax.add_patch(Rectangle((e - DELAY, y - 0.34), DELAY, 0.68, facecolor='none',
                                           edgecolor='black', lw=0.0, hatch='////', zorder=4))
                ax.text((s + e) / 2 - (DELAY / 2 if delayed and (j, k) == DELAY_OP else 0), y,
                        f'J{j + 1}', ha='center', va='center', fontsize=FS, color=JOB_TEXT[j], zorder=5)
        if delayed:
            ax.axvline(tr, color='black', lw=0.8, ls=(0, (2.5, 2.0)), zorder=2)
        ax.axvline(msv, color='black', lw=0.9, zorder=2)
        ax.text(msv + 0.15, 2.62, f'MS={msv}', ha='left', va='center', fontsize=FS)
        ax.set_ylim(-0.6, 2.95)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels(['M1', 'M2', 'M3'])
        ax.tick_params(axis='y', length=0)
        ax.set_xlim(0, xmax)
        ax.set_xticks(range(0, 17, 2))
        ax.set_title(title, loc='left', fontsize=FS_L)
        ax.grid(axis='x', color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for s_ in ('top', 'right', 'left'):
            ax.spines[s_].set_visible(False)
    # (b) の時刻 7 の破線の意味（凍結の境界）と，(c) で入れ替えた 2 作業の印
    axes[1].text(tr - 0.12, 2.62, '時刻 7', ha='right', va='center', fontsize=FS)
    axes[2].text(tr - 0.12, 2.62, '時刻 7', ha='right', va='center', fontsize=FS)
    st, en = sw
    for op in [(2, 1), (0, 2)]:
        axes[2].add_patch(Rectangle((st[op], 0 - 0.34), en[op] - st[op], 0.68, facecolor='none',
                                    edgecolor='black', lw=1.9, zorder=6))
    axes[-1].set_xlabel('時刻')
    fig.tight_layout(pad=0.3, h_pad=0.6)
    save(fig, 'fig1_1_gantt.png')


# ====================================================================== 図 1.2 変更量と MS の平面（模式図）

def _plane(ax, xlabel, band_hi, star_ms=10.0):
    ax.axvspan(0, band_hi, facecolor=BAND_FACE, lw=0, zorder=0)
    ax.axvline(band_hi, color=BAND_EDGE, lw=0.8, ls=':', zorder=1)
    ax.text(band_hi / 2, 0.0, '高安定領域', ha='center', va='bottom', fontsize=FS, color=BAND_EDGE)
    xs = np.linspace(0, 1, 200)
    ax.plot(xs, F._front_curve(xs), ls=(0, (4.0, 2.6)), color=FRONT_INK, lw=0.9, zorder=1)
    ax.plot([0], [0.95], marker='*', ms=star_ms, color='black', mew=0, zorder=7, clip_on=False)
    ax.annotate('$S_p$', xy=(0, 0.95), xytext=(6, 2), textcoords='offset points', ha='left',
                va='bottom', fontsize=FS_L)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.04, 1.10)
    ax.set_xticks([0])
    ax.set_xticklabels(['0'])
    ax.set_yticks([])
    ax.set_xlabel(xlabel)
    despine(ax)


def fig1_2_plane():
    """第 1 章の平面の模式図。非劣解（●）の変更量の中央値を高安定領域の境界にする（定義と同じ形）。"""
    px = np.array([0.05, 0.11, 0.18, 0.26, 0.35, 0.45, 0.56, 0.68, 0.82, 0.97])  # 中央値 0.40
    py = F._front_curve(px)
    band = float(np.median(px))
    fig, ax = plt.subplots(figsize=(3.9, 2.55))
    _plane(ax, '処理順序の変更量', band)
    ax.scatter(px, py, s=20, marker='o', color='#4D4D4D', lw=0, zorder=4)
    ax.set_ylabel('総所要時間 MS')
    fig.tight_layout(pad=0.3)
    Y._curve_label(ax, 'Pareto フロント', xc=0.74, gap_pt=3.0)
    save(fig, 'fig1_2_plane.png')


# ====================================================================== 図 2.1 仮説の模式図

S_CON = 22.0


def _chain(ax, xs, ys, color, alpha=1.0, first_shrink=4.5):
    for i in range(len(xs) - 1):
        ax.annotate('', xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=0.8, mutation_scale=7.0,
                                    alpha=alpha, shrinkA=first_shrink if i == 0 else 3.0, shrinkB=3.4),
                    zorder=5)


def fig2_1_hypotheses():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.65), sharey=True)
    for ax, title in zip(axes, ('(a) 仮説 1', '(b) 仮説 2')):
        _plane(ax, '順序偏差 $D$', F.BAND_HI)
        ax.set_title(title, loc='left')

    def mem(ax, alpha):
        ax.scatter(np.r_[F.MX, F.MEM_FX], np.r_[F.MY, F.MEM_FY], s=S_CON, marker=M_MEM, color=C_MEM,
                   alpha=alpha, lw=0, zorder=3)

    def ils(ax, alpha):
        ax.scatter(F.IX, F.IY, s=S_CON + 4, marker=M_ILS, color=C_ILS, alpha=alpha, lw=0, zorder=4)
        _chain(ax, np.r_[0.0, F.IX], np.r_[0.95, F.IY], C_ILS, alpha, first_shrink=5.5)

    ax = axes[0]
    mem(ax, 0.9)
    ils(ax, 1.0)
    ax.text(0.03, 0.47, '単点探索\n（ILS）', ha='left', va='top', fontsize=FS, color=C_ILS, linespacing=1.15)
    ax.text(0.99, 1.07, '多点探索\n（Memetic）', ha='right', va='top', fontsize=FS, color=C_MEM,
            linespacing=1.15)
    ax = axes[1]
    mem(ax, 0.26)
    ils(ax, 0.30)
    pr_x, pr_y = F._pr_path()
    ax.scatter(pr_x[1:], pr_y[1:], s=S_CON + 3, marker=M_MPR, color=C_MPR, lw=0, zorder=6)
    ax.scatter([pr_x[0]], [pr_y[0]], s=S_CON, marker=M_MEM, color=C_MEM, edgecolor='black', lw=0.7, zorder=6)
    _chain(ax, pr_x, pr_y, C_MPR)
    ax.text(0.99, 1.07, '安定性誘導\n演算子', ha='right', va='top', fontsize=FS, color=C_MPR, linespacing=1.15)
    axes[0].set_ylabel('総所要時間 $MS$')
    fig.tight_layout(pad=0.3, w_pad=1.2)
    Y._curve_label(axes[0], 'Pareto フロント', xc=0.70, gap_pt=3.0)
    save(fig, 'fig2_1_hypotheses.png')


# ====================================================================== 図 3.1・図 4.1 の部品（1 台の機械の処理順序）

BOX_W, BOX_H = 0.78, 0.62


def _row(ax, y, ops, mismatch=(), bold=(), x0=0.0):
    """処理順序を 1 行の箱で描く。mismatch の位置は灰色，bold の位置は太枠。"""
    for i, op in enumerate(ops):
        face = '#CFCFCF' if i in mismatch else 'white'
        ax.add_patch(Rectangle((x0 + i - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H, facecolor=face,
                               edgecolor='black', lw=1.6 if i in bold else 0.7, zorder=3))
        ax.text(x0 + i, y, op, ha='center', va='center', fontsize=FS_L, zorder=4)


def fig3_1_d_example():
    sp, sq = ['J1', 'J2', 'J3', 'J4'], ['J3', 'J1', 'J2', 'J4']
    fig, ax = plt.subplots(figsize=(4.3, 2.05))
    ys = {'sp': 1.55, 'sq': 0.0}
    _row(ax, ys['sp'], sp)
    _row(ax, ys['sq'], sq)
    for i, op in enumerate(sp):
        j = sq.index(op)
        ax.annotate('', xy=(j, ys['sq'] + BOX_H / 2 + 0.03), xytext=(i, ys['sp'] - BOX_H / 2 - 0.03),
                    arrowprops=dict(arrowstyle='-|>', color='#555555', lw=0.8, mutation_scale=7,
                                    shrinkA=0, shrinkB=0), zorder=2)
    ax.text(-0.75, ys['sp'], '$S_p$', ha='right', va='center', fontsize=FS_L)
    ax.text(-0.75, ys['sq'], '$S_q$', ha='right', va='center', fontsize=FS_L)
    for i in range(4):
        ax.text(i, ys['sp'] + BOX_H / 2 + 0.12, f'{i + 1}', ha='center', va='bottom', fontsize=FS,
                color='#555555')
    ax.text(-0.75, ys['sp'] + BOX_H / 2 + 0.12, '順位', ha='right', va='bottom', fontsize=FS, color='#555555')
    # 右側：作業ごとの順位の差とその和
    diffs = [abs(sp.index(op) - sq.index(op)) for op in sp]
    x_tab = 4.35
    ax.text(x_tab, 1.18, '順位の差', ha='left', va='center', fontsize=FS)
    for r, (op, d) in enumerate(zip(sp, diffs)):
        ax.text(x_tab + 0.15, 0.80 - 0.30 * r, f'{op}：{d}', ha='left', va='center', fontsize=FS)
    ax.text(x_tab, 0.80 - 0.30 * 4 - 0.02, f'和：{sum(diffs)}', ha='left', va='center', fontsize=FS)
    ax.set_xlim(-1.45, 5.65)
    ax.set_ylim(-0.75, 2.3)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.tight_layout(pad=0.2)
    save(fig, 'fig3_1_d_example.png')
    print(f'  [図3.1] 順位の差 {diffs}，和 {sum(diffs)}')


def _pr_step(cur, sp, b):
    """4.4.1 項の入れ替え：位置 b に S_p で順位 b の作業を移す（その作業と，位置 b の作業を入れ替える）。"""
    a = cur.index(sp[b])
    nxt = list(cur)
    nxt[a], nxt[b] = nxt[b], nxt[a]
    return nxt, (a, b)


def _dev(cur, sp):
    return sum(abs(sp.index(op) - cur.index(op)) for op in sp)


def fig4_1_pr_path():
    sp = ['J1', 'J2', 'J3', 'J4', 'J5']
    start = ['J3', 'J1', 'J2', 'J5', 'J4']
    rows = [start]
    swaps = []
    for b in (3, 0, 1):  # 不一致の位置を 1 つ選んで合わせる（入れ替える位置の組を図の矢印で示す）
        nxt, ab = _pr_step(rows[-1], sp, b)
        rows.append(nxt)
        swaps.append(ab)
    labels = ['出発解', '中間解', '中間解', '$S_p$（誘導解）']
    fig, ax = plt.subplots(figsize=(4.6, 3.05))
    gap = 1.25
    for r, (ops, lab) in enumerate(zip(rows, labels)):
        y = -r * gap
        mis = [i for i in range(len(ops)) if ops[i] != sp[i]]
        bold = swaps[r] if r < len(swaps) else ()
        _row(ax, y, ops, mismatch=mis, bold=bold)
        ax.text(-0.75, y, lab, ha='right', va='center', fontsize=FS)
        ax.text(len(ops) - 0.25, y, f'$D$={_dev(ops, sp)}', ha='left', va='center', fontsize=FS)
        if r < len(swaps):
            a, b = swaps[r]
            for i, j in ((a, b), (b, a)):  # 入れ替える 2 作業が次の行で入れ替わる位置
                ax.annotate('', xy=(j, y - gap + BOX_H / 2 + 0.04), xytext=(i, y - BOX_H / 2 - 0.04),
                            arrowprops=dict(arrowstyle='-|>', color='#444444', lw=0.8, mutation_scale=7,
                                            shrinkA=0, shrinkB=0), zorder=2)
    for i in range(5):
        ax.text(i, BOX_H / 2 + 0.12, f'{i + 1}', ha='center', va='bottom', fontsize=FS, color='#555555')
    ax.text(-0.75, BOX_H / 2 + 0.12, '順位', ha='right', va='bottom', fontsize=FS, color='#555555')
    ax.set_xlim(-2.6, 5.6)
    ax.set_ylim(-3 * gap - 0.55, 0.95)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.tight_layout(pad=0.2)
    save(fig, 'fig4_1_pr_path.png')
    print('  [図4.1] ' + ' → '.join(''.join(r) + f'(D={_dev(r, sp)})' for r in rows))


# ====================================================================== 図 6.1 ta21L の Pareto フロント

FRONT_PROB = 'ta21_ta21_high'  # ta21L
GHOST_LW, GHOST_ALPHA = 4.2, 0.30
FRONT_LW = 1.1


def fig6_1_front(S, prob=FRONT_PROB):
    """予稿の図2（Y.fig2_front）と同じ中身を本論の幅で描く。各手法で全域 HV が中央値の試行の非劣解。"""
    keys = ('ils_baseline', 'memetic_ls', 'ils_pr', 'memetic_pr')
    mt = {k: M.median_trial(S, prob, k) for k in keys}
    pf = {k: M.trial_pareto(prob, k, mt[k]) for k in keys}
    p50 = S[prob]['thresholds']['P50']
    init_ms = float(S[prob]['init_ms'])
    xhi = 1.08 * max(pf[k][:, 1].max() for k in ('ils_pr', 'memetic_pr'))
    ymin = min(p[:, 0].min() for p in pf.values())
    span = init_ms - ymin
    print(f'  [図6.1] {F.TAG[prob]}: P50={p50:g}, S_p の順序を保った解の MS={init_ms:g}, 横軸の右端 D={xhi:.1f}')
    for k in keys:
        print(f'    {k:14s} t{mt[k]:03d} 非劣解 {len(pf[k])} 点（D<P50: {int((pf[k][:, 1] < p50).sum())}，'
              f'右端の外: {int((pf[k][:, 1] > xhi).sum())}）')
    panels = [('(a) 演算子なし',
               [('ils_baseline', 'ILS', C_ILS, M_ILS, S_ILS), ('memetic_ls', 'Memetic', C_MEM, M_MEM, S_MEM)],
               []),
              ('(b) PR を組み込んだ場合',
               [('ils_pr', 'ILS＋PR', C_ILS, M_ILS, S_ILS), ('memetic_pr', 'Memetic＋PR', C_MEM, M_MEM, S_MEM)],
               [('ils_baseline', C_ILS), ('memetic_ls', C_MEM)])]
    xlo = -0.03 * xhi
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.75), sharex=True, sharey=True)
    for ax, (title, strong, ghost) in zip(axes, panels):
        hs, ls_ = [], []
        for key, label, color, mk, s in strong:
            Y._stair(ax, pf[key], xhi, color=color, lw=FRONT_LW, zorder=3)
            ax.scatter(pf[key][:, 1], pf[key][:, 0], s=s, marker=mk, color=color, edgecolor='black',
                       lw=0.4, zorder=6 if mk == M_MEM else 5)
            hs.append(Line2D([], [], color=color, lw=FRONT_LW, marker=mk, ms=np.sqrt(s), mfc=color,
                             mec='black', mew=0.4))
            ls_.append(label)
        for key, color in ghost:
            Y._stair(ax, pf[key], xhi, color=color, lw=GHOST_LW, alpha=GHOST_ALPHA, zorder=2)
        if ghost:
            hs.append(tuple(Line2D([], [], color=c, lw=GHOST_LW, alpha=GHOST_ALPHA, solid_capstyle='butt')
                            for _k, c in ghost))
            ls_.append('演算子なし')
        ax.axvspan(-1e9, p50, facecolor=BAND_FACE, lw=0, zorder=0)
        ax.axvline(p50, color=BAND_EDGE, lw=0.8, ls=':', zorder=1)
        ax.text((xlo + p50) / 2, ymin - 0.085 * span, '高安定\n領域', ha='center', va='bottom',
                fontsize=FS, color=BAND_EDGE, linespacing=1.1)
        ax.plot([0], [init_ms], marker='*', ms=10, color='black', mew=0, zorder=7, clip_on=False)
        ax.annotate('$S_p$', xy=(0, init_ms), xytext=(6, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=FS_L)
        ax.set_xlim(xlo, xhi)
        ax.set_xticks([v for v in range(0, int(xhi), 25) if v < 0.95 * xhi])  # 右端の目盛の数字が切れない範囲
        ax.set_ylim(ymin - 0.10 * span, init_ms + 0.10 * span)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(title, loc='left')
        ax.set_xlabel('順序偏差 $D$')
        ax.grid(color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        despine(ax)
        ax.legend(hs, ls_, loc='upper right', handlelength=2.0,
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    axes[0].set_ylabel('総所要時間 $MS$')
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, 'fig6_1_front_ta21L.png')


# ====================================================================== 図 6.2 全 8 シナリオの高安定 HV

def fig6_2_highstab(S):
    tab = Y.highstab_table(S)
    hosts = [('ILS', ['ils_baseline', 'ils_repair', 'ils_pr'], C_ILS, M_ILS, np.sqrt(S_ILS), 3),
             ('Memetic', ['memetic_ls', 'memetic_repair', 'memetic_pr'], C_MEM, M_MEM, np.sqrt(S_MEM), 4)]
    x = np.arange(3)
    H = 3.35
    fig, axes = plt.subplots(2, 4, figsize=(FIG_W, H), sharex=True, sharey=True)
    for ax, prob in zip(axes.flat, F.ORDER):
        per = S[prob]['highstab_hv_pt']
        best = tab[prob][0]
        for host, keys, color, mk, ms, z in hosts:
            vals = [np.asarray(per[m], float) / best for m in keys]
            med = np.array([np.median(v) for v in vals])
            lo = np.array([np.percentile(v, 25) for v in vals])
            hi = np.array([np.percentile(v, 75) for v in vals])
            ax.errorbar(x, med, yerr=[med - lo, hi - med], marker=mk, ms=ms, color=color, mec='white',
                        mew=0.5, lw=1.4, capsize=2.2, capthick=0.8, elinewidth=0.8, zorder=z)
        ax.set_title(F.TAG[prob], pad=2.5)
        ax.set_xticks(x)
        ax.set_xticklabels(['なし', 'PR-$k$', 'PR'])
        ax.set_xlim(-0.35, 2.35)
        ax.set_ylim(0, 1.22)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(['0', '0.5', '1'])
        ax.grid(axis='y', color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', length=2.0)
        despine(ax)
    hs = [Line2D([], [], color=c, lw=1.4, marker=mk, ms=ms, mec='white', mew=0.5)
          for _h, _k, c, mk, ms, _z in hosts]
    top = Y.legend_top(fig, hs, [h[0] for h in hosts], ncol=2, handlelength=2.4, columnspacing=3.0)
    left, bottom = 0.26 / FIG_W, 0.18 / H
    fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.6, rect=(left, bottom, 1, top - 0.01))
    p0, p1 = axes[0, 0].get_position(), axes[1, 3].get_position()
    fig.text(0.004, (p0.y1 + p1.y0) / 2, '高安定 HV（最良値＝1）', rotation=90, ha='left', va='center',
             fontsize=FS_L)
    fig.text((p0.x0 + p1.x1) / 2, 0.004, '安定性誘導演算子', ha='center', va='bottom', fontsize=FS_L)
    save(fig, 'fig6_2_highstab_all8.png')


# ====================================================================== 図 6.3 全域 HV の時間推移

LW_ILS, LW_MEM = 1.9, 1.2  # ILS 系＝太く淡い線，Memetic 系＝細く濃い線


def fig6_3_anytime(S):
    """予稿の図4（Y.fig4_anytime）と同じ計算。時刻 t までに 10 重みの探索が記録した解を合わせた全域 HV を
    試行ごとに求め，10 試行の中央値をとる。横軸は 6 手法がすべて最終値の 99.5% に達した時刻の 1.25 倍で切る。"""
    style_ = Y.ANYTIME_STYLE
    methods = [k for k, *_ in style_]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.75))
    for ax, prob, tag in zip(axes, Y.ANYTIME_PROBS, 'ab'):
        t, cur = M._anytime_curves(prob, methods + ['ga'])
        cut = M._anytime_cut(t, cur)
        print(f'  [図6.3] {F.TAG[prob]}: 横軸 {t[0]:.2f}〜{cut:.1f} s')
        for key, label, color, op in style_:
            lw = LW_ILS if color == C_ILS else LW_MEM
            ax.plot(t, cur[key][0], color=color, lw=lw, label=label,
                    zorder=3 if color == C_ILS else 4, **Y._op_style(op, lw))
        ax.set_xscale('log')
        ax.set_xlim(t[0], cut)
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=10))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f'{v:g}'))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f'{v:g}'))
        ax.set_title(f'({tag}) {F.TAG[prob]}', loc='left')
        ax.set_xlabel('計算時間 [s]')
        ax.grid(color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        despine(ax)
    axes[0].set_ylabel('全域 HV')
    hs, ls_ = axes[0].get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]  # 3 列×2 行：列＝演算子（なし・PR-k・PR），行＝探索構造（ILS・Memetic）
    top = Y.legend_top(fig, [hs[i] for i in order], [ls_[i] for i in order], ncol=3, handlelength=2.8,
                       columnspacing=1.6)
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0, 1, top - 0.01))
    save(fig, 'fig6_3_anytime.png')


# ====================================================================== 実行

FIGS = [('fig1_1', lambda S: fig1_1_gantt()), ('fig1_2', lambda S: fig1_2_plane()),
        ('fig2_1', lambda S: fig2_1_hypotheses()), ('fig3_1', lambda S: fig3_1_d_example()),
        ('fig4_1', lambda S: fig4_1_pr_path()), ('fig6_1', fig6_1_front), ('fig6_2', fig6_2_highstab),
        ('fig6_3', fig6_3_anytime)]
NEEDS_DATA = {'fig6_1', 'fig6_2', 'fig6_3'}


def main(argv):
    style()
    pick = [f for f in FIGS if not argv or any(a in f[0] for a in argv)]
    S = M.load_pkl() if any(name in NEEDS_DATA for name, _ in pick) else None
    for name, fn in pick:
        fn(S)
    try:
        import make_figures_ch7 as C7  # 第 7 章の図（同じフォルダ）
        if not argv or any(a.startswith('fig7') for a in argv):
            C7.main(S, [a for a in argv if a.startswith('fig7')])
    except ImportError:
        pass
    print('done.')


if __name__ == '__main__':
    main(sys.argv[1:])
