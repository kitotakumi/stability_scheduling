#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""chapters/ の原稿（Markdown）から修士論文 本論の docx を生成し，Word で目次を更新して PDF を書き出す．

usage: .venv/Scripts/python -X utf8 make_docx_honron.py [--no-pdf] [--timeout 秒]
       既定で Word（Windows・COM）により目次を更新して docx に保存し，PDF を書き出して，
       ページ数・PDF のフォントの埋め込み・図のファイルの有無・引用と refs.md の対応・本文の枠からのはみ出しを表示する．
       --no-pdf は docx のみを作る（目次は空のまま）．原稿・図は実行のたびに読み直す．

組む順:
  1. 表紙（ページ番号なし）．../yokou/yokou.md の冒頭の「- 項目：値」（題目・Title・専攻名・氏名・指導教員・学籍番号）から作る．
     題目は COVER_TITLE_BREAKS の語の直後で改行する
  2. 要旨（chapters/ch0_要旨.md があれば）．目次には載せない．ページ番号は i, ii, …（目次も同じ通し番号）
  3. 目次（Word の TOC フィールド．見出し 1・2．Word で更新してから PDF にする）
  4. 本文．chapters/ch1_*.md〜ch8_*.md（ch の後の番号順）→ ch9_謝辞.md → 参考文献（refs.md から生成）→ 付録.md．
     ページ番号は第 1 章から 1, 2, …．「# 」の見出しごとに改ページする．ない章は飛ばす（その旨を表示）

書式（専攻の要項「修士論文と予稿の書式について」）:
  A4・余白 上下左右 30mm・本文 ＭＳ 明朝／Times New Roman 11pt・行間 1.15 倍・両端揃え・1 字下げ・文字は黒．
  見出しは ＭＳ ゴシック／Arial の太字（章 16pt・節 13pt・項 11.5pt．Word の見出し 1〜3 スタイル）．
  ページ番号は下中央 10pt．数式は Word の数式（OMML・Cambria Math）．

原稿の書き方:
  - 「>」で始まる行はメモとして入れない（段落の区切りとして扱う）
  - 「# 」は章（改ページ．謝辞・付録も．要旨は目次に載せない），「## 」は節，「### 」は項
  - 文中は **太字** / $数式$（\\$ は文字の $）/ [@キー]・[@キー1; @キー2]（文書全体の初出順の番号 [n]・[n, m] にする）
  - $$ の行で挟んだ LaTeX は別行立ての数式．末尾の「\\quad (3.1)」を式番号として右端に置く．
    式の直後の段落がひらがな・「ここで」・$ で始まるときは，式の前の文の続きとして字下げしない
  - ![図 N.N．キャプション](../figures/xxx.png) は図．PNG の dpi どおりの大きさ（本文幅まで）で中央に置き，
    キャプションは図の下．PNG がなければ「［図なし：xxx.png］」を置いて警告する
  - **表 N.N．** キャプション の後の | 行は表（キャプションは表の上・三線表・ページをまたぐときは見出し行を繰り返す）．
    列幅はセルの文字列から見積もる（column_widths）．収まらない見出しのセルは語の切れ目で 2 行にする
  - ``` で囲んだ部分はアルゴリズムの枠（1 行目が見出し．本文は等幅の ＭＳ 明朝で行頭の空白を保つ）
  - 「- 」は「・」の箇条書き，「1. 」は番号をそのまま残した箇条書き
  - 数式の LaTeX は下の _TexParser が扱うものに限る．扱えないものは警告して LaTeX の文字のまま入れる
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import threading
import unicodedata

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.shared import Emu
from docx.text.paragraph import Paragraph

HERE = os.path.dirname(os.path.abspath(__file__))
CH_DIR = os.path.join(HERE, 'chapters')
YOKOU_MD = os.path.normpath(os.path.join(HERE, '..', 'yokou', 'yokou.md'))
OUT_DOCX = os.path.join(HERE, 'honron.docx')
OUT_PDF = os.path.join(HERE, 'honron.pdf')

NS_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
NS_M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
NS = f'{NS_W} {NS_M}'

# 紙面（twip．1 mm ≒ 56.7 twip，1 pt = 20 twip）
PAGE_W, PAGE_H = 11906, 16838          # A4
MARGIN = 1701                           # 30 mm（上下左右）
TEXT_W = PAGE_W - 2 * MARGIN            # 8504 = 150 mm
TEXT_H = PAGE_H - 2 * MARGIN            # 13436 = 237 mm
FOOTER_DIST = 850                       # ページ番号は紙の下端から 15 mm

FONT_MIN, FONT_GOTH = 'ＭＳ 明朝', 'ＭＳ ゴシック'
FONT_LATIN, FONT_HEAD_LATIN, FONT_MATH = 'Times New Roman', 'Arial', 'Cambria Math'

# 文字の大きさ（half-point）
SZ_BODY, SZ_CAPTION, SZ_TABLE, SZ_CODE, SZ_REF, SZ_FOOTER = 22, 20, 19, 20, 20, 20
SZ_H1, SZ_H2, SZ_H3 = 32, 26, 23
LINE_115 = 276                          # 行間 1.15 倍（240 = 1 倍）

# 表紙
COVER_HEAD = '修士論文（2026年度）'
AFFILIATION = '早稲田大学大学院　創造理工学研究科　{major}'
# 題目を改行する位置（この語の直後で改行する．題目にない語は無視する．空にすれば Word の自動の折り返し）
COVER_TITLE_BREAKS = ('における',)

# 表（三線表）：罫線の太さ（1/8 pt），セルの左右の余白（twip），半角 1 字の幅の見積もり（9.5pt の半分×少し余裕）
RULE_THICK, RULE_THIN = 8, 4
CELL_PAD = 100
UNIT_TW = 103
EQ_SIDE = 680                           # 別行立ての数式の左右の欄（式番号の欄）の幅

ESC_DOLLAR = '\ue001'                   # 原稿の \$ を一時的に置き換える私用領域の文字

WARNINGS = []
STATS = {}
FIG_PATHS = []                          # docx に入れた図のファイル（出る順）
_SRC = ['']                             # 警告に付ける「ファイル:行」


def warn(msg):
    WARNINGS.append(f'{_SRC[0]}: {msg}' if _SRC[0] else msg)


def stat(key, n=1):
    STATS[key] = STATS.get(key, 0) + n


def xesc(t):
    return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def xattr(t):
    return xesc(t).replace('"', '&quot;')


def is_wide(ch):
    return unicodedata.east_asian_width(ch) in ('W', 'F')


# ======================================================================
# 原稿の読み込み
# ======================================================================

def read_cover_fields(path=YOKOU_MD):
    """予稿の原稿の冒頭の「- 項目：値」から表紙の項目を読む（値は画面に出さない）．"""
    keys = ('題目', 'Title', '専攻名', '氏名', '指導教員', '学籍番号')
    fields = {}
    if not os.path.exists(path):
        warn(f'表紙の項目を読む {path} がない')
        return fields
    for line in open(path, encoding='utf-8-sig'):
        m = re.match(r'^-\s*(' + '|'.join(keys) + r')\s*[：:]\s*(.*)$', line.strip())
        if m and m.group(1) not in fields:
            fields[m.group(1)] = m.group(2).replace('<br>', '').strip()
    for k in keys:
        if not fields.get(k):
            warn(f'表紙の項目「{k}」が yokou.md にない（空欄にする）')
    return fields


_HEAD = re.compile(r'^(#{1,6})\s+(.+?)\s*$')
_FIG = re.compile(r'^!\[(.*)\]\(\s*([^)\s]+)(?:\s+"[^"]*")?\s*\)\s*$')
_TABCAP = re.compile(r'^\*\*(表[^*]*)\*\*\s*(.*)$')
_BULLET = re.compile(r'^[-*+]\s+(.*)$')
_NUM = re.compile(r'^(\d+)\.\s+(.*)$')
_EQNUM = re.compile(r'\s*\\q?quad\s*\(\s*([^()\s]+)\s*\)\s*$')
_SEP_CELL = re.compile(r'^:?-{3,}:?$')
_CONT = re.compile(r'^(?:[\u3041-\u309f]|ここで|\$)')   # 式の前の文の続き（字下げしない）


def _starts_block(s):
    return bool((s.startswith('#') and _HEAD.match(s)) or s.startswith('```') or s.startswith('$$')
                or _FIG.match(s) or _TABCAP.match(s) or s.startswith('|')
                or _BULLET.match(s) or _NUM.match(s))


def join_lines(parts):
    """続けて書かれた行を 1 段落にまとめる（和文どうしは空白なし，欧文どうしは空白 1 つ）．"""
    out = ''
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if out and not (is_wide(out[-1]) or is_wide(p[0])):
            out += ' '
        out += p
    return out


def split_row(line):
    """表の 1 行をセルに分ける．$…$ の中の | と \\| は区切りにしない．"""
    s = line.strip()
    if s.startswith('|'):
        s = s[1:]
    if s.endswith('|') and not s.endswith('\\|'):
        s = s[:-1]
    cells, buf, in_math, k = [], [], False, 0
    while k < len(s):
        c = s[k]
        if c == '\\' and k + 1 < len(s):
            nxt = s[k + 1]
            buf.append('|' if (nxt == '|' and not in_math) else s[k:k + 2])
            k += 2
            continue
        if c == '$':
            in_math = not in_math
        if c == '|' and not in_math:
            cells.append(''.join(buf).strip())
            buf = []
        else:
            buf.append(c)
        k += 1
    cells.append(''.join(buf).strip())
    return cells


def parse_md(path):
    """Markdown を段落・見出し・数式・図・表・アルゴリズム・箇条書きのブロックの列にする．"""
    name = os.path.basename(path)
    raw = open(path, encoding='utf-8-sig').read().replace('\r\n', '\n').replace('\r', '\n').split('\n')
    lines, in_code = [], False
    for ln in raw:
        st = ln.strip()
        if st.startswith('```'):
            in_code = not in_code
            lines.append(ln)
        elif not in_code and st.startswith('>'):
            lines.append('')                 # メモの行は空行（段落の区切り）として扱う
        else:
            lines.append(ln)

    def src(k):
        return f'{name}:{k + 1}'

    blocks, n, i = [], len(lines), 0
    while i < n:
        s = lines[i].strip()
        if not s or s == '---':
            i += 1
            continue
        start = i
        _SRC[0] = src(start)
        if s.startswith('```'):                                   # アルゴリズムの枠
            body = []
            i += 1
            while i < n and not lines[i].strip().startswith('```'):
                body.append(lines[i].rstrip().expandtabs(4))
                i += 1
            if i >= n:
                warn('``` が閉じていない（ファイルの終わりまでを枠に入れた）')
            i += 1
            blocks.append(dict(t='code', lines=body, src=src(start)))
            continue
        if s.startswith('$$'):                                    # 別行立ての数式
            if len(s) > 4 and s.endswith('$$'):
                buf = [s[2:-2]]
                i += 1
            else:
                buf = [s[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith('$$'):
                    buf.append(lines[i].strip())
                    i += 1
                if i >= n:
                    warn('$$ が閉じていない')
                else:
                    buf.append(lines[i].strip()[:-2])
                    i += 1
            tex = ' '.join(x.strip() for x in buf if x.strip())
            m = _EQNUM.search(tex)
            num = None
            if m:
                num, tex = m.group(1), tex[:m.start()]
            else:
                warn(f'式番号（末尾の \\quad (N.N)）がない: {tex}')
            blocks.append(dict(t='eq', tex=tex.strip(), num=num, src=src(start)))
            continue
        m = _HEAD.match(s)
        if m and s.startswith('#'):                               # 見出し
            blocks.append(dict(t='h', level=len(m.group(1)), text=m.group(2).strip(), src=src(start)))
            i += 1
            continue
        m = _FIG.match(s)
        if m:                                                     # 図
            rel = m.group(2)
            blocks.append(dict(t='fig', caption=m.group(1).strip(), fname=os.path.basename(rel),
                               path=os.path.normpath(os.path.join(os.path.dirname(path), rel)),
                               src=src(start)))
            i += 1
            continue
        m = _TABCAP.match(s)
        if m or s.startswith('|'):                                # 表（キャプションは上）
            caption = None
            if m:
                label, rest = m.group(1).strip(), m.group(2).strip()
                sep = '' if (not rest or re.search(r'[．。：:）)]$', label)) else '　'
                caption = label + sep + rest
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                if j >= n or not lines[j].strip().startswith('|'):
                    warn('表のキャプションの後に表がない（段落として入れた）')
                    blocks.append(dict(t='p', text=s, noindent=False, src=src(start)))
                    i += 1
                    continue
                i = j
            rows = []
            while i < n and lines[i].strip().startswith('|'):
                cells = split_row(lines[i])
                if not all(_SEP_CELL.match(c.replace(' ', '')) for c in cells):
                    rows.append(cells)
                i += 1
            if caption is None:
                warn('キャプション（**表 N.N．**）のない表')
            blocks.append(dict(t='table', caption=caption, header=rows[0], rows=rows[1:], src=src(start)))
            continue
        mb, mn = _BULLET.match(s), _NUM.match(s)
        if mb or mn:                                              # 箇条書き
            if mb:
                kind, marker, text = 'bullet', '・', mb.group(1)
            else:
                kind, marker, text = 'num', mn.group(1) + '.', mn.group(2)
            buf = [text]
            i += 1
            while i < n:
                s2 = lines[i].strip()
                if not s2 or _starts_block(s2):
                    break
                buf.append(s2)
                i += 1
            blocks.append(dict(t='li', kind=kind, marker=marker, text=join_lines(buf), src=src(start)))
            continue
        buf = [s]                                                 # 段落
        i += 1
        while i < n:
            s2 = lines[i].strip()
            if not s2 or _starts_block(s2):
                break
            buf.append(s2)
            i += 1
        text = join_lines(buf)
        noindent = bool(blocks) and blocks[-1]['t'] == 'eq' and bool(_CONT.match(text))
        blocks.append(dict(t='p', text=text, noindent=noindent, src=src(start)))
    _SRC[0] = ''
    return blocks


def collect_sources(ch_dir=CH_DIR):
    """要旨・章・謝辞・付録・参考文献の原稿のパスを集める．"""
    numbered = []
    for p in glob.glob(os.path.join(ch_dir, 'ch*_*.md')):
        m = re.match(r'^ch(\d+)_', os.path.basename(p))
        if m:
            numbered.append((int(m.group(1)), os.path.basename(p), p))
    numbered.sort()
    abstract = [p for k, _, p in numbered if k == 0]
    ack = [p for k, b, p in numbered if k > 0 and '謝辞' in b]
    chapters = [(k, p) for k, b, p in numbered if k > 0 and '謝辞' not in b]
    appendix = os.path.join(ch_dir, '付録.md')
    return dict(abstract=abstract[0] if abstract else None,
                extra_abstract=abstract[1:],
                chapters=chapters,
                ack=ack,
                appendix=appendix if os.path.exists(appendix) else None,
                refs=os.path.join(ch_dir, 'refs.md'))


# ======================================================================
# 引用
# ======================================================================

_CITE = re.compile(r'\[@([a-z0-9]+)((?:\s*;\s*@[a-z0-9]+)*)\]')


def block_texts(b):
    t = b['t']
    if t in ('h', 'p', 'li'):
        return [b['text']]
    if t == 'fig':
        return [b['caption']]
    if t == 'table':
        return ([b['caption']] if b['caption'] else []) + b['header'] + [c for r in b['rows'] for c in r]
    return []


def number_citations(all_blocks):
    """文書の組む順に，初めて引用されたキーから 1, 2, … を振る．"""
    numbers = {}
    for b in all_blocks:
        for text in block_texts(b):
            for m in _CITE.finditer(text):
                for key in [m.group(1)] + re.findall(r'@([a-z0-9]+)', m.group(2) or ''):
                    if key not in numbers:
                        numbers[key] = len(numbers) + 1
    return numbers


def replace_cites(text, numbers):
    def rep(m):
        keys = [m.group(1)] + re.findall(r'@([a-z0-9]+)', m.group(2) or '')
        return '[' + ', '.join(str(x) for x in sorted({numbers[k] for k in keys})) + ']'
    out = _CITE.sub(rep, text)
    if '[@' in out:
        warn(f'引用の書き方が読めない（[@キー] のキーは英小文字と数字のみ）: {out[out.index("[@"):][:40]}')
    return out


def load_refs(path):
    """refs.md の「- キー: 書誌」を読む（# の見出しと > のメモは飛ばす）．"""
    refs = {}
    if not os.path.exists(path):
        warn(f'参考文献のリスト {path} がない')
        return refs
    for line in open(path, encoding='utf-8-sig'):
        s = line.strip()
        if not s or s.startswith('#') or s.startswith('>'):
            continue
        m = re.match(r'^-\s*([a-z0-9]+)\s*:\s*(.+)$', s)
        if m:
            if m.group(1) in refs:
                warn(f'refs.md でキー {m.group(1)} が 2 回ある（後のものを使う）')
            refs[m.group(1)] = m.group(2).strip()
    return refs


# ======================================================================
# LaTeX → OMML（原稿で使う範囲に限る）
# ======================================================================

class TexError(Exception):
    pass


GREEK = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ϵ', 'varepsilon': 'ε',
    'zeta': 'ζ', 'eta': 'η', 'theta': 'θ', 'vartheta': 'ϑ', 'iota': 'ι', 'kappa': 'κ',
    'lambda': 'λ', 'mu': 'μ', 'nu': 'ν', 'xi': 'ξ', 'pi': 'π', 'rho': 'ρ', 'varrho': 'ϱ',
    'sigma': 'σ', 'varsigma': 'ς', 'tau': 'τ', 'upsilon': 'υ', 'phi': 'ϕ', 'varphi': 'φ',
    'chi': 'χ', 'psi': 'ψ', 'omega': 'ω',
    'Gamma': 'Γ', 'Delta': 'Δ', 'Theta': 'Θ', 'Lambda': 'Λ', 'Xi': 'Ξ', 'Pi': 'Π',
    'Sigma': 'Σ', 'Upsilon': 'Υ', 'Phi': 'Φ', 'Psi': 'Ψ', 'Omega': 'Ω',
}
SYMS = {
    'le': '≤', 'leq': '≤', 'ge': '≥', 'geq': '≥', 'ne': '≠', 'neq': '≠', 'approx': '≈', 'sim': '∼',
    'simeq': '≃', 'equiv': '≡', 'propto': '∝', 'in': '∈', 'notin': '∉', 'ni': '∋', 'subset': '⊂',
    'subseteq': '⊆', 'supset': '⊃', 'supseteq': '⊇', 'prec': '≺', 'preceq': '⪯', 'succ': '≻',
    'succeq': '⪰', 'll': '≪', 'gg': '≫', 'to': '→', 'rightarrow': '→', 'leftarrow': '←',
    'gets': '←', 'Rightarrow': '⇒', 'Leftarrow': '⇐', 'Leftrightarrow': '⇔', 'leftrightarrow': '↔',
    'mapsto': '↦', 'times': '×', 'cdot': '⋅', 'div': '÷', 'pm': '±', 'mp': '∓', 'ast': '∗',
    'star': '⋆', 'circ': '∘', 'bullet': '∙', 'cup': '∪', 'cap': '∩', 'setminus': '∖',
    'oplus': '⊕', 'otimes': '⊗', 'wedge': '∧', 'vee': '∨', 'land': '∧', 'lor': '∨', 'neg': '¬',
    'lnot': '¬', 'infty': '∞', 'partial': '∂', 'nabla': '∇', 'forall': '∀', 'exists': '∃',
    'emptyset': '∅', 'varnothing': '∅', 'ell': 'ℓ', 'prime': '′', 'angle': '∠', 'top': '⊤',
    'bot': '⊥', 'dots': '…', 'ldots': '…', 'cdots': '⋯', 'vdots': '⋮', 'ddots': '⋱',
    'lvert': '|', 'rvert': '|', 'vert': '|', 'lVert': '‖', 'rVert': '‖', 'Vert': '‖', 'mid': '∣',
    'langle': '⟨', 'rangle': '⟩', 'lfloor': '⌊', 'rfloor': '⌋', 'lceil': '⌈', 'rceil': '⌉',
    'colon': ':',
}
SPACES = {',': '\u2009', 'thinspace': '\u2009', ':': '\u205f', '>': '\u205f', ';': '\u2005',
          ' ': '\u2004', 'enspace': '\u2002', 'quad': '\u2003', 'qquad': '\u2003\u2003', '!': ''}
ESCAPED = {'{': '{', '}': '}', '#': '#', '%': '%', '&': '&', '_': '_', '$': '$', '|': '‖'}
ACCENTS = {'hat': '\u0302', 'widehat': '\u0302', 'tilde': '\u0303', 'widetilde': '\u0303',
           'bar': '\u0305', 'dot': '\u0307', 'ddot': '\u0308', 'vec': '\u20d7', 'check': '\u030c',
           'breve': '\u0306', 'acute': '\u0301', 'grave': '\u0300'}
NARY = {'sum': '∑', 'prod': '∏', 'coprod': '∐', 'bigcup': '⋃', 'bigcap': '⋂', 'bigoplus': '⨁',
        'bigotimes': '⨂', 'int': '∫', 'iint': '∬', 'iiint': '∭', 'oint': '∮'}
NARY_SIDE = {'int', 'iint', 'iiint', 'oint'}           # 別行立てでも上下限を右に付ける
OPNAMES = {'min', 'max', 'log', 'ln', 'lg', 'exp', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh',
           'lim', 'liminf', 'limsup', 'sup', 'inf', 'arg', 'det', 'dim', 'ker', 'deg', 'gcd', 'Pr'}
OP_UNDER = {'min', 'max', 'lim', 'liminf', 'limsup', 'sup', 'inf', 'det', 'gcd', 'Pr'}
FONT_CMDS = {'mathrm': 'p', 'mathit': 'i', 'mathbf': 'b', 'mathcal': 'cal', 'mathscr': 'cal',
             'mathsf': 'p', 'mathtt': 'p', 'mathbb': 'bb', 'boldsymbol': 'bi', 'bm': 'bi',
             'operatorname': 'p'}
TEXT_CMDS = {'text', 'textrm', 'textup', 'textnormal', 'mbox'}
DELIM_OPEN = {'left': ('right',), 'bigl': None, 'Bigl': None, 'biggl': None, 'Biggl': None}
DELIM_CLOSE = {'right', 'bigr', 'Bigr', 'biggr', 'Biggr'}
SIZE_ONLY = {'big', 'Big', 'bigg', 'Bigg'}
IGNORED = {'displaystyle', 'textstyle', 'scriptstyle', 'limits', 'nolimits'}

# \mathcal の大文字（数学用の英数字記号．欠番は Letterlike Symbols の字）
_SCRIPT_HOLES = {'B': 'ℬ', 'E': 'ℰ', 'F': 'ℱ', 'H': 'ℋ', 'I': 'ℐ', 'L': 'ℒ', 'M': 'ℳ', 'R': 'ℛ',
                 'e': 'ℯ', 'g': 'ℊ', 'o': 'ℴ'}
_BB_HOLES = {'C': 'ℂ', 'H': 'ℍ', 'N': 'ℕ', 'P': 'ℙ', 'Q': 'ℚ', 'R': 'ℝ', 'Z': 'ℤ'}


def _script_char(c):
    if c in _SCRIPT_HOLES:
        return _SCRIPT_HOLES[c]
    if 'A' <= c <= 'Z':
        return chr(0x1D49C + ord(c) - ord('A'))
    if 'a' <= c <= 'z':
        return chr(0x1D4B6 + ord(c) - ord('a'))
    return c


def _bb_char(c):
    if c in _BB_HOLES:
        return _BB_HOLES[c]
    if 'A' <= c <= 'Z':
        return chr(0x1D538 + ord(c) - ord('A'))
    return c


class _Node:
    op = False                       # 関数名（min・log など）：直後が文字なら細い空白を入れる


class Run(_Node):
    def __init__(self, t, sty):
        self.t, self.sty = t, sty    # sty: i=変数（斜体）/ p=立体 / b=太字 / bi=太字斜体 / n=数字・記号 / nor=和文


class Space(_Node):
    def __init__(self, t):
        self.t = t


class Group(_Node):
    def __init__(self, items):
        self.items = items


class Scr(_Node):
    def __init__(self, base, sub, sup):
        self.base, self.sub, self.sup = base, sub, sup


class Frac(_Node):
    def __init__(self, num, den):
        self.num, self.den = num, den


class Acc(_Node):
    def __init__(self, ch, e):
        self.ch, self.e = ch, e


class Bar(_Node):
    def __init__(self, pos, e):
        self.pos, self.e = pos, e


class Delim(_Node):
    def __init__(self, beg, end, e, grow):
        self.beg, self.end, self.e, self.grow = beg, end, e, grow


class Nary(_Node):
    def __init__(self, ch, side):
        self.ch, self.side = ch, side
        self.sub, self.sup, self.e = [], [], []


class LimLow(_Node):
    def __init__(self, base, lim):
        self.base, self.lim = base, lim


class Rad(_Node):
    def __init__(self, deg, e):
        self.deg, self.e = deg, e


class OpName(_Node):
    op = True

    def __init__(self, name):
        self.name = name


def tex_tokens(tex):
    """LaTeX を字句に分ける．数式中の空白は捨てる（\\text{…} の中身は空白ごと 1 字句）．"""
    toks, i, n = [], 0, len(tex)
    while i < n:
        c = tex[i]
        if c == '\\':
            if i + 1 >= n:
                raise TexError('末尾が \\ で終わっている')
            if tex[i + 1].isascii() and tex[i + 1].isalpha():
                j = i + 1
                while j < n and tex[j].isascii() and tex[j].isalpha():
                    j += 1
                name = tex[i + 1:j]
                if name in TEXT_CMDS:
                    k = j
                    while k < n and tex[k] == ' ':
                        k += 1
                    if k >= n or tex[k] != '{':
                        raise TexError(f'\\{name} の後に {{ がない')
                    depth, m = 0, k
                    while m < n:
                        depth += {'{': 1, '}': -1}.get(tex[m], 0)
                        if depth == 0:
                            break
                        m += 1
                    if m >= n:
                        raise TexError(f'\\{name}{{ が閉じていない')
                    toks.append(('text', tex[k + 1:m]))
                    i = m + 1
                    continue
                toks.append(('cmd', name))
                i = j
            else:
                toks.append(('cmd', tex[i + 1]))
                i += 2
            continue
        if c in '{}_^\'':
            toks.append((c, c))
        elif c == ESC_DOLLAR:
            toks.append(('char', '$'))
        elif not c.isspace():
            toks.append(('char', c))
        i += 1
    return toks


class _TexParser:
    """字句の列を _Node の木にする．display=True は別行立て（min の下限を下に，∑ の上下限を上下に置く）．"""

    def __init__(self, toks, display):
        self.toks, self.k, self.display, self.style = toks, 0, display, None

    def parse(self):
        items = self.expr(())
        if self.k < len(self.toks):
            raise TexError(f'余分な字句 {self.toks[self.k][1]}')
        return items

    def peek(self):
        return self.toks[self.k] if self.k < len(self.toks) else (None, None)

    def expr(self, stop):
        items = []
        while self.k < len(self.toks):
            t = self.toks[self.k]
            if t in stop:
                break
            if t[0] == '}':
                raise TexError('対応する { のない }')
            node = self.atom_scripts()
            if node is None:
                continue
            items.append(node)
            if isinstance(node, Nary):         # ∑・⋃・∫ の被演算子は同じまとまりの残り全部
                node.e = self.expr(stop)
                break
            if node.op and self.next_is_ord():
                items.append(Space('\u2009'))  # \log x・\max_o c_o の細い空白（TeX と同じ）
        return items

    def next_is_ord(self):
        kind, val = self.peek()
        if kind == 'char':
            return val.isalnum() or is_wide(val)
        if kind in ('{', 'text'):
            return True
        if kind == 'cmd':
            return (val in GREEK or val in FONT_CMDS or val in ACCENTS or val in OPNAMES
                    or val in ('frac', 'overline', 'underline', 'sqrt', 'infty'))
        return False

    def arg(self):
        kind, _ = self.peek()
        if kind is None:
            raise TexError('引数がない')
        if kind == '{':
            self.k += 1
            items = self.expr((('}', '}'),))
            if self.peek()[0] != '}':
                raise TexError('{ が閉じていない')
            self.k += 1
            return items
        node = self.atom()
        return [node] if node is not None else []

    def letter(self, c):
        st = self.style
        if st == 'cal':
            return Run(_script_char(c), 'p')
        if st == 'bb':
            return Run(_bb_char(c), 'p')
        return Run(c, st if st in ('p', 'b', 'bi', 'i') else 'i')

    def other(self, c):
        st = self.style
        return Run(c, 'b' if st in ('b', 'bi') else ('p' if st == 'p' else 'n'))

    def atom(self):
        kind, val = self.toks[self.k]
        self.k += 1
        if kind == '{':
            items = self.expr((('}', '}'),))
            if self.peek()[0] != '}':
                raise TexError('{ が閉じていない')
            self.k += 1
            return Group(items)
        if kind == 'text':
            return Run(val, 'nor')
        if kind == "'":
            return Run('′', 'n')
        if kind in ('_', '^'):            # 基のない添字（式の先頭の _x など）は空の基に付ける
            self.k -= 1
            return Group([])
        if kind == 'char':
            if val == '-':
                return self.other('−')
            if val == '*':
                return self.other('∗')
            if val == '~':
                return Space('\u00a0')
            if val.isascii() and val.isalpha():
                return self.letter(val)
            if is_wide(val) or ('\u3000' <= val <= '\u9fff'):
                return Run(val, 'nor')
            return self.other(val)
        return self.command(val)

    def delim_char(self):
        kind, val = self.peek()
        if kind is None:
            raise TexError('区切り文字がない')
        self.k += 1
        if kind == 'char':
            if val == '.':
                return ''
            if val in '()[]|/':
                return val
            if val in '<>':
                return {'<': '⟨', '>': '⟩'}[val]
        if kind == 'cmd':
            if val in ('{', '}'):
                return val
            if val == '|':
                return '‖'
            if val in ('lvert', 'rvert', 'vert', 'lVert', 'rVert', 'Vert', 'langle', 'rangle',
                       'lfloor', 'rfloor', 'lceil', 'rceil'):
                return SYMS[val]
        raise TexError(f'区切り文字として使えない {val}')

    def command(self, name):
        st = self.style
        if name in GREEK:
            ch = GREEK[name]
            if st in ('p', 'b', 'bi'):
                return Run(ch, st)
            return Run(ch, 'i' if ch.islower() else 'p')   # 大文字のギリシャ文字は立体（TeX と同じ）
        if name in SYMS:
            return self.other(SYMS[name])
        if name in SPACES:
            return Space(SPACES[name]) if SPACES[name] else None
        if name in ESCAPED:
            return self.other(ESCAPED[name])
        if name in IGNORED:
            return None
        if name in ('frac', 'dfrac', 'tfrac', 'cfrac'):
            num = self.arg()
            return Frac(num, self.arg())
        if name == 'sqrt':
            deg = []
            if self.peek() == ('char', '['):
                self.k += 1
                deg = self.expr((('char', ']'),))
                self.k += 1
            return Rad(deg, self.arg())
        if name in ACCENTS:
            return Acc(ACCENTS[name], self.arg())
        if name in ('overline', 'underline'):
            return Bar('top' if name == 'overline' else 'bot', self.arg())
        if name in FONT_CMDS:
            saved = self.style
            self.style = FONT_CMDS[name]
            try:
                items = self.arg()
            finally:
                self.style = saved
            g = Group(items)
            g.op = name == 'operatorname'
            return g
        if name in DELIM_OPEN:
            beg = self.delim_char()
            closers = DELIM_OPEN[name] or ('bigr', 'Bigr', 'biggr', 'Biggr')
            inner = self.expr(tuple(('cmd', c) for c in closers))
            if self.peek()[0] is None:
                raise TexError(f'\\{name} に対応する \\{closers[0]} がない')
            self.k += 1
            end = self.delim_char()
            return Delim(beg, end, inner, grow=name != 'bigl')
        if name in DELIM_CLOSE:
            raise TexError(f'対応する開き括弧のない \\{name}')
        if name in SIZE_ONLY:
            return self.other(self.delim_char())
        if name in NARY:
            return Nary(NARY[name], side=(name in NARY_SIDE) or not self.display)
        if name in OPNAMES:
            return OpName(name)
        raise TexError(f'未対応のコマンド \\{name}')

    def atom_scripts(self):
        base = self.atom()
        if base is None:
            return None
        sub = sup = None
        primes = 0
        while self.k < len(self.toks):
            kind, val = self.toks[self.k]
            if kind == "'":
                primes += 1
                self.k += 1
            elif kind == '_':
                if sub is not None:
                    raise TexError('下付きの _ が 2 つ続いている')
                self.k += 1
                sub = self.arg()
            elif kind == '^':
                if sup is not None:
                    raise TexError('上付きの ^ が 2 つ続いている')
                self.k += 1
                sup = self.arg()
            elif kind == 'cmd' and val in ('limits', 'nolimits') and isinstance(base, (Nary, OpName)):
                self.k += 1
                if isinstance(base, Nary):
                    base.side = val == 'nolimits'
            else:
                break
        if primes:
            sup = [Run({1: '′', 2: '″', 3: '‴'}.get(primes, '′' * primes), 'n')] + (sup or [])
        if isinstance(base, Nary):
            base.sub, base.sup = sub or [], sup or []
            return base
        if isinstance(base, OpName):
            name = [Run(base.name, 'p')]
            if sub is not None and sup is None and self.display and base.name in OP_UNDER:
                node = LimLow(name, sub)
            elif sub is None and sup is None:
                node = Group(name)
            else:
                node = Scr(name, sub, sup)
            node.op = True
            return node
        if sub is None and sup is None:
            return base
        node = Scr(base.items if isinstance(base, Group) else [base], sub, sup)
        node.op = base.op
        return node


class _OmmlWriter:
    """_Node の木を OMML にする．sz は文字の大きさ（half-point），bold は見出し・太字の中の数式．"""

    def __init__(self, sz, bold=False):
        self.sz, self.bold = sz, bold

    def wrpr(self, nor=False):
        fonts = (f'<w:rFonts w:ascii="{FONT_LATIN}" w:eastAsia="{FONT_MIN}" w:hAnsi="{FONT_LATIN}"/>'
                 if nor else f'<w:rFonts w:ascii="{FONT_MATH}" w:hAnsi="{FONT_MATH}"/>')
        b = '<w:b/>' if (nor and self.bold) else ''
        return f'<w:rPr>{fonts}{b}<w:sz w:val="{self.sz}"/><w:szCs w:val="{self.sz}"/></w:rPr>'

    def ctrl(self):
        return f'<m:ctrlPr>{self.wrpr()}</m:ctrlPr>'

    def msty(self, sty):
        if self.bold:
            return {'i': 'bi', 'bi': 'bi', 'p': 'b', 'b': 'b', 'n': 'b'}.get(sty)
        return {'p': 'p', 'b': 'b', 'bi': 'bi'}.get(sty)

    def mrun(self, text, sty):
        if sty == 'nor':
            mrpr = '<m:rPr><m:nor/></m:rPr>'
        else:
            s = self.msty(sty) if sty != 'sp' else None
            mrpr = f'<m:rPr><m:sty m:val="{s}"/></m:rPr>' if s else ''
        return (f'<m:r>{mrpr}{self.wrpr(nor=sty == "nor")}'
                f'<m:t xml:space="preserve">{xesc(text)}</m:t></m:r>')

    def items(self, items):
        out, buf, buf_sty = [], [], None

        def flush():
            if buf:
                out.append(self.mrun(''.join(buf), buf_sty))
                buf.clear()

        for it in items:
            if isinstance(it, Run):
                if it.sty != buf_sty:
                    flush()
                    buf_sty = it.sty
                buf.append(it.t)
                continue
            flush()
            buf_sty = None
            out.append(self.node(it))
        flush()
        return ''.join(out)

    def node(self, it):
        e = self.items
        c = self.ctrl()
        if isinstance(it, Space):
            return self.mrun(it.t, 'sp')
        if isinstance(it, Group):
            return e(it.items)
        if isinstance(it, Scr):
            b = f'<m:e>{e(it.base)}</m:e>'
            if it.sub is not None and it.sup is not None:
                return (f'<m:sSubSup><m:sSubSupPr>{c}</m:sSubSupPr>{b}<m:sub>{e(it.sub)}</m:sub>'
                        f'<m:sup>{e(it.sup)}</m:sup></m:sSubSup>')
            if it.sub is not None:
                return f'<m:sSub><m:sSubPr>{c}</m:sSubPr>{b}<m:sub>{e(it.sub)}</m:sub></m:sSub>'
            return f'<m:sSup><m:sSupPr>{c}</m:sSupPr>{b}<m:sup>{e(it.sup)}</m:sup></m:sSup>'
        if isinstance(it, Frac):
            return f'<m:f><m:fPr>{c}</m:fPr><m:num>{e(it.num)}</m:num><m:den>{e(it.den)}</m:den></m:f>'
        if isinstance(it, Acc):
            return (f'<m:acc><m:accPr><m:chr m:val="{it.ch}"/>{c}</m:accPr>'
                    f'<m:e>{e(it.e)}</m:e></m:acc>')
        if isinstance(it, Bar):
            return (f'<m:bar><m:barPr><m:pos m:val="{it.pos}"/>{c}</m:barPr>'
                    f'<m:e>{e(it.e)}</m:e></m:bar>')
        if isinstance(it, Delim):
            grow = '' if it.grow else '<m:grow m:val="0"/>'
            return (f'<m:d><m:dPr><m:begChr m:val="{xattr(it.beg)}"/><m:endChr m:val="{xattr(it.end)}"/>'
                    f'{grow}{c}</m:dPr><m:e>{e(it.e)}</m:e></m:d>')
        if isinstance(it, Nary):
            hide = ('<m:subHide m:val="1"/>' if not it.sub else '') + \
                   ('<m:supHide m:val="1"/>' if not it.sup else '')
            loc = 'subSup' if it.side else 'undOvr'
            return (f'<m:nary><m:naryPr><m:chr m:val="{it.ch}"/><m:limLoc m:val="{loc}"/>{hide}{c}</m:naryPr>'
                    f'<m:sub>{e(it.sub)}</m:sub><m:sup>{e(it.sup)}</m:sup><m:e>{e(it.e)}</m:e></m:nary>')
        if isinstance(it, LimLow):
            return (f'<m:limLow><m:limLowPr>{c}</m:limLowPr><m:e>{e(it.base)}</m:e>'
                    f'<m:lim>{e(it.lim)}</m:lim></m:limLow>')
        if isinstance(it, Rad):
            hide = '' if it.deg else '<m:degHide m:val="1"/>'
            return (f'<m:rad><m:radPr>{hide}{c}</m:radPr><m:deg>{e(it.deg)}</m:deg>'
                    f'<m:e>{e(it.e)}</m:e></m:rad>')
        raise TexError(f'書き出せない要素 {type(it).__name__}')


_REL_BIN = set('=<>+−×≤≥≠∈≺∼≈→←')


def math_width_em(items, scale=1.0):
    """数式の幅のおおよその見積もり（em）．表の列幅と，文中の長い式を分けるかの判断に使う．"""
    w = 0.0
    for it in items:
        if isinstance(it, Run):
            for ch in it.t:
                w += (1.0 if is_wide(ch) else 0.55) * scale
                if ch in _REL_BIN and scale == 1.0:
                    w += 0.45
        elif isinstance(it, Space):
            w += {'\u2009': 0.17, '\u205f': 0.22, '\u2005': 0.28, '\u2004': 0.33,
                  '\u2002': 0.5, '\u2003': 1.0, '\u00a0': 0.25}.get(it.t[:1], 0.3) * len(it.t) * scale
        elif isinstance(it, Group):
            w += math_width_em(it.items, scale)
        elif isinstance(it, Scr):
            w += math_width_em(it.base, scale) + max(math_width_em(it.sub or [], scale * 0.7),
                                                     math_width_em(it.sup or [], scale * 0.7))
        elif isinstance(it, Frac):
            w += max(math_width_em(it.num, scale), math_width_em(it.den, scale)) + 0.2 * scale
        elif isinstance(it, (Acc, Bar)):
            w += math_width_em(it.e, scale)
        elif isinstance(it, Delim):
            w += math_width_em(it.e, scale) + 0.8 * scale
        elif isinstance(it, Nary):
            w += 1.2 * scale + math_width_em(it.e, scale)
        elif isinstance(it, LimLow):
            w += max(math_width_em(it.base, scale), math_width_em(it.lim, scale * 0.7))
        elif isinstance(it, Rad):
            w += math_width_em(it.e, scale) + 0.8 * scale
    return w


def _split_top_commas(toks):
    """括弧の外の「,\\ 」で字句を分ける（文中の長い式を改行できる位置で区切るため）．"""
    segs, cur, depth, i = [], [], 0, 0
    while i < len(toks):
        t = toks[i]
        if t[0] == '{' or (t[0] == 'cmd' and t[1] in DELIM_OPEN):
            depth += 1
        elif t[0] == '}' or (t[0] == 'cmd' and t[1] in DELIM_CLOSE):
            depth -= 1
        cur.append(t)
        if depth == 0 and t == ('char', ',') and i + 1 < len(toks) and toks[i + 1] == ('cmd', ' '):
            segs.append(cur)
            cur = []
            i += 2
            continue
        i += 1
    if cur:
        segs.append(cur)
    return segs


INLINE_SPLIT_EM = 24     # 文中の式がこれより長そうなら，括弧の外の「,\ 」で別々の式に分ける


def math_inline(tex, sz, bold=False):
    """文中の $…$ を OMML（m:oMath）にする．変換できないときは警告して LaTeX の文字のまま入れる．"""
    try:
        toks = tex_tokens(tex)
        segs = [toks]
        if math_width_em(_TexParser(toks, display=False).parse()) > INLINE_SPLIT_EM:
            segs = _split_top_commas(toks)
        w = _OmmlWriter(sz, bold)
        parts = [f'<m:oMath>{w.items(_TexParser(s, display=False).parse())}</m:oMath>' for s in segs]
        stat('数式（文中）')
        return text_run(' ', bold).join(parts)
    except TexError as ex:
        warn(f'数式を変換できない（{ex}）: ${tex}$ → LaTeX の文字のまま入れた')
        stat('数式の変換失敗')
        return text_run(f'${tex}$', bold)


def math_display(tex, sz):
    try:
        items = _TexParser(tex_tokens(tex), display=True).parse()
        body = _OmmlWriter(sz).items(items)
        return ('<m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
                f'<m:oMath>{body}</m:oMath></m:oMathPara>')
    except TexError as ex:
        warn(f'数式を変換できない（{ex}）: $${tex}$$ → LaTeX の文字のまま入れた')
        stat('数式の変換失敗')
        return text_run(tex)


def tex_width_em(tex):
    try:
        return math_width_em(_TexParser(tex_tokens(tex), display=False).parse())
    except TexError:
        return len(tex) * 0.5


# ======================================================================
# runs と段落
# ======================================================================

_INLINE = re.compile(r'(\*\*.+?\*\*|\$[^$]+?\$)', re.S)


# 欧文フォントにない記号（★ など）．Word は欧文フォントの欄で探して Segoe UI Symbol に替えるので，和文フォントを指定する
_EA_SYMBOLS = re.compile('([\u2190-\u21ff\u2460-\u24ff\u25a0-\u27bf\u203b]+)')


LINE_BREAK = '\ue002'                  # 表の見出しのセルの改行の位置（text_run で <w:br/> にする）


def text_run(t, bold=False, sz=None):
    rpr = ('<w:b/><w:bCs/>' if bold else '') + (f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>' if sz else '')
    out = []
    for k, part in enumerate(_EA_SYMBOLS.split(t)):
        if not part:
            continue
        r = ('<w:rFonts w:hint="eastAsia"/>' if k % 2 else '') + rpr
        body = '<w:br/>'.join(f'<w:t xml:space="preserve">{xesc(x)}</w:t>' for x in part.split(LINE_BREAK))
        out.append(f'<w:r>{"<w:rPr>" + r + "</w:rPr>" if r else ""}{body}</w:r>')
    return ''.join(out) or f'<w:r>{"<w:rPr>" + rpr + "</w:rPr>" if rpr else ""}<w:t xml:space="preserve"></w:t></w:r>'


def nbhyphen_run(bold=False):
    return f'<w:r>{"<w:rPr><w:b/><w:bCs/></w:rPr>" if bold else ""}<w:noBreakHyphen/></w:r>'


def inline_xml(text, sz, bold=False, math_bold=None, run_sz=None):
    """**太字** と $数式$ を runs と m:oMath にする（引用はこの前に番号に置き換えておく）．
    run_sz は，段落のスタイルと違う大きさにするときの文字の大きさ（半ポイント）．"""
    if math_bold is None:
        math_bold = bold
    text = text.replace('\\$', ESC_DOLLAR)
    parts = [p for p in _INLINE.split(text) if p]
    out = []
    for idx, part in enumerate(parts):
        nxt = parts[idx + 1] if idx + 1 < len(parts) else ''
        if part.startswith('**') and part.endswith('**') and len(part) > 4:
            out.append(inline_xml(part[2:-2], sz, bold=True, math_bold=True, run_sz=run_sz))
        elif part.startswith('$') and part.endswith('$') and len(part) >= 3:
            out.append(math_inline(part[1:-1], sz, math_bold))
        else:
            t = part.replace(ESC_DOLLAR, '$')
            if t.endswith('-') and nxt.startswith('$') and len(t) > 1 and t[-2].isalnum():
                out.append(text_run(t[:-1], bold, run_sz) + nbhyphen_run(bold))   # PR-$k$ を行末で割らない
            else:
                out.append(text_run(t, bold, run_sz))
    return ''.join(out)


def P(inner, style=None, ppr_extra=''):
    """段落．ppr_extra は pStyle より後ろの pPr の子要素（スキーマの順に並べて渡す）．"""
    st = f'<w:pStyle w:val="{style}"/>' if style else ''
    return f'<w:p {NS}><w:pPr>{st}{ppr_extra}</w:pPr>{inner}</w:p>'


NO_INDENT = '<w:ind w:firstLineChars="0" w:firstLine="0"/>'
TINY_P = (f'<w:p {NS}><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>'
          '<w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr></w:pPr></w:p>')
SPACER_P = (f'<w:p {NS}><w:pPr><w:spacing w:before="0" w:after="0" w:line="160" w:lineRule="exact"/>'
            '<w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr></w:pPr></w:p>')
NO_BORDERS = ('<w:tblBorders><w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/>'
              '<w:right w:val="nil"/><w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>')


def fld_runs(instr, sz=None, placeholder=''):
    rpr = f'<w:rPr><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>' if sz else ''
    return (f'<w:r>{rpr}<w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r>{rpr}<w:instrText xml:space="preserve"> {xesc(instr)} </w:instrText></w:r>'
            f'<w:r>{rpr}<w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r>{rpr}<w:t xml:space="preserve">{xesc(placeholder)}</w:t></w:r>'
            f'<w:r>{rpr}<w:fldChar w:fldCharType="end"/></w:r>')


def sect_xml(num_fmt=None, start=None):
    pg = ''
    if num_fmt:
        pg = f'<w:pgNumType w:fmt="{num_fmt}"' + (f' w:start="{start}"' if start else '') + '/>'
    return (f'<w:sectPr {NS_W}><w:type w:val="nextPage"/>'
            f'<w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}" w:code="9"/>'
            f'<w:pgMar w:top="{MARGIN}" w:right="{MARGIN}" w:bottom="{MARGIN}" w:left="{MARGIN}"'
            f' w:header="{FOOTER_DIST}" w:footer="{FOOTER_DIST}" w:gutter="0"/>'
            f'{pg}<w:cols w:space="425"/><w:docGrid w:linePitch="360"/></w:sectPr>')


# ---------------- 表紙 ----------------

def cover_paragraphs(f):
    """表紙の段落（すべて中央揃え）．題目は上から 1/3 ほど，所属・氏名・指導教員は下寄せ．"""
    def cp(text, sz, before, bold=False, gothic=False, line=240):
        fonts = (f'<w:rFonts w:ascii="{FONT_HEAD_LATIN}" w:eastAsia="{FONT_GOTH}" w:hAnsi="{FONT_HEAD_LATIN}"/>'
                 if gothic else '')
        rpr = f'{fonts}{"<w:b/><w:bCs/>" if bold else ""}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
        lines = text if isinstance(text, list) else [text]
        runs = '<w:br/>'.join(f'<w:t xml:space="preserve">{xesc(t)}</w:t>' for t in lines)
        return P(f'<w:r><w:rPr>{rpr}</w:rPr>{runs}</w:r>', 'Cover',
                 f'<w:spacing w:before="{before}" w:after="0" w:line="{line}" w:lineRule="auto"/>')

    def keep_words(t):              # 欧文の語句（path relinking など）は行の途中で割らない
        return re.sub(r'(?<=[A-Za-z]) (?=[A-Za-z])', '\u00a0', t)

    def title_lines(t):             # COVER_TITLE_BREAKS の語の直後で改行する
        lines = []
        for key in COVER_TITLE_BREAKS:
            i = t.find(key)
            if i >= 0:
                lines.append(t[:i + len(key)].strip())
                t = t[i + len(key):].lstrip()
        return [x for x in lines + [t] if x]

    major = f.get('専攻名', '')
    name_line = '　'.join(x for x in (f.get('学籍番号', ''), f.get('氏名', '')) if x)
    return [
        cp(COVER_HEAD, 32, 2200),
        cp([keep_words(x) for x in title_lines(f.get('題目', ''))], 36, 1200, bold=True, gothic=True, line=300),
        cp(f.get('Title', ''), 24, 480, line=264),
        cp(AFFILIATION.format(major=major), 28, 4200),
        cp(name_line, 28, 360),
        cp('指導教員　' + f.get('指導教員', ''), 28, 360),
    ]


# ---------------- 図 ----------------

def add_figure(doc, add, b):
    path, cap = b['path'], b['caption']
    if os.path.exists(path):
        from PIL import Image
        with Image.open(path) as im:
            w_px, h_px = im.size
            dpi = im.info.get('dpi')
        if not dpi or not dpi[0]:
            warn(f'{b["fname"]} に dpi の情報がない（本文幅で貼った）')
            dpi = (w_px / (TEXT_W / 1440), w_px / (TEXT_W / 1440))
        w_emu = int(w_px / float(dpi[0]) * 914400)
        h_emu = int(h_px / float(dpi[1] or dpi[0]) * 914400)
        max_w, max_h = TEXT_W * 635, (TEXT_H - 2400) * 635          # 本文幅まで（高さはキャプションの分を残す）
        scale = min(1.0, max_w / w_emu, max_h / h_emu)
        if scale < 1.0:
            w_emu, h_emu = int(w_emu * scale), int(h_emu * scale)
        p = add(P('', 'FigPara'))
        Paragraph(p, doc._body).add_run().add_picture(path, width=Emu(w_emu), height=Emu(h_emu))
        FIG_PATHS.append(path)
        stat('図')
    else:
        add(P(text_run(f'［図なし：{b["fname"]}］'), 'FigPara'))
        warn(f'図のファイルがない: {os.path.relpath(path, HERE)}')
        stat('図（ファイルなし）')
    add(P(inline_xml(cap, SZ_CAPTION), 'FigCaption'))


# ---------------- 表（三線表） ----------------

def _char_units(ch):
    if is_wide(ch):
        return 2.0
    if ch == ' ':
        return 0.5
    if ch in 'MW':
        return 1.8
    if 'A' <= ch <= 'Z':
        return 1.4
    if ch in 'mw':
        return 1.5
    if ch in 'ijltfr.,:;|!\'':
        return 0.6
    if ch in '()[]-':
        return 0.7
    return 1.0


def _script(ch):
    o = ord(ch)
    if 0x3041 <= o <= 0x309f:
        return 'hira'
    if 0x30a0 <= o <= 0x30ff:
        return 'kata'
    if 0x4e00 <= o <= 0x9fff or ch in '々〆':
        return 'kanji'
    return 'wide' if is_wide(ch) else 'latin'


def cell_units(text, header=False):
    """セルの文字列の幅（半角 1 字 = 1）と，途中で改行できない最長のまとまりの幅を見積もる．
    本文のセルは和文の 1 字ごとに改行できるとみなす．見出しのセルは，漢字・ひらがな・カタカナの続き
    （「シナリオ」「処理時間」など）の途中では改行しないとみなす．"""
    text = text.replace('\\$', ESC_DOLLAR)
    total, longest, cur, prev = 0.0, 0.0, 0.0, None
    for part in [p for p in _INLINE.split(text) if p]:
        if part.startswith('**') and part.endswith('**') and len(part) > 4:
            part = part[2:-2]
        if part.startswith('$') and part.endswith('$') and len(part) >= 3:
            u = tex_width_em(part[1:-1]) * 2
            total += u
            cur += u
            prev = 'latin'
            continue
        for ch in part:
            u = _char_units(ch)
            total += u
            sc = _script(ch)
            if ch == ' ':
                longest, cur, prev = max(longest, cur), 0.0, None
            elif sc == 'latin':
                if prev not in ('latin', None):
                    longest, cur = max(longest, cur), 0.0
                cur += u
                prev = sc
            elif header and sc != 'wide' and sc == prev:
                cur += u
            else:
                longest, cur, prev = max(longest, cur), u, sc
    return total, max(longest, cur)


def avail_units(width_tw, sz=None, pad=CELL_PAD):
    """列幅に入る文字列の幅（半角 1 字 = 1）．半角 1 字の実際の幅は，文字の大きさ sz（半ポイント）の 5 倍（twip）．
    sz の指定がなければ SZ_TABLE とし，UNIT_TW の余裕の半分までは収まるとみなす．"""
    return (width_tw - 2 * pad) / (sz * 5 if sz else (UNIT_TW + SZ_TABLE * 5) / 2)


_OPEN_BR, _CLOSE_BR = set('（「『［【〔'), set('）」』］】〕，．、。＋')     # 前／後ろの語に付けて割らない


def header_break(text, avail):
    """和文を含む見出しのセルが列幅（avail．半角 1 字 = 1）に収まらないとき，漢字・ひらがな・カタカナ・欧文の切れ目のうち，
    2 行の長いほうが最も短くなる位置に改行の印を入れる（Word に任せると「作/業」のように語の途中で割れる）．"""
    if not any(is_wide(c) for c in text) or cell_units(text)[0] <= avail:
        return text
    toks = []                                  # [文字列, 幅, 種類]
    for part in [p for p in _INLINE.split(text.replace('\\$', ESC_DOLLAR)) if p]:
        if (part.startswith('$') and part.endswith('$') and len(part) >= 3) or \
                (part.startswith('**') and part.endswith('**') and len(part) > 4):
            kind, chunks = 'latin', [part]
        else:
            chunks = list(part)
            kind = None
        for ch in chunks:
            k = kind or ('space' if ch == ' ' else _script(ch))
            u = cell_units(ch)[0]
            last = toks[-1] if toks else None
            if last and (last[2] == k and k in ('latin', 'kanji', 'hira', 'kata', 'space')
                         or ch in _CLOSE_BR or last[0][-1] in _OPEN_BR):
                if last[0][-1] in _OPEN_BR:
                    last[2] = k                # 「（探」の後の「索構造」も同じ語として続ける
                last[0] += ch
                last[1] += u
            else:
                toks.append([ch, u, k])
    best = None
    for k in range(1, len(toks)):
        left = ''.join(t[0] for t in toks[:k]).rstrip()
        right = ''.join(t[0] for t in toks[k:]).lstrip()
        if not left or not right:
            continue
        m = max(cell_units(left)[0], cell_units(right)[0])
        if best is None or m <= best[0]:          # 同じなら 1 行目の長いほう
            best = (m, left + LINE_BREAK + right)
    return best[1].replace(ESC_DOLLAR, '\\$') if best else text


def column_widths(header, rows):
    """列幅（twip）を決める．
    1. 全セルを 1 行で書ける幅（自然な幅）の合計が本文幅に収まれば，その幅（表は中央揃え）．
    2. 収まらなければ見出し行は折り返してよいことにし，本文のセルを 1 行で書ける幅（見出しの語は割らない）を基本の幅にする．
       その合計が本文幅に収まれば，余りを見出しが折り返す列に配る．
    3. それでも収まらなければ，均等割りの幅より狭い列は基本の幅のまま残し，残りの幅を広い列に基本の幅の比で配る．
       どの列にも，改行できない最長のまとまり（欧文の語・数式）が入る幅は残す．"""
    ncol = len(header)
    nat_all, nat_body, mins = [0.0] * ncol, [0.0] * ncol, [0.0] * ncol
    for i, r in enumerate([header] + rows):
        for j, c in enumerate(r):
            tot, longest = cell_units(c, header=(i == 0))
            nat_all[j] = max(nat_all[j], tot)
            if i:
                nat_body[j] = max(nat_body[j], tot)
            mins[j] = max(mins[j], longest)

    def tw(u):
        return u * UNIT_TW + 2 * CELL_PAD
    nat_all, mins = [tw(u) for u in nat_all], [tw(u) for u in mins]
    base = [max(tw(u), m) for u, m in zip(nat_body, mins)]
    if sum(nat_all) <= TEXT_W:
        return [int(w) for w in nat_all]
    if sum(base) <= TEXT_W:
        extra = TEXT_W - sum(base)
        want = [a - b for a, b in zip(nat_all, base)]
        return [int(b + extra * w / sum(want)) for b, w in zip(base, want)]
    if sum(mins) > TEXT_W:
        warn(f'表の列の最小幅の合計（{sum(mins) / 56.7:.0f}mm）が本文幅を超える（語の途中で改行される）')
        return [int(TEXT_W * w / sum(base)) for w in base]
    fixed, share = {}, {}
    while True:
        free = [j for j in range(ncol) if j not in fixed]
        if not free:
            break
        rest = TEXT_W - sum(fixed.values())
        narrow = [j for j in free if base[j] <= rest / len(free)]
        if narrow:                       # 狭い列は基本の幅で確定して，残りで配り直す
            for j in narrow:
                fixed[j] = base[j]
            continue
        s_free = sum(base[j] for j in free)
        share = {j: rest * base[j] / s_free for j in free}
        under = [j for j in free if share[j] < mins[j]]
        if not under:
            break
        for j in under:
            fixed[j] = mins[j]
    return [int(fixed.get(j, share.get(j, 0))) for j in range(ncol)]


def body_break(text, avail, first):
    """本文のセルが列幅（avail．半角 1 字 = 1）に収まらないとき，語の途中で割れないように改行の位置を決める．
    原稿に <br> がある場合は，その位置で改行する．
    「A 対 B」は「対」の前（1 列目のみ．前の部分が 1 行に収まる場合），「X（Y）」は括弧の前
    （前の部分か括弧の部分が 1 行に収まる場合と，行数が増えない場合），「A，B，…」は 2 行に収まる「，」の後．"""
    if '<br>' in text:
        return text.replace('<br>', LINE_BREAK)

    def fits(t):
        return cell_units(t)[0] <= avail

    def lines(t):
        return -int(-cell_units(t)[0] // avail)
    if fits(text):
        return text
    m = re.match(r'^(.+?) (対 .+)$', text) if first else None
    if m and fits(m.group(1)):
        return m.group(1) + LINE_BREAK + m.group(2)
    parts = re.split(r'(?<=.)(?=（)', text)       # 括弧の前で分けた部分
    if len(parts) == 2 and (fits(parts[0]) or fits(parts[1])) or \
            len(parts) >= 2 and sum(lines(p) for p in parts) <= lines(text):
        return LINE_BREAK.join(parts)
    cuts = [(text[:i + 1], text[i + 1:]) for i, ch in enumerate(text) if ch == '，' and i + 1 < len(text)]
    cuts = [c for c in cuts if c[0].count('（') == c[0].count('）') and fits(c[0]) and fits(c[1])]
    if cuts:
        return LINE_BREAK.join(cuts[-1])
    return text


STAR = '＊'
STAR_TW = SZ_TABLE * 10                 # ＊（全角 1 字）の幅（twip）
_NUM_CELL = re.compile(r'^[+\-−]?[\d.]+＊?$')


def star_columns(rows, widths):
    """＊の付いた数値がある列の {列: 右の余白（＊のないセル，＊のあるセル）}．＊の有無によらず小数点を揃える．"""
    out = {}
    for j, w in enumerate(widths):
        cells = [r[j].replace('**', '') for r in rows if r[j]]
        if not any(c.endswith(STAR) for c in cells) or not all(_NUM_CELL.match(c) for c in cells):
            continue
        widest = max(cell_units(c.rstrip(STAR))[0] for c in cells) * SZ_TABLE * 5 + STAR_TW
        pad = max(0, int((w - 2 * CELL_PAD - widest) / 2))
        out[j] = (pad + STAR_TW, pad)
    return out


# 列幅，文字の大きさ，セルの左右の余白を直接決める表（題名の先頭: 各列の mm，半ポイント，twip）．
# 文の長いセルの多い表は，自動の配分では語の途中で割れる
TABLE_STYLES = {'表 2.1': ((26, 31, 34, 29, 30), 18, 57)}


def table_xml(header, rows, caption=''):
    ncol = len(header)
    fixed_rows = []
    for r in rows:
        if len(r) != ncol:
            warn(f'表の行のセルの数（{len(r)}）が見出し行（{ncol}）と違う（空欄で埋める／切る）: {" | ".join(r)[:40]}')
            r = (r + [''] * ncol)[:ncol]
        fixed_rows.append(r)
    rows = fixed_rows
    fixed, sz, pad = next((v for k, v in TABLE_STYLES.items() if caption.startswith(k)), (None, None, CELL_PAD))
    widths = [int(TEXT_W * v / sum(fixed)) for v in fixed] if fixed else column_widths(header, rows)
    avail = [avail_units(w, sz, pad) for w in widths]
    keep_all = len(rows) <= 40               # 1 ページに収まる表は段落の keepNext で 1 つにまとめる
    stars = star_columns(rows, widths)
    grouped = any(not r[0] for r in rows)    # 1 列目の空欄は，上の行と同じまとまりを表す

    def bd(side, sz):
        return f'<w:{side} w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'

    def tc(text, j, top=None, bottom=None, keep=False, body=False):
        borders = ''
        if top or bottom:
            borders = '<w:tcBorders>' + (bd('top', top) if top else '') + (bd('bottom', bottom) if bottom else '') \
                      + '</w:tcBorders>'
        jc = 'left' if j == 0 else 'center'
        kn = '<w:keepNext/>' if keep else ''
        sp = ind = ''
        if body and stars:                   # ＊のある行とない行の高さを揃える
            sp = '<w:spacing w:before="0" w:after="0" w:line="250" w:lineRule="exact"/>'
            if j in stars and text:
                jc = 'right'
                ind = f'<w:ind w:right="{stars[j][text.replace("**", "").endswith(STAR)]}"/>'
        return (f'<w:tc><w:tcPr><w:tcW w:w="{widths[j]}" w:type="dxa"/>{borders}<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:pStyle w:val="TableText"/>{kn}{sp}{ind}<w:jc w:val="{jc}"/></w:pPr>'
                f'{inline_xml(text, sz or SZ_TABLE, run_sz=sz)}</w:p></w:tc>')

    xml = (f'<w:tbl {NS}><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/>'
           f'{NO_BORDERS}<w:tblLayout w:type="fixed"/>'
           f'<w:tblCellMar><w:top w:w="15" w:type="dxa"/><w:left w:w="{pad}" w:type="dxa"/>'
           f'<w:bottom w:w="15" w:type="dxa"/><w:right w:w="{pad}" w:type="dxa"/></w:tblCellMar>'
           '</w:tblPr><w:tblGrid>' + ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>')
    last_header = RULE_THICK if not rows else RULE_THIN
    xml += ('<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>'
            + ''.join(tc(header_break(h, avail[j]), j, top=RULE_THICK, bottom=last_header, keep=bool(rows))
                      for j, h in enumerate(header))
            + '</w:tr>')
    for i, r in enumerate(rows):
        last = i == len(rows) - 1
        keep = (not last) and (keep_all or i == 0)
        xml += ('<w:tr><w:trPr><w:cantSplit/></w:trPr>'
                + ''.join(tc(body_break(c, avail[j], j == 0), j, top=RULE_THIN if grouped and i and r[0] else None,
                             bottom=RULE_THICK if last else None, keep=keep, body=True) for j, c in enumerate(r))
                + '</w:tr>')
    return xml + '</w:tbl>'


# ---------------- アルゴリズムの枠 ----------------

_CODE_PREFIX = re.compile(r'^(\s*(?:\d+:)?\s*)')


def code_box_xml(lines):
    """1 行目を見出し（太字），2 行目以降を等幅の本文にした枠．上下は太線，見出しの下は細線．"""
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    cap = lines[0].strip() if lines else ''
    body = lines[1:]
    paras = []
    for ln in body:
        # 折り返した行は，行番号の後の文の頭にそろえる（ぶら下げ＝行頭の空白と行番号の文字数）
        pre = len(_CODE_PREFIX.match(ln).group(1)) if ln.strip() else 0
        hang = pre * 100                              # 10pt の半角 1 字 = 100 twip
        ind = f'<w:ind w:left="{hang}" w:hanging="{hang}"/>' if hang else ''
        paras.append(f'<w:p><w:pPr><w:pStyle w:val="Code"/>{ind}</w:pPr>'
                     f'{text_run(ln[:pre]) if pre else ""}{inline_xml(ln[pre:], SZ_CODE)}</w:p>')
    if not paras:
        paras.append('<w:p><w:pPr><w:pStyle w:val="Code"/></w:pPr></w:p>')

    def bd(side, sz):
        return f'<w:{side} w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'

    return (f'<w:tbl {NS}><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:jc w:val="center"/>'
            f'{NO_BORDERS}<w:tblLayout w:type="fixed"/>'
            '<w:tblCellMar><w:top w:w="30" w:type="dxa"/><w:left w:w="85" w:type="dxa"/>'
            '<w:bottom w:w="30" w:type="dxa"/><w:right w:w="85" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid><w:gridCol w:w="{TEXT_W}"/></w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            f'<w:tc><w:tcPr><w:tcW w:w="{TEXT_W}" w:type="dxa"/><w:tcBorders>{bd("top", RULE_THICK)}'
            f'{bd("bottom", RULE_THIN)}</w:tcBorders></w:tcPr>'
            f'<w:p><w:pPr><w:pStyle w:val="AlgoCaption"/></w:pPr>{text_run(cap, bold=True)}</w:p></w:tc></w:tr>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            f'<w:tc><w:tcPr><w:tcW w:w="{TEXT_W}" w:type="dxa"/><w:tcBorders>{bd("bottom", RULE_THICK)}'
            f'</w:tcBorders></w:tcPr>{"".join(paras)}</w:tc></w:tr></w:tbl>')


# ---------------- 別行立ての数式 ----------------

def equation_xml(tex, num):
    """3 列の罫線のない表：左は空き，中央に数式（Word の別行立て），右端に式番号．"""
    mid = TEXT_W - 2 * EQ_SIDE

    def tc(w, inner, style):
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>{inner}</w:p></w:tc>')

    return (f'<w:tbl {NS}><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:jc w:val="center"/>'
            f'{NO_BORDERS}<w:tblLayout w:type="fixed"/>'
            '<w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="0" w:type="dxa"/>'
            '<w:bottom w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid><w:gridCol w:w="{EQ_SIDE}"/><w:gridCol w:w="{mid}"/>'
            f'<w:gridCol w:w="{EQ_SIDE}"/></w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            + tc(EQ_SIDE, '', 'EqNum') + tc(mid, math_display(tex, SZ_BODY), 'EqCell')
            + tc(EQ_SIDE, text_run(f'({num})') if num else '', 'EqNum')
            + '</w:tr></w:tbl>')


# ======================================================================
# スタイル・設定
# ======================================================================

def _rfonts(latin, ea):
    return f'<w:rFonts w:ascii="{latin}" w:eastAsia="{ea}" w:hAnsi="{latin}" w:cs="{latin}"/>'


def _sz(sz):
    return f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'


def _sp(before=0, after=0, line=240, rule='auto'):
    return f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="{rule}"/>'


HEAD_RPR = _rfonts(FONT_HEAD_LATIN, FONT_GOTH) + '<w:b/><w:bCs/><w:color w:val="000000"/>'
TOC_TAB = f'<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_W - 10}"/></w:tabs>'

# (styleId, 名前, 組み込みか, basedOn, pPr, rPr)．pPr・rPr の子要素はスキーマの順に書く
STYLES = [
    ('Normal', 'Normal', True, None,
     '<w:widowControl/>' + _sp(0, 0, LINE_115) + '<w:jc w:val="both"/>',
     _rfonts(FONT_LATIN, FONT_MIN) + '<w:color w:val="000000"/><w:kern w:val="2"/>' + _sz(SZ_BODY)
     + '<w:lang w:val="en-US" w:eastAsia="ja-JP" w:bidi="ar-SA"/>'),
    ('Heading1', 'heading 1', True, 'Normal',
     '<w:keepNext/><w:keepLines/><w:pageBreakBefore/>' + _sp(0, 480) + NO_INDENT
     + '<w:jc w:val="left"/><w:outlineLvl w:val="0"/>', HEAD_RPR + _sz(SZ_H1)),
    ('Heading2', 'heading 2', True, 'Normal',
     '<w:keepNext/><w:keepLines/>' + _sp(240, 120) + NO_INDENT + '<w:jc w:val="left"/><w:outlineLvl w:val="1"/>',
     HEAD_RPR + _sz(SZ_H2)),
    ('Heading3', 'heading 3', True, 'Normal',
     '<w:keepNext/><w:keepLines/>' + _sp(160, 60) + NO_INDENT + '<w:jc w:val="left"/><w:outlineLvl w:val="2"/>',
     HEAD_RPR + _sz(SZ_H3)),
    ('TOC1', 'toc 1', True, 'Normal', TOC_TAB + _sp(100, 0, LINE_115) + '<w:ind w:left="0"/>', ''),
    ('TOC2', 'toc 2', True, 'Normal', TOC_TAB + _sp(0, 0, LINE_115) + '<w:ind w:left="440"/>', ''),
    ('FrontTitle', '前付けの題（目次に載せない）', False, 'Normal',
     '<w:keepNext/><w:keepLines/><w:pageBreakBefore/>' + _sp(0, 480) + NO_INDENT
     + '<w:jc w:val="center"/><w:outlineLvl w:val="9"/>', HEAD_RPR + _sz(SZ_H1)),
    ('FrontSubTitle', '前付けの小見出し', False, 'Normal',
     '<w:keepNext/><w:keepLines/>' + _sp(240, 120) + NO_INDENT + '<w:jc w:val="left"/><w:outlineLvl w:val="9"/>',
     HEAD_RPR + _sz(SZ_H2)),
    ('Body', '本文（1 字下げ）', False, 'Normal', '<w:ind w:firstLineChars="100" w:firstLine="220"/>', ''),
    ('ListItem', '箇条書き', False, 'Normal', '', ''),
    ('FigPara', '図', False, 'Normal',
     '<w:keepNext/>' + _sp(120, 60) + NO_INDENT + '<w:jc w:val="center"/>', ''),
    ('FigCaption', '図のキャプション', False, 'Normal',
     '<w:keepLines/>' + _sp(0, 200) + '<w:ind w:left="284" w:right="284" w:firstLineChars="0" w:firstLine="0"/>'
     + '<w:jc w:val="both"/>', _sz(SZ_CAPTION)),
    ('TabCaption', '表のキャプション', False, 'Normal',
     '<w:keepNext/><w:keepLines/>' + _sp(160, 60)
     + '<w:ind w:left="284" w:right="284" w:firstLineChars="0" w:firstLine="0"/><w:jc w:val="both"/>',
     _sz(SZ_CAPTION)),
    ('TableText', '表の文字', False, 'Normal', _sp(0, 0) + NO_INDENT + '<w:jc w:val="center"/>', _sz(SZ_TABLE)),
    ('AlgoCaption', 'アルゴリズムの見出し', False, 'Normal',
     '<w:keepNext/>' + _sp(20, 20) + NO_INDENT + '<w:jc w:val="left"/>', _sz(SZ_CODE)),
    ('Code', 'アルゴリズムの本文（等幅）', False, 'Normal',
     '<w:autoSpaceDE w:val="0"/><w:autoSpaceDN w:val="0"/>' + _sp(0, 0) + NO_INDENT + '<w:jc w:val="left"/>',
     _rfonts(FONT_MIN, FONT_MIN) + _sz(SZ_CODE)),
    ('RefItem', '参考文献', False, 'Normal',
     '<w:tabs><w:tab w:val="left" w:pos="480"/></w:tabs>' + _sp(0, 40, LINE_115)
     + '<w:ind w:left="480" w:hanging="480"/><w:jc w:val="both"/>', _sz(SZ_REF)),
    ('EqCell', '別行立ての数式', False, 'Normal', _sp(60, 60) + NO_INDENT + '<w:jc w:val="center"/>', ''),
    ('EqNum', '式番号', False, 'Normal', _sp(0, 0) + NO_INDENT + '<w:jc w:val="right"/>', ''),
    ('Cover', '表紙', False, 'Normal', _sp(0, 0) + NO_INDENT + '<w:jc w:val="center"/>', ''),
]


def setup_styles(doc):
    st = doc.styles.element
    dd = st.find(qn('w:docDefaults'))
    if dd is not None:
        st.remove(dd)
    st.insert(0, parse_xml(
        f'<w:docDefaults {NS_W}><w:rPrDefault><w:rPr>{_rfonts(FONT_LATIN, FONT_MIN)}<w:kern w:val="2"/>'
        f'{_sz(SZ_BODY)}<w:lang w:val="en-US" w:eastAsia="ja-JP" w:bidi="ar-SA"/></w:rPr></w:rPrDefault>'
        f'<w:pPrDefault><w:pPr>{_sp(0, 0, LINE_115)}</w:pPr></w:pPrDefault></w:docDefaults>'))
    existing = {s.get(qn('w:styleId')): s for s in st.findall(qn('w:style'))}
    for sid, name, builtin, based, ppr, rpr in STYLES:
        xml = (f'<w:style {NS_W} w:type="paragraph"' + ('' if builtin else ' w:customStyle="1"')
               + (' w:default="1"' if sid == 'Normal' else '') + f' w:styleId="{sid}">'
               f'<w:name w:val="{name}"/>' + (f'<w:basedOn w:val="{based}"/>' if based else '')
               + ('<w:next w:val="Body"/>' if sid.startswith('Heading') or sid.startswith('Front') else '')
               + ('<w:uiPriority w:val="39"/>' if sid.startswith('TOC') else '')
               + f'<w:qFormat/><w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>')
        el = parse_xml(xml)
        if sid in existing:
            existing[sid].addprevious(el)
            st.remove(existing[sid])
        else:
            st.append(el)


def setup_settings(doc):
    s = doc.settings.element
    for cs in s.iter(qn('w:compatSetting')):
        if cs.get(qn('w:name')) == 'compatibilityMode':
            cs.set(qn('w:val'), '15')
    tab = s.find(qn('w:defaultTabStop'))
    if tab is not None:
        tab.set(qn('w:val'), '440')


def setup_theme(doc):
    """テーマのフォントを本文・見出しのフォントにそろえる（Word が目次の段落記号などに使う）．"""
    for rel in doc.part.rels.values():
        if rel.is_external or not rel.reltype.endswith('/theme'):
            continue
        part = rel.target_part
        x = part.blob.decode('utf-8')

        def repl(m, latin, ea):
            body = re.sub(r'<a:latin typeface="[^"]*"', f'<a:latin typeface="{latin}"', m.group(0), count=1)
            return re.sub(r'<a:ea typeface="[^"]*"', f'<a:ea typeface="{ea}"', body, count=1)
        x = re.sub(r'<a:majorFont>.*?</a:majorFont>', lambda m: repl(m, FONT_HEAD_LATIN, FONT_GOTH), x, flags=re.S)
        x = re.sub(r'<a:minorFont>.*?</a:minorFont>', lambda m: repl(m, FONT_LATIN, FONT_MIN), x, flags=re.S)
        part._blob = x.encode('utf-8')


def setup_footer(doc):
    """前付け（2 番目の節）にページ番号のフッターを置く．本文の節はこれを引き継ぐ（番号の書式は節ごと）．"""
    secs = doc.sections
    ftr = secs[1].footer
    ftr.is_linked_to_previous = False
    el = ftr._element
    for child in list(el):
        el.remove(child)
    el.append(parse_xml(
        f'<w:p {NS_W}><w:pPr>{_sp(0, 0)}{NO_INDENT}<w:jc w:val="center"/></w:pPr>'
        f'{fld_runs("PAGE", SZ_FOOTER, "1")}</w:p>'))


# ======================================================================
# 文書の組み立て
# ======================================================================

def render_blocks(doc, add, blocks, numbers, front=False):
    for b in blocks:
        _SRC[0] = b['src']
        t = b['t']
        if t == 'h':
            text = replace_cites(b['text'], numbers)
            lv = b['level']
            if front:
                style, sz = ('FrontTitle', SZ_H1) if lv == 1 else ('FrontSubTitle', SZ_H2)
            else:
                style, sz = {1: ('Heading1', SZ_H1), 2: ('Heading2', SZ_H2)}.get(lv, ('Heading3', SZ_H3))
            add(P(inline_xml(text, sz, math_bold=True), style))
            stat('見出し')
        elif t == 'p':
            add(P(inline_xml(replace_cites(b['text'], numbers), SZ_BODY), 'Body',
                  NO_INDENT if b['noindent'] else ''))
            stat('段落')
        elif t == 'li':
            text = replace_cites(b['text'], numbers)
            if b['kind'] == 'bullet':
                inner = text_run('・') + inline_xml(text, SZ_BODY)
                ppr = '<w:ind w:left="440" w:hanging="220"/>'
            else:
                inner = text_run(b['marker']) + '<w:r><w:tab/></w:r>' + inline_xml(text, SZ_BODY)
                ppr = '<w:tabs><w:tab w:val="left" w:pos="550"/></w:tabs><w:ind w:left="550" w:hanging="330"/>'
            add(P(inner, 'ListItem', ppr))
            stat('箇条書き')
        elif t == 'eq':
            add(equation_xml(b['tex'], b['num']))
            stat('数式（別行）')
        elif t == 'fig':
            add_figure(doc, add, dict(b, caption=replace_cites(b['caption'], numbers)))
        elif t == 'table':
            if b['caption']:
                add(P(inline_xml(replace_cites(b['caption'], numbers), SZ_CAPTION), 'TabCaption'))
            add(table_xml([replace_cites(c, numbers) for c in b['header']],
                          [[replace_cites(c, numbers) for c in r] for r in b['rows']],
                          caption=(b['caption'] or '').replace('*', '')))
            add(SPACER_P)
            stat('表')
        elif t == 'code':
            add(code_box_xml(b['lines']))
            add(SPACER_P)
            stat('アルゴリズム')
        else:
            raise ValueError(f'unknown block: {t}')
    _SRC[0] = ''


def fix_adjacent_tables(body):
    """表が続くと Word が 1 つの表に結合するので，間に極小の段落を入れる（文書の末尾の表の後にも）．"""
    kids = list(body)
    for a, b in zip(kids, kids[1:]):
        if a.tag == qn('w:tbl') and b.tag in (qn('w:tbl'), qn('w:sectPr')):
            a.addnext(parse_xml(TINY_P))


def build(out_docx=OUT_DOCX, ch_dir=CH_DIR):
    srcs = collect_sources(ch_dir)
    notes = []
    if srcs['abstract'] is None:
        notes.append('要旨（ch0_要旨.md）はまだないので入れない')
    for p in srcs['extra_abstract']:
        warn(f'ch0 のファイルが複数ある（{os.path.basename(p)} は使わない）')
    have = {k for k, _ in srcs['chapters']}
    missing = [k for k in range(1, 9) if k not in have]
    if missing:
        notes.append('第 ' + '・'.join(map(str, missing)) + ' 章の原稿はまだないので飛ばす')
    if not srcs['ack']:
        notes.append('謝辞（ch9_謝辞.md）はまだないので入れない')
    if srcs['appendix'] is None:
        notes.append('付録（付録.md）はまだないので入れない')

    parts = []                                    # (役割, ブロックの列)．組む順
    if srcs['abstract']:
        parts.append(('front', parse_md(srcs['abstract'])))
    for _, p in srcs['chapters']:
        parts.append(('body', parse_md(p)))
    for p in srcs['ack']:
        parts.append(('body', parse_md(p)))
    appendix = parse_md(srcs['appendix']) if srcs['appendix'] else None

    all_blocks = [b for _, bl in parts for b in bl] + (appendix or [])
    numbers = number_citations(all_blocks)
    refs = load_refs(srcs['refs'])
    for k in numbers:
        if k not in refs:
            warn(f'引用したキー {k} が refs.md にない')
    for k in refs:
        if k not in numbers:
            warn(f'refs.md の {k} は本文で引用していない（参考文献に載せない）')

    doc = Document()
    setup_styles(doc)
    setup_settings(doc)
    setup_theme(doc)
    body = doc.element.body
    for el in list(body):
        if el.tag != qn('w:sectPr'):
            body.remove(el)
    final = body.find(qn('w:sectPr'))
    final.getparent().replace(final, parse_xml(sect_xml('decimal', 1)))

    def add(xml):
        el = parse_xml(xml)
        body.insert(len(body) - 1, el)
        return el

    # 1. 表紙（ページ番号なし．最後の段落で節を閉じる）
    fields = read_cover_fields()
    cp = doc.core_properties                      # PDF の文書情報にもなる（既定は作成者「python-docx」）
    cp.title, cp.author, cp.last_modified_by = fields.get('題目', ''), fields.get('氏名', ''), fields.get('氏名', '')
    cp.subject = cp.keywords = cp.comments = cp.category = ''
    cover = cover_paragraphs(fields)
    for x in cover:
        last = add(x)
    last.find(qn('w:pPr')).append(parse_xml(sect_xml()))

    # 2. 要旨・3. 目次（ページ番号は i, ii, …）
    for role, bl in parts:
        if role == 'front':
            render_blocks(doc, add, bl, numbers, front=True)
    add(P(text_run('目次'), 'FrontTitle'))
    add(P(fld_runs('TOC \\o "1-2" \\h \\z \\u', placeholder='（目次は Word で更新する）'), 'TOC1'))
    add(f'<w:p {NS}><w:pPr>{_sp(0, 0, 20, "exact")}<w:rPr>{_sz(2)}</w:rPr>'
        f'{sect_xml("lowerRoman", 1)}</w:pPr></w:p>')

    # 4. 本文 → 謝辞 → 参考文献 → 付録（ページ番号は 1, 2, …）
    for role, bl in parts:
        if role == 'body':
            render_blocks(doc, add, bl, numbers)
    if numbers:
        add(P(text_run('参考文献'), 'Heading1'))
        for key, n in sorted(numbers.items(), key=lambda kv: kv[1]):
            text = refs.get(key, f'［refs.md にない：{key}］')
            add(P(text_run(f'[{n}]') + '<w:r><w:tab/></w:r>' + inline_xml(text, SZ_REF), 'RefItem'))
        stat('参考文献', len(numbers))
    if appendix:
        render_blocks(doc, add, appendix, numbers)

    fix_adjacent_tables(body)
    setup_footer(doc)
    try:
        doc.save(out_docx)
    except PermissionError:
        sys.exit(f'{out_docx} に書き込めない（Word などで開いていれば閉じてから実行する）')
    return dict(notes=notes, numbers=numbers, refs=refs, srcs=srcs)


# ======================================================================
# Word で目次を更新して PDF を書き出す
# ======================================================================

def _winword_pids():
    try:
        out = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq WINWORD.EXE', '/FO', 'CSV', '/NH'],
                             capture_output=True, text=True, errors='replace').stdout
    except OSError:
        return set()
    pids = set()
    for line in out.splitlines():
        cells = [c.strip('"') for c in line.split('","')]
        if len(cells) > 1 and cells[0].lower().startswith('winword') and cells[1].isdigit():
            pids.add(int(cells[1]))
    return pids


def export_with_word(docx_path, pdf_path, timeout=600):
    """Word を別インスタンスで起動し，目次を更新して docx に保存し，PDF（見出しのしおり付き）を書き出す．
    timeout 秒で終わらなければ，この関数が起動した WINWORD.EXE だけを強制終了する．"""
    import pywintypes
    import win32com.client
    before = _winword_pids()
    hung = []

    def kill():
        hung.append(True)
        for pid in _winword_pids() - before:
            subprocess.run(['taskkill', '/F', '/PID', str(pid)], capture_output=True)

    timer = threading.Timer(timeout, kill)
    timer.daemon = True
    timer.start()
    word = d = None
    info = {}
    try:
        word = win32com.client.DispatchEx('Word.Application')   # 開いている Word には触らない
        word.Visible = False
        word.DisplayAlerts = 0
        d = word.Documents.Open(os.path.abspath(docx_path), False, False, False)
        d.Repaginate()
        if d.TablesOfContents.Count >= 1:
            toc = d.TablesOfContents(1)
            toc.Update()
            d.Repaginate()
            toc.Update()                     # 目次の行数でページが動いた分を 2 回目で反映する
            oms = toc.Range.OMaths           # 見出しの数式の太字が目次にも写るので外す
            for k in range(1, oms.Count + 1):
                oms(k).Range.Font.Bold = False
            info['toc_entries'] = toc.Range.Paragraphs.Count
            info['toc_text'] = toc.Range.Text
        d.Repaginate()
        info['pages'] = d.ComputeStatistics(2)                    # wdStatisticPages
        try:
            # 本文の節（3 番目）の最初の文字のページ＝表紙と前付けのページ数 + 1
            info['body_start'] = d.Sections(d.Sections.Count).Range.Characters(1).Information(3)
        except pywintypes.com_error:
            pass
        d.Save()
        # ExportAsFixedFormat(出力, PDF, 開かない, 印刷向け, 全体, 1, 1, 本文, 文書情報, IRM, 見出しのしおり,
        #                     構造タグ, 埋め込めない字は画像, PDF/A にしない)
        d.ExportAsFixedFormat(os.path.abspath(pdf_path), 17, False, 0, 0, 1, 1, 0, True, True, 1, True, True, False)
    except pywintypes.com_error as ex:
        if hung:
            raise RuntimeError(
                f'Word が {timeout} 秒で応答しないため強制終了した．Word の回復の状態が原因のことがある．'
                '次の 2 つを消してから再実行する: reg delete '
                'HKCU\\Software\\Microsoft\\Office\\16.0\\Word\\Resiliency\\DisabledItems /f ・ '
                'reg delete HKCU\\Software\\Microsoft\\Office\\16.0\\Word\\Resiliency\\DocumentRecovery /f') from ex
        raise
    finally:
        timer.cancel()
        if d is not None:
            try:
                d.Close(False)
            except pywintypes.com_error:
                pass
        if word is not None:
            try:
                word.Quit(0)
            except pywintypes.com_error:
                pass
    return info


def restore_images(pdf_path, paths):
    """Word は PDF に書き出すときに図を 200 dpi に落とすので，元の画像に差し替える（位置と大きさは変えない）．"""
    import fitz
    d = fitz.open(pdf_path)
    shown = [(i, q['xref']) for i in range(d.page_count)
             for q in sorted(d[i].get_image_info(xrefs=True), key=lambda q: q['bbox'][1])]
    if len(shown) != len(paths) or len({x for _i, x in shown}) != len(shown):
        warn(f'PDF の図の数（{len(shown)}）が原稿の図の数（{len(paths)}）と合わないので，図を差し替えなかった')
        d.close()
        return
    for (i, xref), path in zip(shown, paths):
        d[i].replace_image(xref, filename=path)
    tmp = pdf_path + '.tmp'
    d.save(tmp, garbage=3, deflate=True)
    d.close()
    os.replace(tmp, pdf_path)
    print(f'図を元の解像度に差し替えた: {len(paths)} 点')


# ======================================================================
# PDF の確認
# ======================================================================

def check_pdf(pdf_path):
    import fitz
    d = fitz.open(pdf_path)
    W, H = d[0].rect.width, d[0].rect.height
    left, right = MARGIN / 20, (PAGE_W - MARGIN) / 20
    bottom = (PAGE_H - MARGIN) / 20
    print(f'PDF のページ数: {d.page_count}')

    fonts = {}
    for pg in d:
        for f in pg.get_fonts(full=True):
            ext, ftype, basefont = f[1], f[2], f[3]
            name = basefont.split('+', 1)[1] if re.match(r'^[A-Z]{6}\+', basefont) else basefont
            emb = ext not in ('', 'n/a')
            fonts[name] = (ftype, fonts.get(name, (None, True))[1] and emb)
    print(f'PDF のフォント（{len(fonts)} 種）:')
    for name, (ftype, emb) in sorted(fonts.items()):
        print(f'  {name}（{ftype}）: {"埋め込み済み" if emb else "埋め込まれていない！"}')
    notemb = [k for k, v in fonts.items() if not v[1]]
    print(f'  → 埋め込まれていないフォント: {", ".join(notemb) if notemb else "なし"}')

    tol = 1.0
    hang_chars = set('，．、。,.）」』】〕〉》’”')
    over, blank, n_hang = [], [], 0
    for pno, pg in enumerate(d, 1):
        items = []
        body_text = ''
        for b in pg.get_text('rawdict')['blocks']:
            if b['type'] != 0:
                continue
            for ln in b['lines']:
                chars = [c for sp in ln['spans'] for c in sp['chars']]
                text = ''.join(c['c'] for c in chars)
                if ln['bbox'][1] < bottom:
                    body_text += text
                # 行末の空白と，行末の句読点・閉じ括弧の「ぶら下げ」（Word の既定）は右の余白に出てよい
                end = len(chars)
                while end and chars[end - 1]['c'].isspace():
                    end -= 1
                hang_from = end
                while hang_from and chars[hang_from - 1]['c'] in hang_chars:
                    hang_from -= 1
                bad = []
                for k, c in enumerate(chars[:end]):
                    if c['c'].isspace():
                        continue
                    x0, x1 = c['bbox'][0], c['bbox'][2]
                    if x0 >= left - tol and x1 <= right + tol:
                        continue
                    if k >= hang_from and x0 >= left and x1 <= right + 12.5:
                        n_hang += 1
                    else:
                        bad.append((x0, x1))
                if bad:
                    items.append(f'文字「{text.strip()[:14]}」x={min(a for a, _ in bad):.0f}〜{max(b for _, b in bad):.0f}')
        for dr in pg.get_drawings():
            r = dr['rect']
            if r.x0 < left - tol or r.x1 > right + tol:
                items.append(f'線 x={r.x0:.0f}〜{r.x1:.0f}')
        imgs = pg.get_image_info()
        for im in imgs:
            x0, _, x1, _ = im['bbox']
            if x0 < left - tol or x1 > right + tol:
                items.append(f'図 x={x0:.0f}〜{x1:.0f}')
        if items:
            over.append((pno, items))
        if not body_text.strip() and not imgs:
            blank.append(pno)
    if over:
        print(f'本文の枠（左右 {left:.0f}〜{right:.0f}pt）からのはみ出し:')
        for pno, items in over:
            print(f'  p{pno}: ' + ' / '.join(items[:4]) + (f' ほか {len(items) - 4} 件' if len(items) > 4 else ''))
    else:
        print('本文の枠からのはみ出し: なし')
    print(f'  （行末の句読点・閉じ括弧のぶら下げ {n_hang} 字は除いた）')
    print(f'空白のページ: {", ".join(f"p{x}" for x in blank) if blank else "なし"}')
    return dict(pages=d.page_count, fonts=fonts, over=over, blank=blank, hang=n_hang)


# ======================================================================

def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    ap = argparse.ArgumentParser(description='本論の docx と PDF を作る')
    ap.add_argument('--no-pdf', action='store_true', help='docx のみを作る（Word を使わない）')
    ap.add_argument('--timeout', type=int, default=600, help='Word の処理の待ち時間の上限（秒）')
    args = ap.parse_args(argv)

    for path in [OUT_DOCX] + ([] if args.no_pdf else [OUT_PDF]):
        if os.path.exists(path):
            try:
                with open(path, 'ab'):
                    pass
            except PermissionError:
                sys.exit(f'{path} に書き込めない（Word や PDF のビューアーで開いていれば閉じてから実行する）')

    res = build()
    print('docx:', OUT_DOCX)
    for n in res['notes']:
        print('  ・' + n)
    chs = ', '.join(os.path.basename(p) for _, p in res['srcs']['chapters'])
    print(f'  章の原稿: {chs}')
    order = ['見出し', '段落', '箇条書き', '数式（別行）', '数式（文中）', '図', '図（ファイルなし）',
             '表', 'アルゴリズム', '参考文献', '数式の変換失敗']
    print('  ' + ' / '.join(f'{k} {STATS[k]}' for k in order if k in STATS))

    if not args.no_pdf:
        info = export_with_word(OUT_DOCX, OUT_PDF, args.timeout)
        print('pdf:', OUT_PDF)
        restore_images(OUT_PDF, FIG_PATHS)
        print(f'Word のページ数: {info.get("pages")}'
              + (f'（本文は {info["body_start"]} ページ目から）' if info.get('body_start') else ''))
        n_toc = info.get('toc_entries', 0)
        bad = ('目次項目が見つかりません' in info.get('toc_text', '')
               or 'No table of contents entries' in info.get('toc_text', ''))
        print(f'目次の項目: {n_toc}' + ('（見出しが拾われていない！）' if bad or n_toc < 2 else ''))
        check_pdf(OUT_PDF)

    if WARNINGS:
        print(f'警告（{len(WARNINGS)} 件）:')
        for w in WARNINGS:
            print('  ' + w)
    else:
        print('警告: なし')


if __name__ == '__main__':
    main()
