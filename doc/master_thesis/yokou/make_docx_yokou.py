#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""yokou.md から修士論文予稿の docx（専攻テンプレート準拠）を生成し，Word で PDF を書き出す．

usage: .venv/Scripts/python make_docx_yokou.py [--no-pdf]
       既定で Word（Windows）により PDF を書き出し，図を元の解像度に差し替えて，
       ページ数・各段の下端・フォントの埋め込み・見出し表の題目のはみ出しを表示する．

テンプレート（../guidelines/2.経営システム工学専攻修士論文予稿テンプレート2026.docx）の実測仕様:
  - 1 ページ目上部の題目・見出し表は 1 段のセクション，本文は 2 段（段間 425twips，段幅 4606twips）
  - 本文は標準スタイル（MS明朝 9pt・1 字下げ・行送り 1.1）
  - 見出しは 見出し 1・2（自動採番），図の見出しは「要旨図見出し」，表の見出しは「表見出し」，
    参考文献は「要旨参考文献見出し」「要旨参考文献」

yokou.md の書き方:
  - 冒頭の「- 項目：値」の行は見出し表に入れる（題目・Title・専攻名・氏名・Name・指導教員・研究指導名・学籍番号）
  - 「## 見出し」は見出し 1，「### 見出し」は見出し 2，「## 参考文献」以降の「[n] …」は参考文献
  - $$ … $$ は数式（1 本目が式(1)＝順序偏差 D，2 本目が式(2)＝重み付き和 F）
  - ![図N. キャプション](figures/xxx.png) は段幅の図，**表 N.** キャプション の次の | 行は表
  - 「>」で始まる行・「# 」の題名行は入れない
  - 文中の記法は APIEMS 版 builder と共通: **太字** / $数式$
"""
import copy
import os
import re
import sys

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.shared import Emu, Twips

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'paper_apiems2026')))
import builder as ab  # noqa: E402  （$数式$ の runs と式(1)(2) の OMML を再利用）

TEMPLATE = os.path.normpath(os.path.join(
    HERE, '..', 'guidelines', '2.経営システム工学専攻修士論文予稿テンプレート2026.docx'))
MD = os.path.join(HERE, 'yokou.md')
OUT = os.path.join(HERE, 'yokou.docx')
PDF = os.path.join(HERE, 'yokou.pdf')
FIG_DIR = os.path.join(HERE, 'figures')

EA = 'ＭＳ 明朝'
NS = f'{ab.NS_W} {ab.NS_M}'

# 段組（テンプレ最終 sectPr の実測, twips）
PAGE_W, MAR, COL_GAP = 11906, 1134, 425
TEXT_W = PAGE_W - MAR * 2                    # 9638
COL_W = (TEXT_W - COL_GAP) // 2              # 4606

TITLE_SZ = 18     # 見出し表の研究題目の文字サイズ（half-points）．MS明朝 9pt（テンプレの指示）
CELL_SZ = 18      # 見出し表の記入欄は MS明朝 9pt（テンプレの指示）
TABLE_SZ = 16     # 本文中の表の文字 8pt
EQ_SZ = 20        # 数式の基本サイズ 10pt（テンプレの指示）


# ---------------- 原稿の読み込み ----------------

def parse(md_path=MD):
    lines = open(md_path, encoding='utf-8').read().split('\n')
    header, blocks = {}, []
    i, eq_n, started, in_refs = 0, 0, False, False
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith('>') or s == '---' or (s.startswith('# ') and not started):
            i += 1
            continue
        if not started and s.startswith('- ') and '：' in s:
            k, v = s[2:].split('：', 1)
            header[k.strip()] = v.strip()
            i += 1
            continue
        if s.startswith('## '):
            started = True
            head = s[3:].strip()
            in_refs = head == '参考文献'
            blocks.append(('refs_heading' if in_refs else 'h1', head))
            i += 1
            continue
        if s.startswith('### '):
            blocks.append(('h2', s[4:].strip()))
            i += 1
            continue
        if in_refs and re.match(r'^\[\d+\]\s', s):
            blocks.append(('ref', s))
            i += 1
            continue
        m = re.match(r'!\[(.*)\]\((.*)\)\s*$', s)
        if m:
            blocks.append(('fig', os.path.basename(m.group(2)), m.group(1)))
            i += 1
            continue
        if s == '$$':
            buf = []
            i += 1
            while i < len(lines) and lines[i].strip() != '$$':
                buf.append(lines[i].strip())
                i += 1
            i += 1
            eq_n += 1
            lab = re.search(r'\((\d+)\)', ' '.join(buf))
            blocks.append(('eq', eq_n, f'({lab.group(1) if lab else eq_n})'))
            continue
        m = re.match(r'\*\*表\s*(\d+)\.\*\*\s*(.*)$', s)
        if m:
            cap = f'表{m.group(1)}. {m.group(2)}'
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith('|'):
                j += 1
            rows = []
            while j < len(lines) and lines[j].strip().startswith('|'):
                cells = [c.strip() for c in lines[j].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-{2,}:?', c) for c in cells):
                    rows.append(cells)
                j += 1
            blocks.append(('table', cap, rows[0], rows[1:]))
            i = j
            continue
        blocks.append(('p', s))
        i += 1
    return header, blocks


# ---------------- runs と段落 ----------------

_TOKEN = re.compile(r'(\*\*.+?\*\*|\$[^$]+?\$)', re.S)


def runs(text, plain=False, size=None, bold=False):
    """本文の runs．plain=True は書体をスタイルに任せる（見出し・キャプション用）．$…$ は数式 run．"""
    out = []
    for part in _TOKEN.split(text):
        if not part:
            continue
        if part.startswith('**') and part.endswith('**') and len(part) > 4:
            out.append(runs(part[2:-2], plain, size, bold=True))
            continue
        if part.startswith('$') and part.endswith('$'):
            r = ab._math_runs(part[1:-1], east_asia=None, bold=bold)
        elif plain:
            r = (f'<w:r><w:rPr>{"<w:b/>" if bold else ""}</w:rPr>'
                 f'<w:t xml:space="preserve">{ab._esc(part)}</w:t></w:r>')
        else:
            r = ab._run(part, bold=bold, east_asia=EA)
        if size:
            r = r.replace('</w:rPr>', f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr>')
        out.append(r)
    return ''.join(out)


def P(inner, ppr=''):
    return f'<w:p {NS}><w:pPr>{ppr}</w:pPr>{inner}</w:p>'


NO_INDENT = '<w:ind w:firstLineChars="0" w:firstLine="0"/>'


def para_equation(n, number):
    omml = ab.omml_eq1() if n == 1 else ab.omml_eq2()
    omml = omml.replace('<w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>',
                        '<w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>'
                        f'<w:sz w:val="{EQ_SZ}"/><w:szCs w:val="{EQ_SZ}"/>')
    tabs = (f'<w:tabs><w:tab w:val="center" w:pos="{COL_W // 2}"/>'
            f'<w:tab w:val="right" w:pos="{COL_W}"/></w:tabs>')
    inner = '<w:r><w:tab/></w:r>' + omml + '<w:r><w:tab/></w:r>' + runs(number)
    return P(inner, NO_INDENT + tabs + '<w:spacing w:before="40" w:after="40"/>')


def table_xml(header, rows, widths=None, total_w=COL_W, fs=TABLE_SZ):
    n = len(header)
    # 2 列の表（項目と設定）は 3:7 で両列とも左寄せ，3 列以上は先頭列だけ左寄せ
    widths = widths or ([0.3, 0.7] if n == 2 else [0.37] + [0.63 / (n - 1)] * (n - 1))
    left_cols = {0, 1} if n == 2 else {0}
    tw = [int(total_w * w / sum(widths)) for w in widths]

    def cell(text, w, top=False, bottom=False, left_align=False, keep_next=False):
        borders = '<w:tcBorders>'
        if top:
            borders += '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        if bottom:
            borders += '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        borders += '</w:tcBorders>'
        jc = '<w:jc w:val="left"/>' if left_align else '<w:jc w:val="center"/>'
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{borders}</w:tcPr>'
                f'<w:p><w:pPr>{"<w:keepNext/>" if keep_next else ""}{NO_INDENT}'
                f'<w:spacing w:line="220" w:lineRule="exact"/>{jc}</w:pPr>'
                f'{runs(text, size=fs)}</w:p></w:tc>')

    xml = (f'<w:tbl {NS}><w:tblPr><w:tblW w:w="{total_w}" w:type="dxa"/>'
           '<w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
           '<w:tblCellMar><w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tblCellMar>'
           '</w:tblPr><w:tblGrid>' + ''.join(f'<w:gridCol w:w="{w}"/>' for w in tw) + '</w:tblGrid>')
    keep = '<w:trPr><w:cantSplit/></w:trPr>'
    xml += '<w:tr>' + keep + ''.join(cell(h, tw[j], top=True, bottom=True, left_align=j in left_cols, keep_next=True)
                                     for j, h in enumerate(header)) + '</w:tr>'
    for r, row in enumerate(rows):
        last = r == len(rows) - 1
        xml += '<w:tr>' + keep + ''.join(cell(c, tw[j], bottom=last, left_align=j in left_cols, keep_next=not last)
                                         for j, c in enumerate(row)) + '</w:tr>'
    return xml + '</w:tbl>'


# ---------------- 見出し表 ----------------

def _set_cell(tc, texts, size=CELL_SZ, jc='center', keep_ppr=False):
    """セルの段落を texts（1 要素＝1 行）で置き換える．値の中の <br> でも改行する．"""
    texts = [x.strip() for t in texts for x in t.split('<br>')]
    old = tc.findall(qn('w:p'))
    ppr0 = old[0].find(qn('w:pPr')) if (old and keep_ppr) else None
    for p in old:
        tc.remove(p)
    for t in texts:
        p = parse_xml(P(runs(t, size=size), NO_INDENT + f'<w:jc w:val="{jc}"/>'))
        if ppr0 is not None:
            p.remove(p.find(qn('w:pPr')))
            p.insert(0, copy.deepcopy(ppr0))
        tc.append(p)


def fill_header(doc, h):
    tbl = doc.element.body.find(qn('w:tbl'))
    trs = tbl.findall(qn('w:tr'))
    tcs = [tr.findall(qn('w:tc')) for tr in trs]
    if h.get('専攻名'):
        _set_cell(tcs[0][1], [h['専攻名']])
    if h.get('氏名') or h.get('Name'):
        _set_cell(tcs[0][3], [x for x in (h.get('氏名'), h.get('Name')) if x])
    if h.get('指導教員'):
        # 「　　　　印」の空白に名前を入れる（押印は Moodle 提出では不要）
        _set_cell(tcs[0][5], [h['指導教員'] + '　印', 'Seal'], jc='right', keep_ppr=True)
    if h.get('研究指導名'):
        _set_cell(tcs[1][1], [h['研究指導名']])
    if h.get('学籍番号'):
        # 2 段落目（「-」）を学籍番号に置き換える．CD はハイフンで区切って書く
        p = tcs[1][3].findall(qn('w:p'))[1]
        for r in p.findall(qn('w:r')):
            p.remove(r)
        for el in parse_xml(P(runs(h['学籍番号'], size=CELL_SZ))).findall(qn('w:r')):
            p.append(el)
    if h.get('題目') or h.get('Title'):
        # 和文題目の中の英語の語句（path relinking）は行の途中で割らない
        jp = (h.get('題目') or '').replace('path relinking', 'path relinking')
        _set_cell(tcs[3][1], [x for x in (jp, h.get('Title')) if x], size=TITLE_SZ)


# ---------------- 組み立て ----------------

def build(header, blocks, out=OUT, template=TEMPLATE):
    doc = Document(template)
    body = doc.element.body

    # 1 段の題目・見出し表のセクション（sectPr を持つ段落）までを残し，テンプレの説明文は消す
    keep_until = None
    for idx, el in enumerate(list(body)):
        if el.tag == qn('w:p'):
            ppr = el.find(qn('w:pPr'))
            if ppr is not None and ppr.find(qn('w:sectPr')) is not None:
                keep_until = idx
                break
    if keep_until is None:
        raise RuntimeError('テンプレの見出し表のセクション区切りが見つからない')
    # 1 ページ目の下余白は見出し表のセクションの値（テンプレは 363twip＝6.4mm）で決まり，
    # 本文が下余白 25mm に入り込む．本文のセクションと同じ 1418twip にそろえる
    sect1 = list(body)[keep_until].find(qn('w:pPr')).find(qn('w:sectPr'))
    sect1.find(qn('w:pgMar')).set(qn('w:bottom'), '1418')
    for el in list(body)[keep_until + 1:]:
        if el.tag != qn('w:sectPr'):
            body.remove(el)

    fill_header(doc, header)

    def add(xml):
        el = parse_xml(xml)
        body.insert(len(body) - 1, el)
        return el

    def add_picture(fname):
        from PIL import Image
        path = os.path.join(FIG_DIR, fname)
        img = Image.open(path)
        w_px, h_px = img.size
        dpi = img.info.get('dpi', (400, 400))[0] or 400
        w_tw = min(COL_W, int(round(w_px / float(dpi) * 1440)))
        w_emu = int(Twips(w_tw))
        h_emu = int(w_emu * h_px / w_px)
        p = add(P('', NO_INDENT + '<w:keepNext/><w:spacing w:before="60" w:after="0" '
                      'w:line="240" w:lineRule="auto"/><w:jc w:val="center"/>'))
        from docx.text.paragraph import Paragraph
        Paragraph(p, doc._body).add_run().add_picture(path, width=Emu(w_emu), height=Emu(h_emu))

    for b in blocks:
        kind = b[0]
        if kind == 'h1':
            add(P(runs(b[1], plain=True), '<w:pStyle w:val="1"/>'))
        elif kind == 'h2':
            add(P(runs(b[1], plain=True), '<w:pStyle w:val="2"/>'))
        elif kind == 'p':
            add(P(runs(b[1])))
        elif kind == 'eq':
            add(para_equation(b[1], b[2]))
        elif kind == 'fig':
            fname, cap = b[1], b[2]
            if os.path.exists(os.path.join(FIG_DIR, fname)):
                add_picture(fname)
            else:   # 図がまだ無いときは枠の代わりに目印を置く
                add(P(runs(f'［図ファイル未作成：{fname}］'), NO_INDENT + '<w:keepNext/><w:jc w:val="center"/>'))
            add(P(runs(cap, plain=True), '<w:pStyle w:val="ac"/><w:keepLines/>'))
        elif kind == 'table':
            cap, head, rows = b[1], b[2], b[3]
            add(P(runs(cap, plain=True), '<w:pStyle w:val="aa"/><w:keepNext/><w:keepLines/>'))
            add(table_xml(head, rows))
            add(P('', NO_INDENT + '<w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="exact"/>'))
        elif kind == 'refs_heading':
            add(P(runs(b[1], plain=True), '<w:pStyle w:val="af4"/><w:keepNext/>'))
        elif kind == 'ref':
            add(P(runs(b[1]), '<w:pStyle w:val="af2"/><w:keepLines/>'
                               '<w:ind w:left="400" w:hanging="400"/><w:jc w:val="both"/>'))
        else:
            raise ValueError(f'unknown block: {kind}')

    doc.save(out)
    return out


# ---------------- PDF と紙面の確認 ----------------

def export_pdf(docx_path, pdf_path):
    """Word で開いて PDF を書き出し，ページ数を返す．"""
    import win32com.client
    word = win32com.client.Dispatch('Word.Application')
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        d = word.Documents.Open(os.path.abspath(docx_path), ReadOnly=True, AddToRecentFiles=False)
        d.Repaginate()
        n = d.ComputeStatistics(2)   # wdStatisticPages
        d.ExportAsFixedFormat(os.path.abspath(pdf_path), 17)   # wdExportFormatPDF
        d.Close(False)
        return n
    finally:
        word.Quit()


def restore_images(pdf_path, paths):
    """Word は PDF に書き出すときに図を 200 dpi に落とすので，元の画像に差し替える（位置と大きさは変えない）．"""
    import fitz
    from PIL import Image
    d = fitz.open(pdf_path)
    mid = d[0].rect.width / 2
    shown = []      # 原稿に出てくる順＝ページ → 左段・右段 → 上から
    for i, pg in enumerate(d):
        info = sorted(pg.get_image_info(xrefs=True), key=lambda q: (q['bbox'][0] >= mid, q['bbox'][1]))
        shown += [(i, q['xref'], q['bbox']) for q in info]
    same = len(shown) == len(paths) and len({x for _i, x, _b in shown}) == len(shown)
    for (_i, _x, (x0, y0, x1, y1)), path in zip(shown, paths):
        w, h = Image.open(path).size
        same = same and abs((x1 - x0) / (y1 - y0) / (w / h) - 1) < 0.01
    if not same:
        print(f'警告: PDF の図（{len(shown)} 点）が原稿の図（{len(paths)} 点）と合わないので，図を差し替えなかった')
        d.close()
        return
    for (i, xref, _b), path in zip(shown, paths):
        d[i].replace_image(xref, filename=path)
    tmp = pdf_path + '.tmp'
    d.save(tmp, garbage=3, deflate=True)
    d.close()
    os.replace(tmp, pdf_path)
    d = fitz.open(pdf_path)
    dpi = [round(q['width'] / (q['bbox'][2] - q['bbox'][0]) * 72) for pg in d for q in pg.get_image_info()]
    d.close()
    print(f'図を元の解像度に差し替えた: {len(paths)} 点，{min(dpi)}〜{max(dpi)} dpi')


def check_pdf(pdf_path, header):
    import fitz
    d = fitz.open(pdf_path)
    W = d[0].rect.width
    mid = W / 2
    print(f'pages: {d.page_count}')
    for pno, pg in enumerate(d, 1):
        bottoms = {'左段': 0.0, '右段': 0.0}
        for b in pg.get_text('dict')['blocks']:
            x0, y0, x1, y1 = b['bbox']
            if b['type'] == 0 and not ''.join(s['text'] for l in b['lines'] for s in l['spans']).strip():
                continue
            if x1 - x0 > W * 0.6:      # 1 段ぶち抜き（見出し表など）は両段に数える
                for k in bottoms:
                    bottoms[k] = max(bottoms[k], y1)
            else:
                k = '左段' if (x0 + x1) / 2 < mid else '右段'
                bottoms[k] = max(bottoms[k], y1)
        print(f'  p{pno}: 下端 左段 {bottoms["左段"]:.0f}pt / 右段 {bottoms["右段"]:.0f}pt'
              f'（本文の下限 約 {pg.rect.height - 70.9:.0f}pt）')
    fonts = {}
    for pg in d:
        for f in pg.get_fonts(full=True):
            fonts[f[3]] = f[1]
    notemb = [k for k, ext in fonts.items() if ext in ('', 'n/a')]
    print(f'fonts: {len(fonts)} 種, 埋め込まれていないもの: {notemb or "なし"}')
    # 見出し表の題目が欄からはみ出して切れていないか（英語題目の末尾の語が 1 ページ目に出るか）
    t1 = d[0].get_text()
    for key in ('題目', 'Title'):
        v = header.get(key)
        if v:
            tail = v.replace(' ', '')[-8:]
            ok = tail in t1.replace(' ', '').replace('\n', '')
            print(f'見出し表の{key}: {"欄に収まっている" if ok else "末尾が見えない（はみ出し）"}')


if __name__ == '__main__':
    header, blocks = parse()
    build(header, blocks)
    kinds = {}
    for b in blocks:
        kinds[b[0]] = kinds.get(b[0], 0) + 1
    print('built:', OUT)
    print('blocks:', ', '.join(f'{k}={v}' for k, v in sorted(kinds.items())))
    body_chars = sum(len(re.sub(r'\$[^$]*\$', 'X', b[1])) for b in blocks if b[0] == 'p')
    print(f'本文の字数（数式は 1 字）: {body_chars}')
    if '--no-pdf' not in sys.argv:
        n = export_pdf(OUT, PDF)
        print(f'Word のページ数: {n}')
        restore_images(PDF, [os.path.join(FIG_DIR, b[1]) for b in blocks if b[0] == 'fig'])
        check_pdf(PDF, header)
        print('pdf:', PDF)
