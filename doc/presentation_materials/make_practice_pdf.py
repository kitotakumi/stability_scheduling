# -*- coding: utf-8 -*-
"""発表練習用の PDF を作る：1 ページに 1 枚のスライドを上いっぱいに置き，その下にそのスライドの読み上げ原稿を置く。

入力:
  スライドの PDF   i ページ目が i 枚目のスライド。
  読み上げ原稿の MD
    - 見出し「## N. 題名（約 S 秒・累計 m:ss）」の N がスライド番号。秒数と累計はページの見出しに出す。
    - 段落は空行で区切る。〔 〕は読まない合図として薄い色で組む。
    - 最初の「## N.」より前（題名・表・注記）は表紙に組む。表紙の表のうち，1 列目が「N 枚目：…」の行は
      通しで計るときの区切りとみなし，N 枚目のページの原稿の末尾に区切りと累計の目安を添える。

出力:
  表紙 1 ページ＋スライド 1 枚につき 1 ページ（幅 420 pt＝A5 の幅，高さ 680 pt）。本編（--pages）の後に，
  予備スライド（--backup。既定は本編より後ろの全スライド）を同じ組み方で原稿欄を空けて置く。
  しおりと，スライド番号のページラベルを付ける。原稿の文字の大きさは，全ページに収まる最も大きい値
  （17 pt まで）にそろえる。欧文は Segoe UI（スライドと同じ），和文は Meiryo で組み，使う字だけに絞って埋め込む。

使い方:
  python make_practice_pdf.py                 # APIEMS 2026 英語版 v2（本編 1〜25 枚目＋予備 26 枚目以降）
  python make_practice_pdf.py --slides A.pdf --script A_script.md --pages 1-20 --backup none --out A_practice.pdf
  python make_practice_pdf.py --if-stale      # 入力かこのスクリプトが出力より新しいときだけ作り直す
  python make_practice_pdf.py --hook          # Claude Code のフック用（--if-stale と同じ判定。結果を
                                              # systemMessage の JSON で返し，失敗しても終了コード 0）
  --if-stale・--hook では，作っている別のプロセスがあれば作らない。出力をほかのアプリ（Acrobat など）が開いていて
  置き換えられないときと，同じ入力で失敗したばかり（10 分以内）のときも作らず，知らせは 1 回だけ出す。
  --hook では，入力が 8 秒変わらなくなるまで待ってから作る（続けて直している間に何度も作らない）。
  作り直せなかったときの記録は出力の隣の「.＜出力名＞.failed」に残し，作り直せたら消す。
必要なもの:  PyMuPDF，fontTools
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SLIDES = os.path.join(HERE, "APIEMS2026_presentation_v2.pdf")
DEFAULT_SCRIPT = os.path.join(HERE, "APIEMS2026_presentation_v2_script.md")
DEFAULT_PAGES = "1-25"
DEFAULT_BACKUP = "rest"            # 本編より後ろの全スライド（none で入れない，範囲でも指定できる）

# ---------------------------------------------------------------- レイアウト（単位 pt）
PAGE_W, PAGE_H = 420, 680          # 幅は A5。高さは原稿が 16 pt 前後で収まるように A5 より少し高くする
MARGIN_X = 22                      # 見出しと原稿の左右の余白（スライドは余白なしで幅いっぱい）
MARGIN_BOTTOM = 20
TIME_BOX_W = 96                    # 見出しの右側（秒数・累計）の幅
FONT_SIZES = [x / 2 for x in range(34, 23, -1)]   # 原稿の文字の大きさの候補 17〜12 pt
NAVY = "#1f3864"                   # スライドの題名の色

FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
FONT_FILES = ["segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf",
              "meiryo.ttc", "meiryob.ttc", "consola.ttf"]
CSS_FONTS = """
@font-face {font-family: lat; src: url(segoeui.ttf);}
@font-face {font-family: lat; src: url(segoeuib.ttf); font-weight: bold;}
@font-face {font-family: lat; src: url(segoeuii.ttf); font-style: italic;}
@font-face {font-family: lat; src: url(segoeuiz.ttf); font-weight: bold; font-style: italic;}
@font-face {font-family: jp; src: url(meiryo.ttc);}
@font-face {font-family: jp; src: url(meiryob.ttc); font-weight: bold;}
@font-face {font-family: mono; src: url(consola.ttf);}
"""
CSS_COMMON = CSS_FONTS + """
body {font-family: lat; color: #1a1a1a; margin: 0;}
.jp {font-family: jp;}
code {font-family: mono;}
sub {font-size: 0.7em;}
"""
CSS_BODY = CSS_COMMON + """
body {font-size: %(fs)spx; line-height: 1.5;}
p {margin: 0 0 0.6em 0;}
ul {margin: 0 0 0.6em 0; padding-left: 1.2em;}
li {margin: 0 0 0.2em 0;}
.cue {color: #8c8c8c; font-size: 0.88em;}
.none {color: #9a9a9a;}
.chk {color: #b03a2e; font-size: 0.8em; margin-top: 0.2em;}
table {border-collapse: collapse; margin: 0 0 0.6em 0;}
th, td {border: 0.5px solid #b8b8b8; padding: 2px 5px; text-align: left;}
"""
CSS_HEAD_LEFT = CSS_COMMON + """
body {font-size: 12.5px; line-height: 1.3; font-weight: bold; color: #222;}
.num {color: %s; font-size: 16px;}
.bk {color: #8a8a8a;}
""" % NAVY
CSS_HEAD_RIGHT = CSS_COMMON + """
body {text-align: right; color: #444;}
.sec {font-size: 11px; line-height: 1.35;}
.cum {font-size: 13px; line-height: 1.35; font-weight: bold; color: #222;}
"""
CSS_COVER = CSS_COMMON + """
body {font-size: 12.5px; line-height: 1.5;}
h1 {font-size: 18px; color: %s; margin: 0 0 0.8em 0; line-height: 1.35;}
h2, h3, .cap {font-size: 13px; font-weight: bold; margin: 1em 0 0.4em 0;}
p {margin: 0 0 0.5em 0;}
ul {margin: 0 0 0.5em 0; padding-left: 1.2em;}
table {border-collapse: collapse; margin: 0 0 0.4em 0;}
th, td {border: 0.5px solid #b8b8b8; padding: 3px 6px; text-align: left;}
th {background-color: #eef1f6;}
.cue {color: #8c8c8c;}
code {font-size: 0.9em;}
""" % NAVY
CSS_COVER_FOOT = CSS_COMMON + """
body {font-size: 8px; line-height: 1.45; color: #8a8a8a;}
"""

# ---------------------------------------------------------------- 原稿の MD を読む
RE_SLIDE = re.compile(r"^##\s+(\d+)\.\s*(.*?)\s*$")
RE_TIME = re.compile(r"^(?P<title>.*?)\s*[（(]\s*約?\s*(?P<sec>\d+)\s*秒\s*[・,，、]\s*累計\s*(?P<cum>\d+:\d{2})\s*[）)]$")
RE_CHECKPOINT = re.compile(r"^(\d+)\s*枚目\s*[：:]?\s*(.*)$")


def parse_script(md_text):
    """原稿の MD を，表紙の行・スライドごとの情報・区切りに分ける。"""
    preamble, slides, cur = [], {}, None
    for line in md_text.splitlines():
        m = RE_SLIDE.match(line)
        if m:
            n = int(m.group(1))
            t = RE_TIME.match(m.group(2))
            if n in slides:
                print(f"警告: スライド {n} の見出しが 2 つあります（後の見出しの原稿を続けて組みます）", file=sys.stderr)
                cur = slides[n]
                cur["lines"].append("")
            else:
                slides[n] = cur = {"n": n, "title": t.group("title") if t else m.group(2),
                                   "sec": t.group("sec") if t else None,
                                   "cum": t.group("cum") if t else None, "lines": []}
            continue
        (preamble if cur is None else cur["lines"]).append(line)

    checkpoints = {}
    for line in preamble:
        s = line.strip()
        if not s.startswith("|") or re.fullmatch(r"\|[\s:|-]+\|", s):
            continue
        row = [c.strip() for c in s.strip("|").split("|")]
        m = RE_CHECKPOINT.match(row[0])
        if m and len(row) >= 2:
            checkpoints[int(m.group(1))] = (m.group(2).strip(), row[1])
    return preamble, slides, checkpoints


# ---------------------------------------------------------------- MD → HTML（原稿で使う書き方だけ）
_lat_font = None
_lat_cache = {}


def has_lat(ch):
    """欧文フォントに字形があるか（ない字は和文フォントで組む）。"""
    global _lat_font
    if ch not in _lat_cache:
        if _lat_font is None:
            import fitz
            _lat_font = fitz.Font(fontfile=os.path.join(FONT_DIR, FONT_FILES[0]))
        _lat_cache[ch] = ch.isspace() or bool(_lat_font.has_glyph(ord(ch)))
    return _lat_cache[ch]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text_html(s):
    """地の文。欧文フォントにない字（日本語など）の並びを和文フォントの span で包む。"""
    out, run, run_jp = [], "", None
    for ch in s:
        jp = run_jp if (ch.isspace() and run_jp is not None) else not has_lat(ch)   # 空白は前の並びに付ける
        if run and jp != run_jp:
            out.append(f'<span class="jp">{esc(run)}</span>' if run_jp else esc(run))
            run = ""
        run += ch
        run_jp = jp
    if run:
        out.append(f'<span class="jp">{esc(run)}</span>' if run_jp else esc(run))
    return "".join(out)


def math_html(s):
    """$S_p$ のような添字つきの記号。"""
    m = re.match(r"^([A-Za-z]+)_\{?([A-Za-z0-9]+)\}?$", s.strip())
    if m:
        return f"<i>{esc(m.group(1))}</i><sub>{esc(m.group(2))}</sub>"
    return f"<i>{text_html(s)}</i>"


RE_INLINE = re.compile(r"(`[^`]+`|\*\*.+?\*\*|\$[^$\s][^$]*\$|〔[^〕]*〕)")
RE_KEEP = re.compile(r"\b([A-Z]) ([a-z])\b")     # 「S p」（添字を空白で書いた記号）は行をまたいで割らない


def inline_html(s):
    out = []
    for part in RE_INLINE.split(s):
        if not part:
            continue
        if len(part) >= 2 and part[0] == "`" and part[-1] == "`":
            out.append(f"<code>{text_html(part[1:-1])}</code>")
        elif len(part) >= 4 and part.startswith("**") and part.endswith("**"):
            out.append(f"<b>{inline_html(part[2:-2])}</b>")
        elif len(part) >= 2 and part[0] == "$" and part[-1] == "$":
            out.append(math_html(part[1:-1]))
        elif part[0] == "〔" and part[-1] == "〕":
            out.append(f'<span class="cue">{text_html(part)}</span>')
        else:
            out.append(text_html(RE_KEEP.sub("\\1\u00a0\\2", part)))
    return "".join(out)


def join_lines(lines):
    """段落の中の改行をつなぐ（日本語どうしの間には空白を入れない）。"""
    s = ""
    for ln in lines:
        ln = ln.strip()
        if s and ln and (has_lat(s[-1]) or has_lat(ln[0])):
            s += " "
        s += ln
    return s


def blocks_html(lines):
    """段落・表・箇条書き・見出しを HTML にする。区切り線（---）は組まない。"""
    out, para, i = [], [], 0

    def flush():
        if para:
            text = join_lines(para)
            if re.fullmatch(r"\*\*[^*]+\*\*", text):
                out.append(f'<p class="cap">{inline_html(text[2:-2])}</p>')
            else:
                out.append(f"<p>{inline_html(text)}</p>")
            para.clear()

    while i < len(lines):
        s = lines[i].strip()
        if not s or re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", s):
            flush()
            i += 1
        elif s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            out.append(table_html(rows))
        elif re.match(r"^[-*+]\s+", s):
            flush()
            items = []
            while i < len(lines) and re.match(r"^\s*[-*+]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*+]\s+", "", lines[i]))
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline_html(x)}</li>" for x in items) + "</ul>")
        elif s.startswith("#"):
            flush()
            level = min(len(s) - len(s.lstrip("#")), 3)
            out.append(f"<h{level}>{inline_html(s.lstrip('#').strip())}</h{level}>")
            i += 1
        else:
            para.append(s)
            i += 1
    flush()
    return "\n".join(out)


def table_html(rows):
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[1:]
    if body and all(re.fullmatch(r":?-{2,}:?", c) for c in body[0]):
        body = body[1:]
    html = ["<table>", "<tr>" + "".join(f"<th>{inline_html(c)}</th>" for c in head) + "</tr>"]
    for r in body:
        html.append("<tr>" + "".join(f"<td>{inline_html(c)}</td>" for c in r) + "</tr>")
    html.append("</table>")
    return "".join(html)


def slide_body_html(info, checkpoint):
    parts = []
    if info and any(ln.strip() for ln in info["lines"]):
        parts.append(blocks_html(info["lines"]))
    else:
        parts.append(f'<p class="none">{text_html("（このスライドの原稿はありません）")}</p>')
    if checkpoint:
        label, cum = checkpoint
        parts.append(f'<p class="chk">{text_html("◆ 区切り：" + label + "（累計の目安 " + cum + "）")}</p>')
    return "\n".join(parts)


# ---------------------------------------------------------------- フォント（使う字だけに絞る）
def font_archive(fitz, texts):
    """FONT_FILES を texts に出てくる字だけに絞り，メモリ上の Archive にまとめる。"""
    import io
    import logging
    from fontTools import subset
    from fontTools.ttLib import TTFont

    logging.getLogger("fontTools").setLevel(logging.ERROR)
    chars = set("".join(texts)) | {chr(c) for c in range(0x20, 0x7F)} | {" "}
    unicodes = sorted(ord(c) for c in chars if not c.isspace() or c in "  ")
    arch = fitz.Archive()
    for name in FONT_FILES:
        font = TTFont(os.path.join(FONT_DIR, name), fontNumber=0, lazy=True)
        opts = subset.Options()
        opts.layout_features = ["*"]
        opts.name_IDs = ["*"]
        opts.notdef_outline = True
        opts.hinting = False
        sub = subset.Subsetter(opts)
        sub.populate(unicodes=unicodes)
        sub.subset(font)
        buf = io.BytesIO()
        font.save(buf)
        arch.add(buf.getvalue(), name)
    return arch


# ---------------------------------------------------------------- 組版
def parse_range(spec, n_pages):
    nums = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            nums.extend(range(int(a) if a.strip() else 1, (int(b) if b.strip() else n_pages) + 1))
        elif part:
            nums.append(int(part))
    bad = [n for n in nums if not 1 <= n <= n_pages]
    if bad:
        raise SystemExit(f"スライドの PDF は {n_pages} ページです（範囲外: {bad}）")
    return nums


def parse_backup(spec, nums, n_pages):
    spec = (spec or "").strip().lower()
    if spec in ("", "none", "no", "0"):
        return []
    if spec == "rest":
        return list(range(max(nums) + 1, n_pages + 1))
    return [n for n in parse_range(spec, n_pages) if n not in nums]


def build(slides_pdf, script_md, out_pdf, pages_spec, backup_spec=DEFAULT_BACKUP, font_size=None):
    import fitz

    with open(script_md, encoding="utf-8") as f:
        md_text = f.read()
    preamble, scripts, checkpoints = parse_script(md_text)
    src = fitz.open(slides_pdf)
    nums = parse_range(pages_spec, src.page_count)
    backup = parse_backup(backup_spec, nums, src.page_count)
    for n in sorted(set(scripts) - set(nums)):
        print(f"警告: 原稿にスライド {n} がありますが，本編の範囲（{pages_spec}）の外です", file=sys.stderr)

    # 組む HTML を先に全部作る（使う字だけのフォントを作るため）
    cover_title = next((ln[2:].strip() for ln in preamble if ln.startswith("# ")), os.path.basename(script_md))
    cover_html = (f"<h1>{inline_html(cover_title)}<br/>{text_html('（練習用）')}</h1>"
                  + blocks_html([ln for ln in preamble if not ln.startswith("# ")]))
    stamp = lambda p: time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))  # noqa: E731
    foot = [f"作成 {time.strftime('%Y-%m-%d %H:%M')}（make_practice_pdf.py）",
            f"スライド {os.path.basename(slides_pdf)}（{stamp(slides_pdf)} 更新）",
            f"原稿 {os.path.basename(script_md)}（{stamp(script_md)} 更新）"]
    if backup:
        foot.insert(1, f"本編 {len(nums)} 枚の後に予備スライド {backup[0]}〜{backup[-1]} 枚目（原稿なし）")
    foot_html = "<br/>".join(text_html(s) for s in foot)
    plan = []
    for n in nums + backup:
        is_backup = n in backup
        info = None if is_backup else scripts.get(n)
        # 原稿のないスライドは，スライドの最初の行を題名にする
        title = info["title"] if info else (src[n - 1].get_text().strip().splitlines() or [""])[0].strip()
        num_cls = "num bk" if is_backup else "num"
        left = f'<span class="{num_cls}">{n}</span>' + (f"&#160;&#160;{text_html(title)}" if title else "")
        right = ""
        if is_backup:
            right = f'<div class="sec">{text_html("予備")}</div>'
        if info and info["sec"]:
            right += f'<div class="sec">{text_html("約 " + info["sec"] + " 秒")}</div>'
        if info and info["cum"]:
            right += f'<div class="cum">{text_html("累計 " + info["cum"])}</div>'
        body = (f'<p class="none">{text_html("（予備スライド：原稿なし）")}</p>' if is_backup
                else slide_body_html(info, checkpoints.get(n)))
        plan.append(dict(n=n, title=title, left=left, right=right, body=body, backup=is_backup))
    archive = font_archive(fitz, [cover_html, foot_html] + [p[k] for p in plan for k in ("left", "right", "body")])

    doc = fitz.open()
    text_w = PAGE_W - 2 * MARGIN_X

    # 表紙（収まらなければ縮める）
    cover = doc.new_page(width=PAGE_W, height=PAGE_H)
    foot_rect = fitz.Rect(MARGIN_X, PAGE_H - MARGIN_BOTTOM - 40, PAGE_W - MARGIN_X, PAGE_H - MARGIN_BOTTOM)
    spare, _ = cover.insert_htmlbox(foot_rect, foot_html, css=CSS_COVER_FOOT, archive=archive)
    cover_rect = fitz.Rect(MARGIN_X, 32, PAGE_W - MARGIN_X, foot_rect.y0 - 12)
    spare, scale = cover.insert_htmlbox(cover_rect, cover_html, css=CSS_COVER, archive=archive, scale_low=0.4)
    notes = [] if spare >= 0 else ["表紙が収まりません"]
    if 0 <= spare and scale < 0.999:
        notes.append(f"表紙は {scale:.0%} に縮小")
    toc = [[1, "表紙", 1]]

    # スライドと見出し
    for p in plan:
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        sp = src[p["n"] - 1].rect
        slide_h = PAGE_W * sp.height / sp.width
        page.show_pdf_page(fitz.Rect(0, 0, PAGE_W, slide_h), src, p["n"] - 1)
        page.draw_line((0, slide_h), (PAGE_W, slide_h), color=(0.78, 0.78, 0.78), width=0.6)
        y = slide_h + 9
        box_l = fitz.Rect(MARGIN_X, y, PAGE_W - MARGIN_X - TIME_BOX_W - 8, y + 100)
        box_r = fitz.Rect(PAGE_W - MARGIN_X - TIME_BOX_W, y, PAGE_W - MARGIN_X, y + 100)
        used = box_l.height - page.insert_htmlbox(box_l, p["left"], css=CSS_HEAD_LEFT, archive=archive)[0]
        if p["right"]:
            used = max(used, box_r.height - page.insert_htmlbox(box_r, p["right"], css=CSS_HEAD_RIGHT, archive=archive)[0])
        rule_y = y + used + 5
        page.draw_line((MARGIN_X, rule_y), (PAGE_W - MARGIN_X, rule_y), color=(0.75, 0.75, 0.75), width=0.6)
        p["pno"] = page.number
        p["rect"] = fitz.Rect(MARGIN_X, rule_y + 9, PAGE_W - MARGIN_X, PAGE_H - MARGIN_BOTTOM)
        if p["backup"] and p["n"] == backup[0]:
            toc.append([1, f"予備（{backup[0]}〜{backup[-1]}）", doc.page_count])
        toc.append([2 if p["backup"] else 1, f"{p['n']}. {p['title']}".strip(), doc.page_count])

    # 原稿の文字の大きさ：全ページに収まる最も大きい値（長いページから調べる）
    fs = font_size
    if not fs:
        scratch = fitz.open()
        spage = scratch.new_page(width=PAGE_W, height=PAGE_H)
        order = sorted(plan, key=lambda q: -len(q["body"]))
        fs = FONT_SIZES[-1]
        for cand in FONT_SIZES:
            css = CSS_BODY % {"fs": cand}
            if all(spage.insert_htmlbox(q["rect"], q["body"], css=css, archive=archive, scale_low=1)[0] >= 0
                   for q in order):
                fs = cand
                break
        scratch.close()

    # 原稿（それでも収まらないページだけ縮める）
    css_body = CSS_BODY % {"fs": fs}
    for p in plan:
        spare, scale = doc[p["pno"]].insert_htmlbox(p["rect"], p["body"], css=css_body, archive=archive, scale_low=0.4)
        if spare < 0:
            notes.append(f"スライド {p['n']} の原稿が収まりません")
        elif scale < 0.999:
            notes.append(f"スライド {p['n']} の原稿は {scale:.0%} に縮小")

    doc.set_toc(toc)
    doc.set_metadata({"title": f"{cover_title}（練習用）", "creator": "make_practice_pdf.py"})
    # ページラベル：表紙は「表紙」，以降はスライド番号（番号が連続しているときだけ）
    all_nums = nums + backup
    labels = f"0<</P{fitz.get_pdf_str('表紙')}>>"
    if all_nums == list(range(all_nums[0], all_nums[0] + len(all_nums))):
        labels += f"1<</S/D/St {all_nums[0]}>>"
    doc.xref_set_key(doc.pdf_catalog(), "PageLabels", f"<</Nums[{labels}]>>")

    tmp = f"{out_pdf}.tmp{os.getpid()}"
    try:
        doc.save(tmp, garbage=4, deflate=True)
        doc.close()
        src.close()
        os.replace(tmp, out_pdf)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    pages = f"{len(all_nums) + 1} ページ（表紙＋本編 {len(nums)}" + (f"＋予備 {len(backup)}）" if backup else "）")
    return f"{os.path.basename(out_pdf)}：{pages}，原稿 {fs:g} pt" + (
        "（" + "，".join(notes) + "）" if notes else "")


def is_stale(out_pdf, inputs):
    if not os.path.exists(out_pdf):
        return True
    t_out = os.path.getmtime(out_pdf)
    return any(os.path.getmtime(p) > t_out for p in inputs)


# ---------------------------------------------------------------- 自動で作り直す（--if-stale・--hook）
QUIET_SECONDS = 8      # 入力がこの秒数変わらなくなってから作る（続けて直している間に何度も作らない。--hook のみ）
WAIT_LIMIT = 120       # 落ち着くのを待つ上限（秒）。過ぎたら待たずに作る
RETRY_AFTER = 600      # 同じ入力で失敗したら，入力が変わるかこの秒数がたつまで作り直さない


def side_file(out_pdf, suffix):
    return os.path.join(os.path.dirname(out_pdf), "." + os.path.basename(out_pdf) + suffix)


def take_lock(out_pdf, max_age=180):
    """同じ出力を作っている別のプロセスがあれば None（フックが続けて走ったときに重ねて作らない）。"""
    lock = side_file(out_pdf, ".lock")
    try:
        if time.time() - os.path.getmtime(lock) > max_age:   # 落ちたプロセスの残り
            os.remove(lock)
    except OSError:
        pass
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return lock
    except OSError:
        return None


def output_locked(path):
    """ほかのアプリ（Acrobat など）が開いていて出力を置き換えられないか。Windows でだけ調べる。"""
    if os.name != "nt" or not os.path.exists(path):
        return False
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    DELETE, SHARE_ALL, OPEN_EXISTING = 0x00010000, 0x7, 3      # 置き換えに要る削除の権限で開けるか
    h = k32.CreateFileW(path, DELETE, SHARE_ALL, None, OPEN_EXISTING, 0, None)
    if h is None or h == ctypes.c_void_p(-1).value:
        return True
    k32.CloseHandle(h)
    return False


def read_state(out_pdf):
    """前回作れなかったときの記録（作れたら消す）。"""
    try:
        with open(side_file(out_pdf, ".failed"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_state(out_pdf, kind, key, message):
    with open(side_file(out_pdf, ".failed"), "w", encoding="utf-8") as f:
        json.dump({"kind": kind, "key": key, "time": time.time(), "message": message}, f, ensure_ascii=False)


def clear_state(out_pdf):
    try:
        os.remove(side_file(out_pdf, ".failed"))
    except OSError:
        pass


def wait_quiet(inputs, deadline):
    """入力が QUIET_SECONDS 秒変わらなくなるまで待つ（deadline を過ぎたら待たない）。"""
    while True:
        age = time.time() - max(os.path.getmtime(p) for p in inputs)
        left = deadline - time.time()
        if age >= QUIET_SECONDS or left <= 0:
            return
        time.sleep(min(QUIET_SECONDS - age, left) + 0.1)


def run_auto(args, slides, script, out, inputs):
    """入力（とこのスクリプト）が出力より新しいときだけ作り直す。
    出力がほかのアプリに開かれているときと，同じ入力で失敗したばかりのときは作らない。知らせは 1 回だけ出す。"""
    def notify(text):
        print(json.dumps({"systemMessage": text}) if args.hook else text)

    try:
        if not (os.path.exists(slides) and os.path.exists(script)) or not is_stale(out, inputs):
            return
    except OSError:
        return
    lock = take_lock(out)
    if lock is None:                 # 別のプロセスが作っている（作り終えたら入力の変化を確かめ直す）
        return
    try:
        self_mtime = os.path.getmtime(inputs[-1])
        deadline = time.time() + WAIT_LIMIT
        msg = None
        for _ in range(3):           # 作っている間に入力が書き換わったら作り直す
            if args.hook:
                wait_quiet(inputs, deadline)
            if os.path.getmtime(inputs[-1]) != self_mtime:
                return               # このスクリプトが書き換わった：新しい版での作り直しは次の呼び出しに任せる
            key = [os.path.getmtime(p) for p in inputs]
            state = read_state(out)
            same = state is not None and state.get("key") == key
            if output_locked(out):
                if not (same and state.get("kind") == "locked"):
                    write_state(out, "locked", key, "")
                    notify("練習用 PDF をほかのアプリが開いているため，作り直しを待っています"
                           "（閉じたあとの次の操作で作り直します）")
                return
            if same and state.get("kind") == "error" and time.time() - state.get("time", 0) < RETRY_AFTER:
                return               # 同じ入力で失敗したばかり
            try:
                msg = build(slides, script, out, args.pages, args.backup, args.font_size)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                text = f"{type(e).__name__}: {e}"
                if not (same and state.get("kind") == "error"):
                    notify(f"練習用 PDF を作り直せませんでした（入力が変わるまで作り直しません）：{text}")
                write_state(out, "error", key, text)
                return
            clear_state(out)
            if [os.path.getmtime(p) for p in inputs] == key:
                break
        notify(f"練習用 PDF を作り直しました（{msg}）")
    except OSError:
        return                       # 入力が途中で消えたなど：次の呼び出しに任せる
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(description="発表練習用の PDF（スライド＋読み上げ原稿）を作る")
    ap.add_argument("--slides", default=DEFAULT_SLIDES, help="スライドの PDF")
    ap.add_argument("--script", default=DEFAULT_SCRIPT, help="読み上げ原稿の MD")
    ap.add_argument("--out", default=None, help="出力（既定：スライドの PDF の名前＋_practice.pdf）")
    ap.add_argument("--pages", default=DEFAULT_PAGES, help="本編のスライドの範囲（例 1-25，1-10,12）")
    ap.add_argument("--backup", default=DEFAULT_BACKUP,
                    help="予備スライドの範囲（rest＝本編より後ろの全部（既定），none＝入れない，例 26-36）")
    ap.add_argument("--font-size", type=float, default=None, help="原稿の文字の大きさ（pt）。既定は自動")
    ap.add_argument("--if-stale", action="store_true", help="入力が出力より新しいときだけ作り直す")
    ap.add_argument("--hook", action="store_true", help="Claude Code のフック用（--if-stale を含む）")
    args = ap.parse_args()

    slides = os.path.abspath(args.slides)
    script = os.path.abspath(args.script)
    out = os.path.abspath(args.out) if args.out else os.path.splitext(slides)[0] + "_practice.pdf"
    inputs = [slides, script, os.path.abspath(__file__)]

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")      # 端末の文字コードにない字で落ちない

    if args.hook or args.if_stale:
        run_auto(args, slides, script, out, inputs)
        return 0                    # フックでは失敗しても 0（知らせは systemMessage で出す）
    if output_locked(out):
        print(f"{os.path.basename(out)} をほかのアプリが開いているので置き換えられません。閉じてからもう一度実行してください。",
              file=sys.stderr)
        return 1
    print(build(slides, script, out, args.pages, args.backup, args.font_size))
    clear_state(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
