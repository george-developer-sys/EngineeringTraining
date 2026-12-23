"""Markdown → Word（python-docx）。

不用 markdown→html→docx 的链路：那条路要么依赖 pandoc 外部二进制（部署时机器上没有就崩），
要么 HTML 解析出的样式不可控。这里做行级解析，样式完全由我们控制，标题层级、
中文字体、参考文献悬挂缩进都能精确落地。
"""

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

CN_BODY = "宋体"
CN_HEAD = "黑体"
EN_BODY = "Times New Roman"
HEADING_SIZES = {1: 18, 2: 15, 3: 13, 4: 12}

INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def _font(run, size=12, bold=False, cn=CN_BODY, color=None):
    run.font.name = EN_BODY
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)
    # 只设 run.font.name 对中文无效：Word 用 w:eastAsia 决定中文字形
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)


def add_para(doc, text, size=12, bold=False, style=None, indent=True, cn=CN_BODY, align=None):
    p = doc.add_paragraph(style=style)
    pf = p.paragraph_format
    if indent:
        pf.first_line_indent = Cm(0.74)  # 首行缩进 2 字符
    pf.space_after = Pt(6)
    pf.line_spacing = 1.5
    if align:
        p.alignment = align
    for seg in INLINE.split(text):
        if not seg:
            continue
        b, body = bold, seg
        if seg.startswith("**") and seg.endswith("**") and len(seg) > 4:
            body, b = seg[2:-2], True
        elif seg.startswith("`") and seg.endswith("`") and len(seg) > 2:
            body = seg[1:-1]
        _font(p.add_run(body), size=size, bold=b, cn=cn)
    return p


def _add_code_block(doc, lines):
    p = doc.add_paragraph(style="No Spacing")
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("\n".join(lines))
    _font(run, size=10.5, cn="Consolas")
    # 浅灰底纹，让代码段与正文区分开
    shd = p._p.get_or_add_pPr().makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:fill"): "F2F2F2"})
    p._p.get_or_add_pPr().append(shd)


def _add_table(doc, rows):
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]  # 模型常漏尾列，先补齐再建表
    t = doc.add_table(rows=0, cols=width)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].text = ""
            _font(cells[ci].paragraphs[0].add_run(val), size=10.5, bold=(ri == 0))
    return t


def md_to_docx(md_text: str, out_path: str | Path, doc_title: str = "") -> Document:
    doc = Document()
    for lvl in range(1, 5):
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = EN_BODY
        st.font.color.rgb = RGBColor(0, 0, 0)
        if st.element.rPr is not None:
            st.element.rPr.rFonts.set(qn("w:eastAsia"), CN_HEAD)

    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue

        if ln.startswith("```"):
            buf = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i])
                i += 1
            _add_code_block(doc, buf)
            i += 1
            continue

        # 表格：当前行是 |...| 且下一行是分隔行
        if re.match(r"^\s*\|.*\|\s*$", ln) and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append([re.sub(r"\*\*(.+?)\*\*", r"\1", c) for c in cells])
                i += 1
            if rows:
                _add_table(doc, rows)
            continue

        if m := re.match(r"^(#{1,6})\s+(.*)$", ln):
            level = min(len(m.group(1)), 4)
            h = doc.add_heading("", level=level)
            _font(h.add_run(m.group(2)), size=HEADING_SIZES.get(level, 12), bold=True, cn=CN_HEAD)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
            i += 1
            continue

        if re.match(r"^\s*[-*+]\s+", ln):
            add_para(doc, re.sub(r"^\s*[-*+]\s+", "", ln), style="List Bullet", indent=False)
            i += 1
            continue

        if re.match(r"^\s*\d+[.)]\s+", ln):
            add_para(doc, re.sub(r"^\s*\d+[.)]\s+", "", ln), style="List Number", indent=False)
            i += 1
            continue

        if ln.startswith(">"):
            p = add_para(doc, ln.lstrip("> "), size=11, indent=False)
            p.paragraph_format.left_indent = Cm(0.8)
            i += 1
            continue

        add_para(doc, ln.strip())
        i += 1

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return doc


def add_references(doc: Document, refs_md: str, title="参考来源"):
    """参考文献段落：悬挂缩进是标准样式，正文首行不缩进、续行缩进。

    SourceRegistry.render() 会输出 `### 本地教材` / `### 网络来源` 两个子类标题，
    这里必须识别成小标题，否则井号会原样印进 Word 正文。
    """
    h = doc.add_heading("", level=2)
    _font(h.add_run(title), size=15, bold=True, cn=CN_HEAD)
    for line in refs_md.splitlines():
        t = line.strip()
        if not t:
            continue
        if m := re.match(r"^#{2,4}\s+(.*)$", t):
            sub = doc.add_paragraph()
            sub.paragraph_format.space_before = Pt(6)
            sub.paragraph_format.space_after = Pt(3)
            _font(sub.add_run(m.group(1)), size=12, bold=True, cn=CN_HEAD)
            continue
        p = add_para(doc, re.sub(r"^#{1,4}\s+", "", t), size=10.5, indent=False)
        p.paragraph_format.left_indent = Cm(0.74)
        p.paragraph_format.first_line_indent = Cm(-0.74)


def export_lecture(md_path: Path, out_path: Path) -> Path:
    """整篇导出。若正文末尾已有"## 参考来源"小节，就不重复追加。"""
    return md_to_docx(md_path.read_text(encoding="utf-8"), out_path)


if __name__ == "__main__":
    import sys

    from engineeringtraining.config import OUTPUT_DIR

    targets = [Path(a) for a in sys.argv[1:]] or sorted(OUTPUT_DIR.glob("*_讲义.md"))
    if not targets:
        raise SystemExit("output/ 下没有 *_讲义.md，先跑 python -m engineeringtraining.docgen.generate")
    for md in targets:
        out = md.with_suffix(".docx")
        doc = export_lecture(md, out)
        print(f"  {md.name} → {out.name}（段落 {len(doc.paragraphs)}，表格 {len(doc.tables)}）")
