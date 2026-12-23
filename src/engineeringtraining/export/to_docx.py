"""把 docs 下的 Markdown 交付物转成 DOCX（表3-2 要求 1/2/5/8 号为 DOCX 格式）。"""

import re
import sys
from pathlib import Path

from engineeringtraining.config import DOCS_DIR
from engineeringtraining.export.md2docx import md_to_docx

# 表3-2 明确要求 DOCX 的四份
TO_DOCX = ["技术方案说明.md", "知识库构建说明.md", "切片方案说明.md", "召回测试记录.md", "评测报告.md", "测试报告.md"]


def md_table_rows(lines):
    return sum(1 for l in lines if l.strip().startswith("|"))


def convert(name: str) -> Path | None:
    src = DOCS_DIR / name
    if not src.exists():
        print(f"  跳过（文件不存在）：{name}")
        return None
    md = src.read_text(encoding="utf-8")
    out = src.with_suffix(".docx")
    doc = md_to_docx(md, out)
    # 回读确认标题与表格真的落进 Word
    heads = sum(1 for p in doc.paragraphs if p.style.name.startswith("Heading"))
    print(f"  {name} → {out.name}：段落 {len(doc.paragraphs)}，标题 {heads}，表格 {len(doc.tables)}"
          f"（源文件含表格行 {md_table_rows(md.splitlines())}）")
    return out


if __name__ == "__main__":
    targets = sys.argv[1:] or TO_DOCX
    print(f"转换 docs/ 下的交付物为 DOCX\n")
    made = [convert(t) for t in targets]
    print(f"\n完成 {sum(1 for m in made if m)} / {len(targets)}")
