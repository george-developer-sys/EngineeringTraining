"""D8 导出流水线：生成长文档 → 注入溯源 → 导出 Word，并回读校验。

方案表2-4 第 8 天的三项要求在这里落地：
① python-docx 转 Word；② 来源自动标注，区分本地教材与网络检索；③ 统一标题层级与参考文献样式。
"""

import json
import re
from pathlib import Path

from docx import Document

from engineeringtraining.config import OUTPUT_DIR
from engineeringtraining.docgen.generate import generate_lecture
from engineeringtraining.export.md2docx import add_references, md_to_docx

REF_HEADING = re.compile(r"^##\s*参考来源\s*$", re.M)


def split_references(md: str) -> tuple[str, str]:
    """把正文与文末参考来源拆开。

    generate_lecture 已经把参考来源写进 Markdown（便于直接看 .md），
    导出 Word 时要摘出来交给 add_references 走悬挂缩进，否则会当普通段落渲染。
    """
    m = REF_HEADING.search(md)
    if not m:
        return md, ""
    return md[: m.start()].rstrip(), md[m.end():].strip()


def verify(docx_path: Path, expect_headings: int) -> dict:
    doc = Document(str(docx_path))
    heads = [p for p in doc.paragraphs if p.style.name.startswith("Heading")]
    body = [p for p in doc.paragraphs if p.text.strip()]
    leaked = [p.text[:40] for p in body if re.match(r"^#{1,6}\s", p.text.strip())]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", "\n".join(p.text for p in body))}
    ref_lines = [p.text for p in body if p.text.strip().startswith("[")]
    numbered = {int(m.group(1)) for t in ref_lines if (m := re.match(r"^\[(\d+)\]", t.strip()))}
    return {
        "headings": len(heads),
        "expect_headings": expect_headings,
        "paragraphs": len(body),
        "tables": len(doc.tables),
        "leaked_heading_marks": leaked,
        "cited_ids": sorted(cited),
        "reference_ids": sorted(numbered),
        "dangling_citations": sorted(cited - numbered),
        "uncited_references": sorted(numbered - cited),
    }


def export(topic: str, k: int = 8) -> dict:
    result = generate_lecture(topic, k=k, save=True)
    md = result["markdown"]
    body, refs = split_references(md)

    safe = re.sub(r'[\\/:*?"<>|]', "_", topic)[:40]
    docx_path = OUTPUT_DIR / f"{safe}_讲义.docx"
    doc = md_to_docx(body, docx_path)
    if refs:
        add_references(doc, refs)
        doc.save(str(docx_path))

    checks = verify(docx_path, expect_headings=2 + len(result["outline"]["chapters"]) * 4)
    report = {
        "topic": topic,
        "md": str(OUTPUT_DIR / f"{safe}_讲义.md"),
        "docx": str(docx_path),
        "sources": len(result["sources"]),
        "checks": checks,
    }
    (OUTPUT_DIR / f"{safe}_导出校验.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    for t in ["Milvus 单机版的部署与架构", "Docker 数据卷与持久化"]:
        print("=" * 72)
        r = export(t)
        print(f"  Word: {Path(r['docx']).name}（来源 {r['sources']} 条）")
        for k, v in r["checks"].items():
            print(f"    {k:20s} {v}")
