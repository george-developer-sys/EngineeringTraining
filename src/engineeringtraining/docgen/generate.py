"""讲义生成主流程：大纲 → 逐章填充 → 汇总参考来源。

来源编号在这里统一登记（`export.citation.SourceRegistry`），
所以正文里的 [n] 和文末参考来源一定对得上。
"""

import json
import re

from engineeringtraining.config import OUTPUT_DIR, get_llm
from engineeringtraining.docgen.chapter import SUBSECTIONS, fill_chapter
from engineeringtraining.docgen.outline import make_outline
from engineeringtraining.docgen.template import REQUIRED_SECTIONS
from engineeringtraining.export.citation import SourceRegistry
from engineeringtraining.rag.rag_chain import render_context
from engineeringtraining.rag.store import dedupe, get_retriever

FENCE_BLOCK = re.compile(r"^\s*```(?:markdown|md)?\s*$")


def validate_markdown(md: str) -> dict:
    """结构自检：标题层级、围栏残留、来源编号是否与注册表对得上。"""
    lines = md.splitlines()
    levels = [len(m.group(1)) for m in (re.match(r"^(#{1,6})\s", ln) for ln in lines) if m]
    jumps = [f"{a}→{b}" for a, b in zip(levels, levels[1:]) if b - a > 1]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", md)}
    return {
        "chars": len(md),
        "headings": len(levels),
        "level_jumps": jumps,
        "stray_fence_lines": sum(1 for ln in lines if FENCE_BLOCK.match(ln)),
        "citation_ids": sorted(cited),
    }


def generate_lecture(topic: str, k: int = 8, save: bool = True, retriever=None) -> dict:
    # 传入 retriever 可切换到本地等价索引（实验用），默认走 Milvus
    retriever = retriever or get_retriever(k=k)
    registry = SourceRegistry()

    seed_hits = dedupe(retriever.invoke(topic), max_chars=4000)
    for h in seed_hits:
        registry.register(h)
    outline = make_outline(topic, render_context(seed_hits))
    chapters = [c.model_dump() for c in outline.chapters]
    print(f"大纲：{outline.title}（{len(chapters)} 章）")
    for c in chapters:
        print(f"  第{c['no']}章 {c['title']} — {len(c['points'])} 个要点")

    parts = [f"# {outline.title}"]

    intro = get_llm().invoke(
        f"为《{outline.title}》写 150 字教学引言，说明本主题在课程链路中的位置。只输出正文。"
    ).content
    parts += ["## 引言", intro.strip()]

    report = []
    prev = ""
    for ch in chapters:
        md, missing = fill_chapter(outline.title, ch, prev, retriever, registry)
        report.append({"no": ch["no"], "title": ch["title"], "chars": len(md), "missing": missing})
        print(f"  第{ch['no']}章完成：{len(md)} 字" + (f"  ⚠️ 缺小节 {missing}" if missing else ""))
        parts.append(md)
        prev = md[-200:]

    parts += ["## 参考来源", registry.render()]
    doc = "\n\n".join(parts)

    checks = validate_markdown(doc)
    checks["missing_sections"] = [x for x in REQUIRED_SECTIONS if x not in doc]
    result = {
        "topic": topic,
        "markdown": doc,
        "outline": {"title": outline.title, "chapters": chapters},
        "sources": registry.to_dict(),
        "chapter_report": report,
        "checks": checks,
        "unreferenced_sources": sorted(set(range(1, len(registry.items) + 1)) - set(checks["citation_ids"])),
    }

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r'[\\/:*?"<>|]', "_", topic)[:40]
        (OUTPUT_DIR / f"{safe}_讲义.md").write_text(doc, encoding="utf-8")
        (OUTPUT_DIR / f"{safe}_sources.json").write_text(
            json.dumps({"sources": registry.to_dict(), "chapters": report, "checks": checks},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n已写出 {OUTPUT_DIR / (safe + '_讲义.md')}")
    return result


if __name__ == "__main__":
    for t in ["Milvus 单机版的部署与架构", "Docker 数据卷与持久化"]:
        print("=" * 72)
        r = generate_lecture(t)
        c = r["checks"]
        print(f"\n全文 {c['chars']} 字，标题 {c['headings']} 个，层级跳变 {c['level_jumps'] or '无'}，"
              f"残留围栏行 {c['stray_fence_lines']}")
        print(f"来源 {len(r['sources'])} 条，正文引用 {c['citation_ids']}，"
              f"未被引用 {r['unreferenced_sources'] or '无'}")
