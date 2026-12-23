"""Markdown 输出稳定性测试：同一主题连跑 N 次，比较结构是否一致。

方案 D7 要求"约束输出为标准 Markdown"并评估"输出稳定性"。一次性生成长文档常见的
不稳定表现有四种：整篇被 ``` 包裹、标题层级跳变、缺小节、开头带寒暄。
本脚本来量化它们，而不是肉眼看一遍就说"挺稳定的"。

实验用本地等价检索索引（rag.local，分数与 Milvus 实测逐位一致），
并在生成前一次性把所需嵌入打完——否则每次检索与每次生成交替命中两个不同 API 主机，
每跳都要重付约 42 秒的 IPv6 回落开销，实验会跑到超时。生产链路仍然走 Milvus。
"""

import json
import re
import statistics
import time

from engineeringtraining.config import DOCS_DIR, OUTPUT_DIR, get_llm
from engineeringtraining.docgen.chapter import fill_chapter
from engineeringtraining.docgen.generate import validate_markdown
from engineeringtraining.docgen.outline import make_outline
from engineeringtraining.docgen.template import CHAPTER_SUBSECTIONS
from engineeringtraining.export.citation import SourceRegistry
from engineeringtraining.rag.local import LocalRetriever
from engineeringtraining.rag.rag_chain import render_context
from engineeringtraining.rag.store import dedupe

TOPICS = ["Milvus 单机版的部署与架构", "Docker 数据卷与持久化"]
RUNS = 3


def head_shape(md: str) -> tuple:
    return tuple(len(m.group(1)) for m in re.finditer(r"^(#{1,6})\s", md, re.M))


def one_run(topic: str, outline, chapters, retriever) -> dict:
    """复用同一份大纲，只重复"逐章填充"，以隔离生成随机性（大纲抖动另算）。"""
    registry = SourceRegistry()
    parts = [f"# {outline.title}", "## 引言"]
    parts.append(
        get_llm().invoke(
            f"为《{outline.title}》写 150 字教学引言，说明本主题在课程链路中的位置。只输出正文。"
        ).content.strip()
    )
    report, prev = [], ""
    for ch in chapters:
        md, missing = fill_chapter(outline.title, ch, prev, retriever, registry)
        report.append({"no": ch["no"], "title": ch["title"], "chars": len(md), "missing": missing})
        parts.append(md)
        prev = md[-200:]
    parts += ["## 参考来源", registry.render()]
    doc = "\n\n".join(parts)
    return {
        "checks": validate_markdown(doc),
        "shape": head_shape(doc),
        "chapter_report": report,
        "sources": registry.to_dict(),
        "markdown": doc,
    }


def compare(runs: list[dict]) -> dict:
    shapes = [r["shape"] for r in runs]
    lengths = [r["checks"]["chars"] for r in runs]
    sub_shapes = [tuple(c["missing"] for c in r["chapter_report"]) for r in runs]
    return {
        "heading_shape_identical": len(set(shapes)) == 1,
        "shapes": shapes,
        "level_jumps": [r["checks"]["level_jumps"] for r in runs],
        "stray_fence_runs": sum(1 for r in runs if r["checks"]["stray_fence_lines"]),
        "missing_subsection_runs": sum(1 for r in runs if any(c["missing"] for c in r["chapter_report"])),
        "missing_detail": [c for c in sub_shapes if any(c)],
        "chars_min": min(lengths),
        "chars_max": max(lengths),
        "chars_spread_pct": round((max(lengths) - min(lengths)) / statistics.mean(lengths) * 100),
        "source_counts": [len(r["sources"]) for r in runs],
        "dangling_runs": sum(1 for r in runs
                             if set(r["checks"]["citation_ids"]) - set(range(1, len(r["sources"]) + 1))),
    }


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    retriever = LocalRetriever(k=6)

    # 阶段 0：把大纲与各章检索词一次性嵌入打完（只碰嵌入主机）
    plans = {}
    for topic in TOPICS:
        seed = dedupe(retriever.invoke(topic), max_chars=4000)
        outline = make_outline(topic, render_context(seed))
        chapters = [c.model_dump() for c in outline.chapters]
        plans[topic] = (outline, chapters)
        queries = [topic] + [" ".join([c["title"], *c.get("points", [])]) for c in chapters]
        print(f"\n预热 {topic}：{len(queries)} 条检索词")
        retriever.batch_warm(queries)

    all_out = {}
    for topic, (outline, chapters) in plans.items():
        runs = []
        for i in range(RUNS):
            r = one_run(topic, outline, chapters, retriever)
            runs.append(r)
            print(f"  {topic} 第{i + 1}次：{r['checks']['chars']} 字，"
                  f"缺小节轮内={sum(1 for c in r['chapter_report'] if c['missing'])}", flush=True)
            (OUTPUT_DIR / f"{re.sub(r'[\\\\/:*?\"<>|]', '_', topic)[:30]}_稳定性第{i + 1}次.md").write_text(
                r["markdown"], encoding="utf-8")
        cmp = compare(runs)
        all_out[topic] = cmp
        print(f"  → 层级一致={cmp['heading_shape_identical']} 字数波动={cmp['chars_spread_pct']}% "
              f"缺小节={cmp['missing_subsection_runs']}/{RUNS} 悬挂引用={cmp['dangling_runs']}/{RUNS}\n")

    (OUTPUT_DIR / "markdown_stability.json").write_text(
        json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Markdown 输出稳定性测试",
        "",
        f"运行时间：{time.strftime('%Y-%m-%d %H:%M')}　脚本：`python -m engineeringtraining.docgen.stability`",
        f"每个主题固定同一份大纲、连跑 {RUNS} 次逐章填充，比较标题骨架、篇幅、缺段与残留围栏。"
        "固定大纲是为了把\u201c生成随机性\u201d与\u201c规划随机性\u201d分开度量。",
        "",
        "| 主题 | 层级序列一致 | 字数 | 字数波动 | 层级跳变 | 整篇被围栏包裹 | 缺小节的轮次 | 悬挂引用轮次 | 来源条数 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for topic, c in all_out.items():
        jumps = "; ".join(",".join(j) for j in c["level_jumps"] if j) or "无"
        lines.append(
            f"| {topic} | {'✅' if c['heading_shape_identical'] else '❌'} | {c['chars_min']}–{c['chars_max']} | "
            f"{c['chars_spread_pct']}% | {jumps} | {c['stray_fence_runs']}/{RUNS} | "
            f"{c['missing_subsection_runs']}/{RUNS} | {c['dangling_runs']}/{RUNS} | {c['source_counts']} |"
        )
    lines += ["", "## 标题层级序列（逐次）", ""]
    for topic, c in all_out.items():
        lines.append(f"- **{topic}**")
        for n, s in enumerate(c["shapes"], 1):
            lines.append(f"  - 第 {n} 次：`{list(s)}`")
    if any(all_out[t]["missing_detail"] for t in all_out):
        lines += ["", "## 缺小节明细", ""]
        for topic, c in all_out.items():
            for n, m in enumerate(c["missing_detail"], 1):
                if any(m):
                    lines.append(f"- {topic} 第 {n} 次：{m}")
    lines += [
        "",
        "## 判定口径",
        "",
        "- **层级序列一致**是硬指标：三次跑出不同骨架说明结构控制失败。",
        "- 字数波动属正常生成随机性（temperature=0.3），只记录幅度不判失败。",
        "- 缺小节由 `fill_chapter` 返回的 `missing` 上报，必须包含：" + "、".join(f"`{s}`" for s in CHAPTER_SUBSECTIONS) + "。",
        "- 悬挂引用 = 正文出现的 `[n]` 超出实际登记的来源条数，说明编号与注册表脱节。",
        "",
        "## 与生产链路的关系",
        "",
        "本实验用 `rag/local.py` 的本地索引（已验证与 Milvus 的 Top-k 分数逐位一致），"
        "目的是消除反复调用嵌入接口带来的 42 秒/次网络冷启动，**不改变检索结果**。"
        "`docgen.generate.generate_lecture()` 默认仍走 Milvus。",
    ]
    (DOCS_DIR / "markdown_stability.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"稳定性报告 → {DOCS_DIR / 'markdown_stability.md'}")
