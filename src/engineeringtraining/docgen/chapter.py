"""逐章填充：每章独立检索、独立生成，来源编号走全局注册表。

"大纲 → 逐章填充"是长文档结构失控的唯一可靠解法：一次性生成 5000 字讲义时，
模型会在后半段丢标题层级、漏小节、甚至把大纲当成正文复述。
"""

from engineeringtraining.config import get_llm
from engineeringtraining.rag.store import dedupe
from engineeringtraining.skills.runner import strip_fence

SUBSECTIONS = ("### 知识讲解", "### 典型案例", "### 本节小结")

PROMPT = """撰写《{title}》第 {no} 章「{chapter}」正文。

教学目标：{goal}
必须覆盖的知识点：{points}
上一章结尾摘要（仅用于衔接，不要复述）：{prev}

【教材资料】
{context}

硬性要求：
1. 只输出 Markdown 正文片段。不要输出代码围栏包裹整篇，不要输出"好的""以下是"之类的元信息。
2. 本章必须以 `## {no}. {chapter}` 开头。
3. 必须依次包含 `### 知识讲解`、`### 典型案例`、`### 本节小结` 三个小节，一个小节都不能少。
4. 每个事实句末标注来源编号，如 [1]、[2]，编号与上面【教材资料】里的编号一致。
5. 资料未覆盖的内容一律不写；确实需要但资料没有的，写"（教材未涉及）"。
6. 篇幅 400–600 字。
"""


def fill_chapter(title: str, ch: dict, prev_summary: str, retriever, registry, k: int = 6) -> tuple[str, list[str]]:
    query = " ".join([ch["title"], *ch.get("points", [])])
    hits = dedupe(retriever.invoke(query), max_chars=4500)

    # 先登记再渲染：render_context 的编号必须与 registry 的编号一致
    labels = [registry.register(h) for h in hits]
    context = "\n\n".join(f"[{n}] ({h.metadata['source']})\n{h.page_content}" for n, h in zip(labels, hits)) or "（无检索结果）"

    raw = get_llm(temperature=0.3).invoke(
        PROMPT.format(
            title=title,
            no=ch["no"],
            chapter=ch["title"],
            goal=ch.get("goal", ""),
            points="、".join(ch.get("points", [])),
            prev=prev_summary or "无",
            context=context,
        )
    ).content

    md = strip_fence(raw)
    missing = [s for s in SUBSECTIONS if s not in md]
    return md, missing
