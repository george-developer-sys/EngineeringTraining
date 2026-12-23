"""Skill 执行器：把 SKILL.md 的规范与检索到的教材资料一起交给模型。

SKILL.md 里写的"调用向量检索 Top-8"是给评审看的流程说明，模型自己并不能调工具。
实际执行时由本模块先检索、再把资料注入，这才是方案表2-7 说的"通过 Skill 整合 Function Calling"。
"""

import re

from engineeringtraining.config import get_llm
from engineeringtraining.rag.rag_chain import render_context
from engineeringtraining.rag.store import dedupe, get_retriever
from engineeringtraining.skills.registry import load_all

FENCE = re.compile(r"^\s*```(?:markdown|md)?\s*\n(.*)\n```\s*\n?\s*$", re.S)

RUNNER = """你要执行技能【{name}】。下面是该技能的完整规范，严格按前置条件、执行步骤与约束操作。

【技能规范】
{body}

【教材资料】以下是从知识库检索到的内容，是本次输出唯一允许的事实来源：
{context}

【教师请求】{user_input}

再次强调三条硬约束：
1. 资料里没有的内容一律不写，需要但缺失的信息写"（教材未涉及）"。
2. 每个事实句末标注来源编号 [n]，编号与上面【教材资料】的编号一致。
3. 直接输出 Markdown 正文，不要任何前后缀说明，不要用代码围栏包裹整篇。
"""


def strip_fence(text: str) -> str:
    """剥掉模型偶尔把整篇包进 ``` 的情况，以及首尾寒暄行。"""
    t = text.strip()
    m = FENCE.match(t)
    if m:
        t = m.group(1).strip()
    lines = t.splitlines()
    while lines and re.match(r"^\s*(好的|以下是|这是|下面是)", lines[0]):
        lines.pop(0)
    return "\n".join(lines).strip()


def check_structure(markdown: str, required: list[str]) -> list[str]:
    return [s for s in required if s not in markdown]


def run_skill(name: str, user_input: str, k: int = 8, llm=None) -> dict:
    skills = load_all()
    if name not in skills:
        raise KeyError(f"未注册的技能 {name}，可选：{list(skills)}")
    skill = skills[name]

    retriever = get_retriever(k=k)
    hits = dedupe(retriever.invoke(user_input), max_chars=6000)
    raw = llm or get_llm(temperature=0.3)
    out = raw.invoke(
        RUNNER.format(
            name=skill["name"],
            body=skill["body"],
            context=render_context(hits) if hits else "（无检索结果）",
            user_input=user_input,
        )
    ).content

    md = strip_fence(out)
    return {
        "skill": name,
        "markdown": md,
        "hits": hits,
        "missing_sections": check_structure(md, ["参考来源"]) if hits else [],
        "empty_retrieval": not hits,
    }


if __name__ == "__main__":
    from engineeringtraining.skills.router import dispatch

    cases = [
        "按 Milvus 单机版的部署内容生成一份课堂测验",
        "把 Runnable 协议整理成一份讲义",
    ]
    for req in cases:
        r, ask = dispatch(req)
        print("=" * 72)
        print(f"请求：{req}")
        print(f"路由：skill={r.skill} conf={r.confidence} topic={r.topic!r}")
        if ask:
            print(f"需追问：{ask}")
            continue
        res = run_skill(r.skill, req)
        print(f"检索：{len(res['hits'])} 块 | 空检索={res['empty_retrieval']} | 缺段落={res['missing_sections']}")
        print("-" * 72)
        print(res["markdown"][:1200])
        print(f"\n...（全文 {len(res['markdown'])} 字）")
