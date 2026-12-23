"""LCEL 自建 RAG 链：带上下文注入与答案约束（D4 起全程使用）。

相比 RetrievalQA，这里能把"资料编号 + 出处"结构固定下来，第 8 天的溯源标注
直接复用同一份 hits，所以不选 legacy 链。
"""

from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from engineeringtraining.config import get_llm
from engineeringtraining.rag.store import dedupe, get_retriever, location

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是教材问答助理。严格遵守：
1. 只依据【资料】回答，资料里没有的内容，回答"教材中未涉及该内容"，禁止推测或编造。
2. 引用时在句末标注来源编号，如 [1][2]。
3. 资料互相冲突时，指出冲突并说明各自出处，不要自行折中。
4. 用要点式回答，不超过 300 字。

【资料】
{context}""",
        ),
        ("human", "{question}"),
    ]
)


def render_context(hits) -> str:
    """把检索结果拼成带编号的上下文。编号顺序即后续溯源编号，不能乱。"""
    if not hits:
        return "（无检索结果）"
    return "\n\n".join(f"[{i + 1}] ({location(h)})\n{h.page_content}" for i, h in enumerate(hits))


@dataclass
class Answer:
    text: str
    hits: list  # 原始 Document 列表，第 8 天据此生成参考来源


def answer(question: str, k: int = 4, score_threshold: float | None = None, llm=None) -> Answer:
    # 必须先 dedupe 再编号：答案里的 [1][2] 对应的是注入顺序，若编号后再去重就会错位
    hits = dedupe(get_retriever(k=k, score_threshold=score_threshold).invoke(question))
    text = (RAG_PROMPT | (llm or get_llm()) | StrOutputParser()).invoke(
        {"context": render_context(hits), "question": question}
    )
    return Answer(text=text, hits=hits)


def build_chain(k: int = 4, score_threshold: float | None = None):
    """保留 LCEL 形式，方便第 6 天作为 Skill 的内部工具被复用。"""

    def assemble(q: dict) -> dict:
        hits = dedupe(get_retriever(k=k, score_threshold=score_threshold).invoke(q["question"]))
        return {"context": render_context(hits), "question": q["question"]}

    return assemble | RAG_PROMPT | get_llm() | StrOutputParser()


if __name__ == "__main__":
    for q in ["Milvus 单机版为什么要同时部署 etcd 和 MinIO？", "Redis 的主从复制拓扑是怎么工作的？"]:
        a = answer(q)
        print("=" * 72)
        print(f"Q: {q}")
        print(f"A: {a.text}")
        print(f"检索到 {len(a.hits)} 块：" + "；".join(location(h) for h in a.hits))
        print()
