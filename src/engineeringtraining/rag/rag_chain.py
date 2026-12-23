"""LCEL 自建 RAG 链：带上下文注入与答案约束（D4 起全程使用）。

相比 RetrievalQA，这里能把"资料编号 + 出处"结构固定下来，第 8 天的溯源标注
直接复用同一份 hits，所以不选 legacy 链。
"""

from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from engineeringtraining.config import get_llm
from engineeringtraining.rag.store import dedupe, get_retriever, location, search_with_gate

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是教材问答助理。严格遵守：
1. 事实依据只能来自【资料】，禁止用你自己的知识补充教材没写的数值、端口、参数或结论。
2. 资料能支撑多少就答多少：只部分覆盖时先回答可答的部分，再注明"资料未涉及 X"；
   只有当资料与问题完全无关时，才整条回答"教材中未涉及该内容"。（不要因为缺一两个细节就整体拒答）
3. 引用时在句末标注来源编号，如 [1][2]。
4. 资料互相冲突时，指出冲突并说明各自出处，不要自行折中。
5. 用要点式回答，不超过 300 字。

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


REFUSE_TEXT = "教材中未涉及该内容，无法基于知识库回答。"


@dataclass
class Answer:
    text: str
    hits: list  # Document 列表，第 8 天据此生成参考来源
    top1: float = 0.0  # Top1 原始余弦相似度
    gated: bool = False  # True 表示因分数低于门限直接拒答，未调用模型


def answer(question: str, k: int = 4, score_threshold: float | None = None, llm=None) -> Answer:
    # 先过 Top1 门限：分数过低说明知识库没这东西，直接拒答，不进模型。
    # 比"照样塞资料让模型自己判断"省一次调用，也更可靠（实测 gate=0.60 误杀 0/18）。
    hits, top1 = search_with_gate(question, k=k)
    if not hits:
        return Answer(text=REFUSE_TEXT, hits=[], top1=top1, gated=True)
    # 必须先 dedupe 再编号：答案里的 [1][2] 对应注入顺序，编号后再去重就会错位
    hits = dedupe(hits)
    text = (RAG_PROMPT | (llm or get_llm()) | StrOutputParser()).invoke(
        {"context": render_context(hits), "question": question}
    )
    return Answer(text=text, hits=hits, top1=top1, gated=False)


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
