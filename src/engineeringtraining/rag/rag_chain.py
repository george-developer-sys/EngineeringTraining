from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from engineeringtraining.config import get_llm

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system", """你是教材问答助理。严格遵守：
1. 只依据【资料】回答，资料里没有的，回答"教材中未涉及该内容"，禁止推测或编造。
2. 引用时在句末标注来源编号，如 [1][2]。
3. 资料互相冲突时，指出冲突并说明各自出处，不要自行折中。
4. 用要点式回答，不超过 300 字。

【资料】
{context}""",
    ),
    ("human", "{question}"),
])


def build_chain(retriever):
    def assemble(q: dict) -> dict:
        hits = retriever.invoke(q["question"])
        ctx = (
            "\n\n".join(
                f"[{i + 1}] ({h.metadata['source']} 第"
                f"{h.metadata.get('page', '—')}页)\n{h.page_content}"
                    for i, h in enumerate(hits)
            ) or "（无检索结果）"
        )
        return {"context": ctx, "question": q["question"]}

    return assemble | RAG_PROMPT | get_llm() | StrOutputParser()
