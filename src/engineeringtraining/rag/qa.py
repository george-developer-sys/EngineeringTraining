"""RetrievalQA 检索问答链路（D4 交付物 V1）。

两处实测修正：
1. langchain 1.7.1 已无 `langchain.chains` 模块，legacy 链要从 `langchain_classic.chains` 导入；
2. 实际向量列名是 `vector`（langchain-milvus 默认值），不要写 vector_field="embedding"。
"""

import warnings

from langchain_classic.chains import RetrievalQA

from engineeringtraining.config import get_llm
from engineeringtraining.rag.store import get_retriever, location

warnings.filterwarnings("ignore", category=DeprecationWarning)

QUESTIONS = [
    "Milvus 的存算分离架构里，各个组件分别负责什么？",
    "chunk_overlap 设成 0 会有什么问题？",
    "Docker 数据卷和绑定挂载有什么区别？",
    "知识库中没有的内容：Python 的 GIL 对多线程性能的影响是什么？",  # 应拒答
]


def main() -> None:
    qa = RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=get_retriever(k=4),
        return_source_documents=True,
    )
    for q in QUESTIONS:
        res = qa.invoke({"query": q})
        print("=" * 72)
        print(f"Q: {q}")
        print(f"A: {res['result']}")
        print("依据：")
        for d in res["source_documents"]:
            print(f"  - {location(d)} | {d.page_content[:70].replace(chr(10), ' ')}")
        print()


if __name__ == "__main__":
    main()
