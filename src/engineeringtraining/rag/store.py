"""向量库单例入口。

此前 qa.py / selftest.py / docgen 各自 new 一个 Milvus(...)，参数一旦不一致
（例如 vector_field 写成 "embedding"，而实际列名是 "vector"）就会出现
"这个脚本能跑、那个脚本报错"的现象。统一从这里取。
"""

from functools import lru_cache

from langchain_milvus import Milvus

from engineeringtraining.config import COLLECTION, MILVUS_URI, get_embeddings

INDEX_PARAMS = {"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 200}}
SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"ef": 64}}


@lru_cache(maxsize=1)
def get_vectorstore() -> Milvus:
    return Milvus(
        embedding_function=get_embeddings(),
        collection_name=COLLECTION,
        connection_args={"uri": MILVUS_URI},
        auto_id=True,
        drop_old=False,
        index_params=INDEX_PARAMS,
        search_params=SEARCH_PARAMS,
    )


def get_retriever(k: int = 4, score_threshold: float | None = None):
    """score_threshold 不为空时改用相似度阈值过滤，用于排查"答非所问"来自低质命中。"""
    if score_threshold is None:
        return get_vectorstore().as_retriever(search_kwargs={"k": k})
    return get_vectorstore().as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": k, "score_threshold": score_threshold},
    )


def dedupe(hits, max_chars: int = 3200, probe: int = 100) -> list:
    """去掉重叠区造成的近似重复块，并按总字数截断上下文。

    chunk_overlap=150 会让相邻两块共享一段文字，top_k 里常出现同一页的重复内容，
    既烧 token，又让模型把同一来源误当成多条独立证据。判定方式：取候选块的首尾
    各 probe 字，只要落在已保留块里就算重复——比按 start_index 去重更能挡住重叠区。
    """
    kept: list = []
    texts: list[str] = []
    total = 0
    for d in hits:
        body = d.page_content
        anchors = (body[:probe], body[-probe:])
        if any(a and a in t for a, t in zip(anchors, texts)) or any(a and t in body for a, t in zip(anchors, texts)):
            continue
        kept.append(d)
        texts.append(body)
        total += len(body)
        if total >= max_chars:
            break
    return kept


def location(doc) -> str:
    """把 metadata 变成人类可读的出处串。page=-1 表示非分页来源（md/txt/docx）。"""
    page = doc.metadata.get("page", -1)
    if page is not None and int(page) >= 0:
        return f"{doc.metadata['source']} 第{page}页"
    return doc.metadata["source"]


# 拒答门限：Top1 原始余弦相似度低于此值就视为"知识库没有相关内容"。
# 换嵌入模型必须重新标定（换过 text-embedding-v4 → Qwen3-Embedding-8B 后分布整体抬高）。
# 取值依据见 docs/召回测试记录.md §三（Qwen3-Embedding-8B 原始余弦实测）：
#   gate=0.55 误杀 0/18 正常题、拦下 3/5 应拒答题；抬到 0.60 只多拦 1 条却要误杀 1 条正常题。
#   宁可由答案约束 Prompt 兜住漏网项，也不误杀能答的问题，所以取 0.55。
# 这是**对 Top1 的绝对门限**，不是逐块阈值过滤——后者不可用：相关块中位 0.519
# 与无关块中位 0.344 重叠严重，能滤掉噪声的阈值必然砍掉大半正确命中。
WEAK_GATE = 0.55


def raw_cosine(vs, query: str, k: int = 5) -> list[tuple]:
    """取**原始余弦**分数。

    实测 langchain-milvus 0.4.0 在 COSINE 度量下：
      - `similarity_search_with_score` 返回的就是余弦本身（0.688 这种量级）；
      - `similarity_search_with_relevance_scores` 返回的是 `(1 + cos) / 2`
        （同一结果给 0.844），标度被压缩了一半。
    门限与图表统一用原始余弦，避免两个标度混用。
    """
    return [(d, float(score)) for d, score in vs.similarity_search_with_score(query, k=k)]


def search_with_gate(query: str, k: int = 5, gate: float = WEAK_GATE) -> tuple[list, float]:
    """返回 (命中的块, Top1 原始余弦)。Top1 低于 gate 时返回空列表，交由上层走拒答分支。"""
    found = raw_cosine(get_vectorstore(), query, k=k)
    if not found:
        return [], 0.0
    top1 = found[0][1]
    return ([d for d, _ in found], top1) if top1 >= gate else ([], top1)
