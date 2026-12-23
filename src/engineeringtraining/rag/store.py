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
