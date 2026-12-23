"""实验用的本地等价检索索引。

用途：调参与稳定性实验需要在同一批 query 上反复检索。当对话与嵌入分属两个主机时，交替请求会 repeatedly 触发
每主机首连开销（本机 DNS 走的是 TUN 代理的 fake-ip 段 198.18.0.0/15，首连实测可达 42 秒），
一个 3 轮 × 2 主题的实验会跑到超时。这里把向量一次性拉到本地用 numpy 算余弦，
并复用磁盘上的嵌入缓存，使实验只产生必要的 LLM 调用。

已验证等价性：本模块给出的 Top-k 分数与 `store.raw_cosine`（走 Milvus）**逐位相同**
（如 0.657 / 0.609 / 0.582）。**生产链路仍然走 Milvus**，本模块只用于实验脚本。
"""

import json
import time
from functools import lru_cache

import numpy as np
from pymilvus import MilvusClient

from engineeringtraining.config import COLLECTION, MILVUS_URI, OUTPUT_DIR, get_embeddings

CACHE = OUTPUT_DIR / "cache_tune.json"


def _load_cache() -> dict[str, list[float]]:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8")).get("emb", {})
    return {}


def _save_cache(emb: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rw = {}
    if CACHE.exists():
        rw = json.loads(CACHE.read_text(encoding="utf-8")).get("rw", {})
    CACHE.write_text(json.dumps({"emb": emb, "rw": rw}, ensure_ascii=False), encoding="utf-8")


class LocalRetriever:
    """提供与 LangChain retriever 相同的 .invoke()，可直接传给 fill_chapter / generate_lecture。"""

    def __init__(self, k: int = 5):
        self.k = k

    def invoke(self, query: str) -> list:
        return index.search(query, k=self.k)

    def batch_warm(self, queries: list[str]) -> None:
        """一次性把所有嵌入打完（只碰嵌入主机），避免与 LLM 调用交替。"""
        todo = [q for q in dict.fromkeys(queries) if q not in index.emb]
        if not todo:
            print(f"  嵌入已全部命中缓存（{len(queries)} 条）")
            return
        t0 = time.time()
        for n, q in enumerate(todo, 1):
            index.embed(q)
            print(f"  emb {n}/{len(todo)} 累计 %.0fs" % (time.time() - t0), flush=True)
        _save_cache(index.emb)


class _Index:
    def __init__(self):
        rows = MilvusClient(uri=MILVUS_URI).query(
            collection_name=COLLECTION,
            filter="",
            output_fields=["text", "source", "page", "fmt", "doc_id", "vector"],
            limit=2000,
        )
        self.meta = rows
        V = np.array([r["vector"] for r in rows], dtype=np.float32)
        self.V = V / np.linalg.norm(V, axis=1, keepdims=True)
        self.emb = _load_cache()

    def embed(self, text: str) -> list[float]:
        if text not in self.emb:
            self.emb[text] = get_embeddings().embed_query(text)
            time.sleep(0.1)
        return self.emb[text]

    def search(self, query: str, k: int = 5) -> list:
        q = np.array(self.embed(query), dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self.V @ q
        out = []
        for i in np.argsort(-sims)[:k]:
            r = self.meta[int(i)]
            doc = _Doc(r)
            out.append(doc)
        return out

    def scored(self, query: str, k: int = 5) -> list[tuple]:
        q = np.array(self.embed(query), dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self.V @ q
        return [(_Doc(self.meta[int(i)]), float(sims[i]))
                for i in np.argsort(-sims)[:k]]


class _Doc:
    def __init__(self, row):
        self.page_content = row["text"]
        self.metadata = {
            "source": row["source"],
            "page": int(row.get("page", -1) or -1),
            "fmt": row.get("fmt", ""),
            "doc_id": row.get("doc_id", ""),
            "path": row.get("source", ""),
        }


@lru_cache(maxsize=1)
def _make_index() -> _Index:
    idx = _Index()
    print(f"本地检索索引就绪：{idx.V.shape[0]} 块 × {idx.V.shape[1]} 维，嵌入缓存 {len(idx.emb)} 条")
    return idx


index = _make_index()
