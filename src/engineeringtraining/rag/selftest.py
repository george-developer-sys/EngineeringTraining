"""检索自测：固定 10 条问题，记录 Top-3 命中与 hit@3，产出 docs/检索自测记录.md。

R1 评审要求"10 条典型问题的召回结果可复现"，所以问题集写死在代码里，
任何人重跑都能得到同一张表；命中判定用期望文件名子串匹配，不靠人眼判断。
"""

import datetime as dt
import re
import warnings

from langchain_milvus import Milvus

from engineeringtraining.config import COLLECTION, DOCS_DIR, MILVUS_URI, get_embeddings

warnings.filterwarnings("ignore", category=DeprecationWarning)

TOP_K = 3

SECRET_HINTS = ("ACCESS_KEY", "SECRET_ACCESS_KEY", "PASSWORD", "MINIO_ROOT")

PRIV_IP = re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)(?:\.\d{1,3}){2,3}\b")


def redact(text: str) -> str:
    """隐去教材原文里的凭据与内网地址——方案 3.3.3 禁止把它们提交进仓库。

    课件本身带了一份 compose 配置示例，检索摘录会原样把它带出来，所以脱敏必须
    发生在写文档之前，而不是事后手改（手改会让文档与代码产出对不上）。
    """
    out = []
    for ln in text.splitlines():
        if any(h in ln.upper() for h in SECRET_HINTS):
            # 只替换冒号后的第一个 token（口令值）；用 \S+$ 会误伤同一行尾部的中文注释
            ln = re.sub(r"(:\s*)\S+", r"\1<已隐去>", ln, count=1)
        out.append(PRIV_IP.sub("<虚拟机IP>", ln))
    return "\n".join(out)

# (问题, 期望命中的文件名片段, 类型)
CASES = [
    ("Milvus 的存储层由哪几部分组成？", "Milvus 2.6", "factual"),
    ("chunk_overlap 起什么作用？", "RecursiveCharacterTextSplitter", "factual"),
    ("RecursiveCharacterTextSplitter 是怎么一步步拆分的？", "RecursiveCharacterTextSplitter", "procedural"),
    ("Docker 的数据卷有哪些类型，各用于什么场景？", "Docker使用手册", "factual"),
    ("etcd 在 Milvus 架构里承担什么职责？", ["Milvus 2.6", "单实例docker配置说明"], "factual"),
    ("为什么 Milvus 单机版必须配 MinIO？", "单实例docker配置说明", "reasoning"),
    ("Runnable 协议的 invoke/batch/stream 有什么区别？", "Runnable协议与链", "factual"),
    ("IVF_FLAT 索引适合什么规模和什么诉求的场景？", "Milvus 2.6", "factual"),
    ("本次实训的考核成绩是怎么构成的？", "企业项目实训方案", "factual"),
    ("docker-compose 部署 Redis 集群要改哪些配置？", "Redis 集群", "procedural"),
]



def hit(source: str, expect) -> bool:
    """期望可以是单个文件名片段，也可以是多个（同一事实散落在几份教材里）。"""
    wants = [expect] if isinstance(expect, str) else list(expect)
    return any(w in source for w in wants)


def main() -> str:
    vs = Milvus(
        embedding_function=get_embeddings(),
        collection_name=COLLECTION,
        connection_args={"uri": MILVUS_URI},
        auto_id=True,
        drop_old=False,
        index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 200}},
        search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    )
    pairs = vs.similarity_search_with_relevance_scores(CASES[0][0], k=1)  # 先确认分数通道可用
    print(f"集合 {COLLECTION} 就绪，示例相关度分数 {pairs[0][1]:.4f}\n")

    lines = [
        "# 检索自测记录",
        "",
        f"生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}　脚本：`python -m engineeringtraining.rag.selftest`",
        f"集合：`{COLLECTION}`　top_k={TOP_K}　度量：COSINE（relevance score = 相似度，越接近 1 越相似）",
        "",
        "## 一、汇总表",
        "",
        "| # | 问题 | 期望来源 | 类型 | hit@3 | Top1 相关度 |",
        "|---|---|---|---|---|---|",
    ]

    hits = 0
    detail = []
    for i, (q, expect, kind) in enumerate(CASES, 1):
        found = vs.similarity_search_with_relevance_scores(q, k=TOP_K)
        ok = any(hit(d.metadata["source"], expect) for d, _ in found)
        hits += ok
        score = found[0][1] if found else 0.0
        lines.append(f"| {i} | {q} | {expect} | {kind} | {'✅' if ok else '❌'} | {score:.4f} |")
        print(f"  [{i:2d}] {'HIT ' if ok else 'MISS'} {q}")
        for d, s in found:
            pg = d.metadata.get("page", -1)
            loc = f" p{pg}" if pg is not None and pg >= 0 else ""
            print(f"        {s:.4f}  [{d.metadata['source']}{loc}] {d.page_content[:60].replace(chr(10), ' ')}")
        detail.append((i, q, found, ok))
        print()

    lines += [
        "",
        f"**hit@3 = {hits}/{len(CASES)} = {hits / len(CASES):.0%}**",
        "",
        "## 二、逐条 Top-3 原文",
        "",
    ]
    for i, q, found, ok in detail:
        lines += [f"### {i}. {q}", "", f"命中期望来源：{'是' if ok else '否'}", ""]
        for j, (d, s) in enumerate(found, 1):
            pg = d.metadata.get("page", -1)
            loc = f" 第{pg}页" if pg is not None and pg >= 0 else ""
            lines += [
                f"**Top{j}｜{d.metadata['source']}{loc}｜相关度 {s:.4f}**",
                "",
                "```",
                redact(d.page_content[:400]),
                "```",
                "",
            ]

    out = DOCS_DIR / "检索自测记录.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"检索自测记录 → {out}")
    return str(out)


if __name__ == "__main__":
    main()
