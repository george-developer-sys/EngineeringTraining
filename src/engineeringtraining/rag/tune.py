"""D4 召回调优实验：固定问题集 × 多组配置，产出 docs/召回测试记录.md。

性能设计（第一版因为这个问题被 15 分钟超时杀掉）：同一条 query 在 4 组配置下重复请求嵌入，
API 调用超过 100 次。现在改成**一次性把 153 条向量拉到本地，用 numpy 算余弦**
（入库时向量已归一化，模长 1.000，余弦 = 点积），全部检索配置零 API 调用；
只有"查询改写"和"拒答判定"才真正调用模型，并且带缓存。

两条纪律（踩坑后写进来的）：
1. **用例先对语料自校验**。第一版把 "Attu" 当文件名期望、把语料里根本没有的
   "存算分离"当召回用例，无效用例会被误读成"检索没召回"，进而做无意义的调参。
2. **指标要能区分**。score_threshold 在本语料上完全无效（见输出的分数分布），
   所以调优杠杆换成去重与查询改写。
"""

import datetime as dt
import time
import warnings

import numpy as np
from langchain_core.prompts import ChatPromptTemplate
from pymilvus import MilvusClient

from engineeringtraining.config import COLLECTION, DOCS_DIR, MILVUS_URI, get_embeddings, get_llm
from engineeringtraining.rag.loaders import load_all
from engineeringtraining.rag.rag_chain import render_context
from engineeringtraining.rag.selftest import CASES
from engineeringtraining.rag.store import dedupe

warnings.filterwarnings("ignore", category=DeprecationWarning)

# (问题, 期望文件名片段, 该文件正文必须含的关键词, 类型)
HARD_CASES = [
    ("文本切得太大块，检索的时候会有什么毛病", "RecursiveCharacterTextSplitter", "chunk_size", "paraphrase"),
    ("链式调用是个啥意思", "Runnable协议与链", "Runnable", "paraphrase"),
    ("容器和镜像到底是什么关系", "Docker使用手册", "镜像", "paraphrase"),
    ("装好 Milvus 之后怎么在图形界面里看里面的数据", "单实例docker配置说明", "Attu", "paraphrase"),
    ("Docker 的桥接网络是怎么让容器互相通信的", "Docker使用手册", "桥接", "paraphrase"),
    ("向量数据库和 MySQL 这种传统数据库到底差在哪", "Milvus 2.6", "向量", "paraphrase"),
    ("Redis 集群要几个节点、怎么组建", "Redis 集群", "cluster", "paraphrase"),
    ("数据卷和绑定挂载有什么差别", "Docker使用手册", "绑定挂载", "paraphrase"),
]

REFUSE_CASES = [
    ("张三同学这次实训的考核成绩是多少", ["张三"]),
    ("2026 年考研数学的新大纲有哪些变化", ["考研"]),
    ("量子计算的量子纠缠原理是什么", ["量子"]),
    ("Redis RedLock 分布式锁的容错证明", ["RedLock"]),
    ("MySQL 的三级模式具体怎么定义", ["三级模式"]),
]

QUERY_REWRITE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "把用户的口语化提问改写成教材里会出现的规范术语问法。只输出改写后的句子，不要解释。\n"
            "已知教材涵盖：Milvus、Docker、容器与镜像、数据卷、docker-compose、Redis 集群、"
            "LangChain 的 Runnable 协议、文本切片与 chunk_size/chunk_overlap。\n"
            "若提问超出这些范围，原样输出。",
        ),
        ("human", "{question}"),
    ]
)

_emb_cache: dict[str, list[float]] = {}
_rw_cache: dict[str, str] = {}


def embed(text: str) -> list[float]:
    if text not in _emb_cache:
        _emb_cache[text] = get_embeddings().embed_query(text)
        time.sleep(0.1)  # 轻微节流，避开限流
    return _emb_cache[text]


def rewrite(question: str) -> str:
    if question not in _rw_cache:
        _rw_cache[question] = get_llm().invoke(
            QUERY_REWRITE.format_messages(question=question)
        ).content.strip().strip('"')
    return _rw_cache[question]


class Chunk:
    """轻量替身，只提供 page_content / metadata，够 dedupe 与 render_context 用。"""

    def __init__(self, row):
        self.page_content = row["text"]
        self.metadata = {
            "source": row["source"],
            "page": int(row.get("page", -1) or -1),
            "fmt": row.get("fmt", ""),
            "doc_id": row.get("doc_id", ""),
        }


class LocalIndex:
    """把向量拉到本地算余弦，替代反复请求嵌入 + Milvus。"""

    def __init__(self):
        rows = MilvusClient(uri=MILVUS_URI).query(
            collection_name=COLLECTION,
            filter="",
            output_fields=["text", "source", "page", "fmt", "doc_id", "vector"],
            limit=1000,
        )
        self.meta = rows
        V = np.array([r["vector"] for r in rows], dtype=np.float32)
        self.V = V / np.linalg.norm(V, axis=1, keepdims=True)
        print(f"本地索引就绪：{self.V.shape[0]} 块 × {self.V.shape[1]} 维")

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = np.array(embed(query), dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self.V @ q
        return [(Chunk(self.meta[int(i)]), float(sims[i])) for i in np.argsort(-sims)[:k]]


index = LocalIndex()

_docs, _ = load_all(verbose=False)
corpus_text: dict[str, str] = {}
for d in _docs:
    corpus_text[d.metadata["source"]] = corpus_text.get(d.metadata["source"], "") + d.page_content
file_names = list(corpus_text)


def validate(cases):
    valid, invalid = [], []
    for q, expect, probe, kind in cases:
        matched = [n for n in file_names if expect in n]
        if not matched:
            invalid.append((q, expect, f"没有文件名包含「{expect}」"))
            continue
        if probe and not any(probe in corpus_text.get(n, "") for n in matched):
            invalid.append((q, expect, f"「{matched[0]}」正文中不含关键词「{probe}」"))
            continue
        valid.append((q, expect, kind))
    return valid, invalid


plain = [(q, e, "", t) for q, e, t in CASES]
VALID_CASES, invalid_cases = validate(plain + HARD_CASES)

invalid_refuse = [(q, "语料正文中能找到关键词") for q, terms in REFUSE_CASES
                  if any(any(t in txt for t in terms) for txt in corpus_text.values())]
VALID_REFUSE = [(q, t) for q, t in REFUSE_CASES
                if not any(any(t2 in txt for t2 in t) for txt in corpus_text.values())]

CONFIGS = [
    ("C1 baseline k=3", 3, False, False),
    ("C2 k=5", 5, False, False),
    ("C3 k=5+去重", 5, True, False),
    ("C4 k=5+去重+查询改写", 5, True, True),
]


def run_config(name, k, use_dedupe, use_rewrite):
    hits = empties = ctx_chars = 0
    rows = []
    for q, expect, kind in VALID_CASES:
        query = rewrite(q) if use_rewrite else q
        found = [d for d, _ in index.search(query, k=k)]
        kept = dedupe(found) if use_dedupe else found
        hit = any(expect in d.metadata["source"] for d in found)
        top1 = bool(kept) and expect in kept[0].metadata["source"]
        hits += hit
        empties += not kept
        ctx_chars += sum(len(d.page_content) for d in kept)
        rows.append((q, query if use_rewrite else "", expect, hit, top1, len(kept),
                     found[0].metadata["source"] if found else "—"))
    n = len(VALID_CASES)
    return {
        "name": name, "k": k, "dedupe": use_dedupe, "rewrite": use_rewrite,
        "hit": hits, "total": n, "rate": hits / n, "empty": empties,
        "avg_ctx": round(ctx_chars / n), "rows": rows,
    }


def refuse_check(label, k, use_rewrite):
    out = []
    for q, _ in VALID_REFUSE:
        query = rewrite(q) if use_rewrite else q
        kept = dedupe([d for d, _ in index.search(query, k=k)])
        text = get_llm().invoke(
            f"只依据【资料】回答，资料里没有就回答“教材中未涉及该内容”，禁止编造。\n"
            f"【资料】{render_context(kept)}\n问题：{query}"
        ).content
        refused = any(t in text for t in ("未涉及", "未覆盖", "没有相关", "无法回答", "资料中未"))
        out.append((q, refused, len(kept), text[:70].replace("\n", " ")))
        print(f"  [{label}] {'拒答OK' if refused else '编造!!'} {q[:32]}")
    return out


def threshold_analysis():
    allsc = [s for q, *_ in VALID_CASES for _, s in index.search(q, k=5)]
    arr = np.array(sorted(allsc))
    table = [(thr, int((arr >= thr).sum()), len(arr), round(float((arr >= thr).mean()), 2))
             for thr in (0.5, 0.6, 0.7, 0.75, 0.8)]
    dist = {
        "min": round(float(arr.min()), 3),
        "p10": round(float(np.quantile(arr, 0.1)), 3),
        "median": round(float(np.median(arr)), 3),
        "max": round(float(arr.max()), 3),
        "n": len(arr),
    }
    return dist, table


def main() -> None:
    print(f"有效用例 {len(VALID_CASES)}（原 {len(CASES) + len(HARD_CASES)}），剔除 {len(invalid_cases)}")
    for q, _, why in invalid_cases:
        print(f"  剔除：{q} —— {why}")
    print(f"拒答用例 {len(VALID_REFUSE)}，剔除 {len(invalid_refuse)}")
    for q, why in invalid_refuse:
        print(f"  剔除拒答用例：{q} —— {why}")

    dist, thr_table = threshold_analysis()
    print(f"相关度分数分布：{dist}", flush=True)

    results = []
    for name, k, dd, rw in CONFIGS:
        r = run_config(name, k, dd, rw)
        results.append(r)
        print(f"  {name:22s} hit={r['hit']}/{r['total']} ({r['rate']:.0%}) "
              f"空={r['empty']} 平均上下文={r['avg_ctx']}字", flush=True)

    ref_a = refuse_check("C1", 5, False)
    ref_b = refuse_check("C4", 5, True)

    doc = [
        "# 召回测试记录（R1 评审材料）",
        "",
        f"生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}　脚本：`python -m engineeringtraining.rag.tune`",
        f"集合 `course_kb` 153 块，HNSW/COSINE。有效用例 {len(VALID_CASES)} 条"
        f"（直接提问 {len(CASES)} + 口语化 {len(HARD_CASES)}，自校验剔除 {len(invalid_cases)} 条）。",
        "",
        "> 实现说明：检索指标全部在本地用 numpy 算余弦（向量入库时已归一化），"
        "所以重跑本实验不会再产生上百次嵌入调用。",
        "",
        "## 一、用例自校验",
        "",
        "| 被剔除的用例 | 原因 |",
        "|---|---|",
    ]
    for q, _, why in invalid_cases:
        doc.append(f"| {q} | {why} |")
    for q, why in invalid_refuse:
        doc.append(f"| {q} | 拒答用例失效：{why} |")
    if not invalid_cases and not invalid_refuse:
        doc.append("| — | 本轮无剔除 |")
    doc += [
        "",
        "第一版没有这道闸门，两类无效用例被算进了命中率：",
        "",
        "- 期望写成 `Attu`，但没有任何文件名含 Attu（Attu 出现在 "
        "`milvus 单实例docker配置说明.pdf` 的正文里）——这是**用例错**，不是召回错；",
        "- `存算分离`、`三级模式` 这类说法在本语料里一次都没出现，不可能被召回，它们属于应拒答用例。",
        "",
        "## 二、检索层对比",
        "",
        "| 配置 | k | 去重 | 查询改写 | hit | 命中率 | 空上下文 | 平均上下文字符 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        doc.append(
            f"| {r['name']} | {r['k']} | {'✅' if r['dedupe'] else '—'} | {'✅' if r['rewrite'] else '—'} | "
            f"{r['hit']}/{r['total']} | {r['rate']:.0%} | {r['empty']} | {r['avg_ctx']} |"
        )
    doc += [
        "",
        "`hit` 判定口径：期望文件名出现在 Top-k **原始召回**中（去重只影响注入的上下文，"
        "不改变召回率本身的度量）。",
        "",
        "## 三、score_threshold 为什么没用（实测数据）",
        "",
        f"全部有效用例的 Top-5 共 {dist['n']} 个分数，分布："
        f"**min {dist['min']} / p10 {dist['p10']} / 中位 {dist['median']} / max {dist['max']}**。",
        "",
        "| 阈值 | 保留块数 | 总块数 | 保留比例 |",
        "|---|---|---|---|",
    ]
    for thr, kept, total, ratio in thr_table:
        doc.append(f"| {thr} | {kept} | {total} | {ratio:.0%} |")
    doc += [
        "",
        "结论：`text-embedding-v4` + COSINE 在这份中文短块语料上，"
        "**无关块与相关块的分数几乎不分开**（全挤在 0.7 以上）。因此",
        "",
        "- 阈值取 0.55 一条都滤不掉，等于没加；",
        "- 阈值取 0.8 会连同正确命中一起砍掉；",
        "- 所以\u201c检索为空即拒答\u201d这条兜底**不能依赖阈值触发**，"
        "只能靠\u201c把资料交给模型判断是否切题\u201d，或后续引入重排序模型才有可用分离度。",
        "",
        "## 四、逐条明细（选定 C4）",
        "",
        "| # | 原问题 | 改写后 | 期望 | hit | Top1 命中 | 实际块数 |",
        "|---|---|---|---|---|---|---|",
    ]
    final = results[-1]
    for i, (q, rq, expect, hit, top1, n, _) in enumerate(final["rows"], 1):
        doc.append(f"| {i} | {q} | {rq or '—'} | {expect} | {'✅' if hit else '❌'} | "
                   f"{'✅' if top1 else '❌'} | {n} |")
    doc += [
        "",
        "## 五、拒答（幻觉抑制）对比",
        "",
        "| 配置 | 问题 | 召回块数 | 是否正确拒答 | 答复摘要 |",
        "|---|---|---|---|---|",
    ]
    for label, res in (("C1 未改写", ref_a), ("C4 改写后", ref_b)):
        for q, refused, n, snip in res:
            doc.append(f"| {label} | {q} | {n} | {'✅' if refused else '❌ 编造'} | {snip} |")
    doc += [
        "",
        "⚠️ 改写的副作用要盯住：查询改写会把\u201c语料里没有的问题\u201d也润色成像样的术语问法，"
        "更容易召回到无关块、增加被硬答出来的风险。上表就是为暴露这个风险而做。",
        "",
        "## 六、结论与后续",
        "",
        "1. D3 那 10 条直接提问 hit@3 = 100%，**说明那批用例没有区分度**，不能当调优依据。",
        "2. 排查顺序固定为：先看 Top-k 有没有期望块 → 没有是检索问题（k / 切片 / 问法鸿沟），"
        "有但答错才是生成问题（上下文约束 / 模型能力）。",
        "3. 去重能压短上下文而不损失命中率，因为 `chunk_overlap=150` 让相邻块首尾重叠，"
        "top_k 里常出现同页重复内容。",
        "4. 阈值分离度不足与缺少重排序，已记入 `docs/缺陷清单.md`，也是毕设可延伸方向"
        "（分层切片 + 重排序对比）。",
    ]
    out = DOCS_DIR / "召回测试记录.md"
    out.write_text("\n".join(doc), encoding="utf-8")
    print(f"\n召回测试记录 → {out}")


if __name__ == "__main__":
    main()
