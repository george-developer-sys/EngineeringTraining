"""切片：RecursiveCharacterTextSplitter 参数对比与选型。

切片质量决定第 4 天召回的上限，所以这里不是一步到位选参数，而是把三组参数放到同一份
语料上跑出可比指标，再据此选定。指标都是纯字符串统计，不消耗嵌入额度。
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 中文教材的层级顺序：先按标题切，保住章节边界；再按段落、句子，尽量避免把定义拦腰截断
SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", "。", "；", "，", ""]

SENTENCE_END = tuple("。！？：；）]」》")

# 用来检验"一条完整定义是否被切散"的候选术语。
# 必须先用 validate_probes() 按实际语料过滤：语料里不存在的术语会让指标静默失真
# （第一版就混进了"三级模式/外模式"这类数据库词，而本语料是 Docker/Milvus/LangChain）。
PROBE_TERMS = [
    "RecursiveCharacterTextSplitter",
    "chunk_size",
    "chunk_overlap",
    "Runnable",
    "Milvus",
    "MinIO",
    "etcd",
    "数据卷",
    "镜像",
    "容器",
]


def validate_probes(docs: list[Document]) -> tuple[list[str], list[str]]:
    corpus = "\n".join(d.page_content for d in docs)
    kept = [t for t in PROBE_TERMS if t in corpus]
    dropped = [t for t in PROBE_TERMS if t not in corpus]
    return kept, dropped


def make_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        keep_separator=True,
        length_function=len,
        add_start_index=True,
    )


def evaluate(name: str, chunks: list[Document], probes: list[str]) -> dict:
    lens = [len(c.page_content) for c in chunks]
    # 截断在句中：块首字符不是标题/列表符号，且不是句子结束符之后的开头
    mid = sum(
        1
        for c in chunks
        if c.page_content[:1] not in {"#", "-", "*", "|", ">", "1", "2", "3", "4", "5"}
        and c.page_content[0] not in SENTENCE_END
        and len(c.page_content) > 30
        and not c.page_content[0].isupper()
        and "。" not in c.page_content[:6]
    )
    # 定义完整性：术语与紧随其后的"是/指/：/："说明落在同一块内
    intact = {}
    for t in probes:
        hit = [c for c in chunks if t in c.page_content]
        intact[t] = bool(hit) and any(
            any(m in c.page_content[c.page_content.index(t): c.page_content.index(t) + 60] for m in ("是", "指", "：", ":"))
            for c in hit
        )
    # 跨知识点混杂：一个块里同时出现 >=3 个探针术语，说明该块横跨多个知识点。
    # 这种块被检索命中时会把无关内容一起注入上下文，是"答非所问"的主要来源之一。
    multi_topic = sum(1 for c in chunks if sum(t in c.page_content for t in probes) >= 3)
    return {
        "scheme": name,
        "chunks": len(chunks),
        "avg": round(sum(lens) / max(len(lens), 1), 1),
        "min": min(lens, default=0),
        "max": max(lens, default=0),
        "tiny": sum(1 for x in lens if x < 60),
        "mid_sentence": mid,
        "multi_topic": multi_topic,
        "terms_covered": sum(intact.values()),
        "terms_total": len(probes),
        "missing_terms": [t for t in probes if not any(t in c.page_content for c in chunks)],
    }


SCHEMES = [
    ("细粒度 500/50", 500, 50),
    ("中等 1000/150", 1000, 150),
    ("粗粒度 2000/300", 2000, 300),
]


def split_all(docs: list[Document]) -> tuple[dict[str, list[Document]], list[dict]]:
    probes, dropped = validate_probes(docs)
    result, rows = {}, []
    for name, size, overlap in SCHEMES:
        chunks = make_splitter(size, overlap).split_documents(docs)
        result[name] = chunks
        rows.append(evaluate(f"{name}（size={size}, overlap={overlap}）", chunks, probes))
    return result, rows


def render_markdown(rows: list[dict], chosen: str) -> str:
    cols = [
        ("方案", "scheme"),
        ("块数", "chunks"),
        ("平均字数", "avg"),
        ("最短", "min"),
        ("最长", "max"),
        ("碎片(<60字)", "tiny"),
        ("疑似句中截断", "mid_sentence"),
        ("跨知识点块", "multi_topic"),
        ("术语定义完整", "terms_covered"),
    ]
    lines = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        r = {**r, "terms_covered": f"{r['terms_covered']}/{r['terms_total']}"}
        mark = " ✅" if r["scheme"].startswith(chosen) else ""
        lines.append("| " + " | ".join(str(r[k]) for _, k in cols) + mark + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    from engineeringtraining.rag.loaders import load_all

    docs, _ = load_all(verbose=False)
    probes, dropped = validate_probes(docs)
    total_chars = sum(len(d.page_content) for d in docs)
    print(f"语料 {len(docs)} 个 Document，{total_chars} 字符")
    print(f"探针术语（语料内存在）：{probes}")
    if dropped:
        print(f"已从评估中剔除（语料内不存在）：{dropped}")
    print()

    schemes, rows = split_all(docs)
    for r in rows:
        print(f"  {r['scheme']}")
        print(f"    块数={r['chunks']}  平均={r['avg']}  最短={r['min']}  最长={r['max']}"
              f"  碎片={r['tiny']}  句中截断={r['mid_sentence']}  跨知识点块={r['multi_topic']}"
              f"  术语定义完整={r['terms_covered']}/{r['terms_total']}")
        if r["missing_terms"]:
            print(f"    该方案下未被任何块覆盖的术语：{r['missing_terms']}")
    print("\n" + render_markdown(rows, "中等"))

