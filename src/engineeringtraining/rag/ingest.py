"""把切片嵌入后写入 Milvus。

用法：
    python -m engineeringtraining.rag.ingest            # 全量重建（drop_old）
    python -m engineeringtraining.rag.ingest --append    # 增量追加，不删旧集合
"""

import argparse
import datetime as dt
import json
import sys

from langchain_milvus import Milvus

from engineeringtraining.config import (COLLECTION, DATA_DIR, DOCS_DIR, MILVUS_URI, MILVUS_URI_DISPLAY, OUTPUT_DIR, get_embeddings)
from engineeringtraining.rag.loaders import load_all
from engineeringtraining.rag.splitter import SCHEMES, make_splitter, render_markdown, split_all, validate_probes

# 选定参数：依据见 docs/切片方案说明.md（由本脚本自动生成，不要手改数字）
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
# 硅基流动 Qwen3-Embedding-8B 实测单批 64 条仍正常（百炼 text-embedding-v4 的上限是 10 条），
# 这里取 32 兼顾吞吐与失败重放成本
BATCH = 32


def build(append: bool = False) -> tuple[Milvus, list, list[dict], list[dict]]:
    docs, load_report = load_all(verbose=True)
    schemes, rows = split_all(docs)
    name = next(n for n, s, o in SCHEMES if (s, o) == (CHUNK_SIZE, CHUNK_OVERLAP))
    chunks = schemes[name]
    print(f"\n选定切片方案：{name}（size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}）→ {len(chunks)} 块")

    vs = Milvus(
        embedding_function=get_embeddings(),
        collection_name=COLLECTION,
        connection_args={"uri": MILVUS_URI},
        auto_id=True,
        drop_old=not append,
        index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 200}},
        search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    )

    print(f"\n开始嵌入入库（每批 {BATCH} 块）...")
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        vs.add_documents(batch)
        print(f"  {min(i + BATCH, len(chunks))}/{len(chunks)}", end="\r")
    print("\n入库完成")
    return vs, chunks, rows, load_report


def write_doc(rows: list[dict], load_report: list[dict], chunks: list, count: int, fields: list[str]) -> None:
    probes, dropped = validate_probes(chunks)
    doc = f"""# 知识库切片方案说明

生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}　脚本：`python -m engineeringtraining.rag.ingest`
本文件由脚本自动产出，数字与代码同源，请勿手工编辑。

## 一、语料规模

| 文件 | 格式 | 加载块 | 字符数 | 备注 |
|---|---|---|---|---|
"""
    for r in load_report:
        note = r.get("error") or ("" if r.get("note") == "ok" else r.get("note"))
        if "truncated" in r:
            note = (note + "；" if note else "") + f"截断 {r['truncated']}"
        doc += f"| {r['file']} | {r['file'].rsplit('.', 1)[-1]} | {r.get('loaded', 0)} | {r.get('used_chars', 0)} | {note or '—'} |\n"
    total = sum(r.get("used_chars", 0) for r in load_report)
    doc += f"\n合计 {len(load_report)} 个文件、{total} 字符，切片后 **{len(chunks)} 块**，向量库中 **{count} 条**。\n"

    doc += """
## 二、三组参数对比

"""
    doc += render_markdown(rows, "中等")
    doc += f"""

切片器：`RecursiveCharacterTextSplitter`，`keep_separator=True`、`add_start_index=True`。
分隔符按中文教材层级排列：`\\n## ` → `\\n### ` → `\\n\\n` → `\\n` → `。` → `；` → `，` → 空串，
即优先保住标题边界，其次段落，最后才在句读处断开。

指标口径：

- **碎片(<60字)**：短到无法独立成句的块，检索命中即污染上下文。
- **疑似句中截断**：块首既非标题/列表符号、开头 6 字内也没有句号的块数（启发式，只作相对比较）。
- **跨知识点块**：同块内出现 ≥3 个探针术语的块数。
- **术语定义完整**：术语与其后 60 字内的"是/指/：/:"说明落在同一块的探针数。
  探针词已按语料校验，语料内不存在的词一律剔除，避免指标静默失真。
  本语料下有效探针：{probes}；被剔除：{dropped or '无'}。

## 三、选定 1000/150 的理由

| 候选 | 判定 |
|---|---|
| 500/50 | 最短块仅 {rows[0]['min']} 字、碎片 {rows[0]['tiny']} 个、句中截断 {rows[0]['mid_sentence']} 处。块太碎，检索到的内容难以独立支撑一个答案 |
| 2000/300 | 结构最完整（碎片 {rows[2]['tiny']}、句中截断 {rows[2]['mid_sentence']}），但平均 {rows[2]['avg']} 字/块，top_k=4 时上下文近 {int(rows[2]['avg'] * 4)} 字，单块混入的主题过多会稀释相似度分数 |
| **1000/150** ✅ | 碎片降到 {rows[1]['tiny']} 个、句中截断 {rows[1]['mid_sentence']} 处，平均 {rows[1]['avg']} 字/块；top_k 有 4 的调节余量（约 {int(rows[1]['avg'] * 4)} 字上下文），也留出了 D4 调阈值的空间 |

**需要说明的是**：「术语定义完整」三组均为 {rows[0]['terms_covered']}/{rows[0]['terms_total']}、「跨知识点块」三组为
{rows[0]['multi_topic']}/{rows[1]['multi_topic']}/{rows[2]['multi_topic']}，在这份约 10 万字符的语料上**并不构成区分度**。
真正的裁决只能来自 D4 的实际召回测试，本文只负责排除明显更差的选项、并给出可复现的对比基线。

## 四、向量库配置

| 项 | 值 |
|---|---|
| Milvus 地址 | `{MILVUS_URI_DISPLAY}`（实际值在 `.env`，不入库） |
| 集合名 | `{COLLECTION}` |
| 嵌入模型 | `{json.dumps({'model': __import__('os').environ.get('EMBED_MODEL'), 'dim': int(__import__('os').environ.get('EMBED_DIM'))}, ensure_ascii=False)}` |
| 索引 | HNSW，`M=16`，`efConstruction=200` |
| 度量 | COSINE，检索 `ef=64` |
| 主键 | `auto_id=True` |
| 字段 | 见下 |

⚠️ **两个必须知道的实测结论**：

1. `langchain-milvus 0.4.0` 不存 JSON 化的 `metadata` 列，而是**把每个 metadata 键平铺成独立标量列**，
   且**列集合以第一批插入的数据为准**。首批若是 md/docx（无 `page`），`page` 列就永远建不起来，
   后续 PDF 的页码会被静默丢弃。解决办法是在加载阶段给所有文档补齐统一键
   （`loaders._post` 里 `page` 缺省填 `-1`），本集合实测字段为：
   `{fields}`。
2. 换嵌入模型必须整库重建（`drop_old=True`），维度不一致 Milvus 直接报错，不会静默兼容。

## 五、加载阶段的两项文本处理

1. **CJK 部首化修复**：pypdf 解析部分中文 PDF 内嵌字体时，会把「比/高/十/用」映射到康熙部首区
   （U+2E80–U+2FDF），码位与正常汉字不同，导致搜「类比」检索不到。`loaders._clean()` 用
   `unicodedata.normalize('NFKC', ...)` 折回正常汉字。代价：中文全角标点也会被折成半角
   （`，`→`,`、`：`→`:`），检索不受影响，但正式导出 Word 时若要求全角标点需另行处理。
2. **空白过滤**：`page_content` 短于 20 字的块直接丢弃（PDF 页眉页脚、纯页码页）。

## 六、调用限制

不同网关的单批上限差别很大：原先用的百炼 `text-embedding-v4` 只允许 **10 条**
（超出返回 `400 ... batch size ... should not be larger than 10`），
而当前网关的 Qwen3-Embedding-8B 实测 64 条仍正常。本脚本取 `BATCH = {BATCH}`。

## 七、增量更新流程

```bash
# 只追加新文件，不删旧集合
python -m engineeringtraining.rag.ingest --append
```

按 `metadata.doc_id`（文件路径 MD5 前 12 位）识别归属；重跑同一文件前需先删掉它的旧向量，
否则同一内容会以不同 `doc_id` 重复命中。删除方式见 `docs/部署与使用手册.md`。

## 八、版权与来源

见 `docs/数据来源清单.md`。全部为校方/企业提供的公开教学资料，未接入任何第三方付费教材平台接口。
"""
    out = DOCS_DIR / "切片方案说明.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"切片方案说明 → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--append", action="store_true", help="增量追加，不重建集合")
    args = ap.parse_args()

    if not DATA_DIR.exists():
        sys.exit(f"知识库目录不存在：{DATA_DIR}")

    vs, chunks, rows, load_report = build(append=args.append)

    from pymilvus import MilvusClient

    client = MilvusClient(uri=MILVUS_URI)
    count = client.query(collection_name=COLLECTION, filter="", output_fields=["count(*)"])[0]["count(*)"]
    print(f"\n集合 {COLLECTION} 实际向量数：{count}")

    fields = [f['name'] for f in MilvusClient(uri=MILVUS_URI).describe_collection(COLLECTION)['fields']]
    write_doc(rows, load_report, chunks, count, fields)

    print("\n检索自测：")
    for q in ["Milvus 的存储层由哪几部分组成", "chunk_overlap 起什么作用"]:
        print(f"  Q: {q}")
        for d in vs.similarity_search(q, k=2):
            print(f"    - [{d.metadata['source']}] {d.page_content[:70]}...")
