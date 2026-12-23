"""文档加载：PDF / DOCX / MD / TXT → LangChain Document 列表。

每个 Document 都带 metadata：source(文件名) / stem(无扩展名) / path / page / fmt，
第 8 天的溯源标注直接依赖这些字段，所以宁可多带也不要省。
"""

import hashlib
import unicodedata
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader

from engineeringtraining.config import DATA_DIR

TEXT_SUFFIXES = {".md", ".txt"}
SUPPORTED = TEXT_SUFFIXES | {".pdf", ".docx"}

# 单文件字符上限：扫描件或超长 PDF 会把入库拖垮，超限即截断并在日志里标注
MAX_CHARS_PER_FILE = 120_000


def _doc_id(path: Path) -> str:
    return hashlib.md5(str(path).encode("utf-8")).hexdigest()[:12]


def _clean(text: str) -> str:
    """归一化 PDF 提取产生的 CJK 部首化字符。

    pypdf 解析部分中文 PDF 的内嵌字体会把「比/高/十/用」映射成康熙部首区的
    U+2F00–U+2FDF 码位（⽐⾼⼗⽤），字形相近但码位不同：用户搜"类比"检索不到，
    嵌入模型也会当成不同 token。NFKC 能把这些码位折回正常汉字。
    """
    return unicodedata.normalize("NFKC", text)


def _post(docs: list[Document], path: Path) -> list[Document]:
    fid = _doc_id(path)
    for d in docs:
        d.metadata.update(
            {
                "source": path.name,
                "stem": path.stem,
                "path": str(path.relative_to(DATA_DIR)).replace("\\", "/"),
                "fmt": path.suffix.lstrip(".").lower(),
                "doc_id": fid,
                # langchain-milvus 会把 metadata 的键平铺成独立列，且**以首批插入的键集合为准**。
                # PDF 有 page、md/docx 没有，若不给默认值，schema 里就永远不会建 page 列，
                # 第 8 天的页码溯源会整片丢失。这里统一补齐，-1 表示无页码。
                "page": int(d.metadata.get("page", -1)),
            }
        )
        d.page_content = _clean(d.page_content).strip()
    return [d for d in docs if len(d.page_content) >= 20]


def load_pdf(path: Path) -> tuple[list[Document], dict]:
    pages = PyPDFLoader(str(path)).load()
    chars = sum(len(p.page_content) for p in pages)
    per_page = chars / max(len(pages), 1)
    # 平均每页不足 80 字符，基本可判定为扫描件或图片型 PDF，需要 OCR 才能入库
    note = "疑似扫描件/图片型 PDF" if per_page < 80 else "ok"
    return _post(pages, path), {"pages": len(pages), "chars": chars, "per_page": round(per_page, 1), "note": note}


def load_docx(path: Path) -> tuple[list[Document], dict]:
    docs = Docx2txtLoader(str(path)).load()
    chars = sum(len(d.page_content) for d in docs)
    return _post(docs, path), {"pages": len(docs), "chars": chars, "per_page": chars, "note": "ok"}


def load_text(path: Path) -> tuple[list[Document], dict]:
    docs = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()
    chars = sum(len(d.page_content) for d in docs)
    return _post(docs, path), {"pages": 1, "chars": chars, "per_page": chars, "note": "ok"}


LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".md": load_text, ".txt": load_text}


def iter_kb_files(root: Path = DATA_DIR) -> list[Path]:
    if not root.exists():
        return []
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED
    ]


def load_file(path: Path) -> tuple[list[Document], dict]:
    docs, stat = LOADERS[path.suffix.lower()](path)
    total = sum(len(d.page_content) for d in docs)
    if total > MAX_CHARS_PER_FILE:
        kept, acc = [], 0
        for d in docs:
            acc += len(d.page_content)
            if acc > MAX_CHARS_PER_FILE:
                break
            kept.append(d)
        stat["truncated"] = f"{total} -> {sum(len(d.page_content) for d in kept)}"
        docs = kept
    stat["loaded"] = len(docs)
    stat["used_chars"] = sum(len(d.page_content) for d in docs)
    return docs, stat


def load_all(root: Path = DATA_DIR, verbose: bool = True) -> tuple[list[Document], list[dict]]:
    all_docs, report = [], []
    for p in iter_kb_files(root):
        try:
            docs, stat = load_file(p)
        except Exception as e:  # 第 9 天会替换成分层异常，这里先保证不中断整体加载
            docs, stat = [], {"error": f"{type(e).__name__}: {e}"}
        stat["file"] = str(p.relative_to(root)).replace("\\", "/")
        report.append(stat)
        all_docs.extend(docs)
        if verbose:
            flag = f"  <-- {stat.get('note')}" if stat.get("note") not in (None, "ok") else ""
            print(f"  {stat['file']:58s} 块={stat.get('loaded', 0):4d} 字符={stat.get('used_chars', 0):7d}{flag}")
    return all_docs, report


if __name__ == "__main__":
    print(f"知识库目录：{DATA_DIR}\n")
    docs, report = load_all()
    print(f"\n合计 {len(report)} 个文件，{len(docs)} 个 Document")
    bad = [r for r in report if r.get("note") not in (None, "ok") or "error" in r]
    if bad:
        print("\n需要人工判断的文件：")
        for r in bad:
            print(f"  - {r['file']}: {r.get('note') or r.get('error')}")
