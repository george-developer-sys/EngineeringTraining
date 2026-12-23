"""MCP 服务端：把确定性、不需要大模型的能力封装成工具。

分工原则：语义检索留在 LangChain 侧（第 4 天），MCP 只做**精确取数**——
文件清单、按关键词取原文、章节字数。这样工具行为可预测，也便于第 9 天做异常兜底。

启动：python -m engineeringtraining.mcp.server
"""

import json
import unicodedata
from pathlib import Path

from fastmcp import FastMCP

from engineeringtraining.config import DATA_DIR, MCP_HOST, MCP_PORT
from engineeringtraining.rag.loaders import SUPPORTED, iter_kb_files

mcp = FastMCP("teaching-tools")

TEXT_SUFFIXES = {".md", ".txt"}


def _safe_path(file_name: str) -> Path | None:
    """只取文件名，挡住 ../ 穿越；找不到返回 None。"""
    name = Path(str(file_name)).name
    if not name:
        return None
    target = DATA_DIR / name
    if target.exists():
        return target
    for p in iter_kb_files():
        if p.name == name or p.stem == Path(name).stem:
            return p
    return None


def _extract_text(path: Path) -> str:
    """PDF/DOCX 走加载器取文本，md/txt 直接读。提取结果同样做 NFKC 归一化。"""
    if path.suffix.lower() in TEXT_SUFFIXES:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    elif path.suffix.lower() in {".pdf", ".docx"}:
        from engineeringtraining.rag.loaders import load_file

        docs, _ = load_file(path)
        raw = "\n".join(d.page_content for d in docs)
    else:
        return ""
    return unicodedata.normalize("NFKC", raw)


@mcp.tool
def list_textbooks() -> str:
    """返回知识库目录 data/raw 下全部可用作教材的文件名、格式与字节大小。

    Returns:
        JSON 字符串：{"count": int, "files": [{"file","format","bytes"}]}
    """
    files = [
        {"file": p.name, "format": p.suffix.lstrip(".").lower(), "bytes": p.stat().st_size}
        for p in iter_kb_files()
    ]
    return json.dumps({"count": len(files), "files": files}, ensure_ascii=False)


@mcp.tool
def read_chapter(file_name: str, keyword: str, max_paras: int = 5) -> str:
    """按关键词从指定教材文件中摘取命中的段落，用于精确引用原文而非依赖向量检索。

    Args:
        file_name: data/raw 下的文件名，可省略扩展名；不确定时先调 list_textbooks
        keyword: 要定位的术语、章节标题或短语
        max_paras: 最多返回几段，默认 5，上限 20
    """
    if not str(keyword).strip():
        return json.dumps({"error": "keyword 不能为空"}, ensure_ascii=False)

    path = _safe_path(file_name)
    if path is None:
        return json.dumps(
            {"error": f"文件不存在: {file_name}", "available": [p.name for p in iter_kb_files()]},
            ensure_ascii=False,
        )
    if path.suffix.lower() not in SUPPORTED:
        return json.dumps({"error": f"{path.name} 不是支持的格式 {sorted(SUPPORTED)}"}, ensure_ascii=False)

    text = _extract_text(path)
    if not text:
        return json.dumps({"error": f"{path.name} 提取不到文本（可能是扫描件）"}, ensure_ascii=False)

    needle = unicodedata.normalize("NFKC", str(keyword)).strip()
    paras = [ln.strip() for ln in text.splitlines() if needle in ln and len(ln.strip()) > 10]
    limit = max(1, min(int(max_paras), 20))
    return json.dumps(
        {
            "file": path.name,
            "keyword": needle,
            "matched": len(paras),
            "returned": min(len(paras), limit),
            "paragraphs": paras[:limit],
        },
        ensure_ascii=False,
    )


@mcp.tool
def chapter_stats(file_name: str) -> str:
    """统计教材文件的字符数、行数，并给出是否需要分步生成的判断。

    Args:
        file_name: data/raw 下的文件名，可省略扩展名
    """
    path = _safe_path(file_name)
    if path is None:
        return json.dumps({"error": f"文件不存在: {file_name}"}, ensure_ascii=False)
    text = _extract_text(path)
    if not text:
        return json.dumps({"error": f"{path.name} 提取不到文本"}, ensure_ascii=False)
    return json.dumps(
        {
            "file": path.name,
            "chars": len(text),
            "lines": len(text.splitlines()),
            "need_stepwise": len(text) > 6000,
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    from fastmcp import settings

    # fastmcp 3.2.4：run 的签名是 (transport, show_banner, transport_kwargs)，
    # 监听地址与端口通过全局 settings 配置；streamable http 的传输名是 "http"
    settings.host = MCP_HOST  # 0.0.0.0 才能被虚拟机以外的机器连上
    settings.port = MCP_PORT
    print(f"MCP 服务监听 http://{settings.host}:{settings.port}/mcp")
    mcp.run(transport="http")
