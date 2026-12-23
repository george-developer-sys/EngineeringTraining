import json
from pathlib import Path

from langchain_core.tools import tool

from engineeringtraining.config import DATA_DIR

TEXT_SUFFIXES = {".md", ".txt"}


@tool
def count_chapter_words(chapter_file: str) -> str:
    """统计 data/raw 下某个教材文本文件的字符数，用于判断该章节是否需要分步生成。

    Args:
        chapter_file: 文件名（可带或不带扩展名），必须位于知识库目录 data/raw 内
    """
    name = Path(chapter_file.strip()).name  # 只取文件名，挡住 ../ 目录穿越
    if not name:
        return json.dumps({"error": "文件名不能为空"}, ensure_ascii=False)

    candidates = [DATA_DIR / name, *(DATA_DIR / f"{Path(name).stem}{s}" for s in TEXT_SUFFIXES)]
    target = next((c for c in candidates if c.exists()), None)
    if target is None:
        return json.dumps(
            {"error": f"文件不存在: {chapter_file}", "available": list_kb_files_raw()},
            ensure_ascii=False,
        )
    if target.suffix.lower() not in TEXT_SUFFIXES:
        return json.dumps(
            {"error": f"{target.name} 不是纯文本，无法统计字数（支持 {sorted(TEXT_SUFFIXES)}）"},
            ensure_ascii=False,
        )

    text = target.read_text(encoding="utf-8", errors="ignore")
    return json.dumps(
        {
            "file": target.name,
            "chars": len(text),
            "lines": len(text.splitlines()),
            "need_chunking": len(text) > 1500,
        },
        ensure_ascii=False,
    )


@tool
def list_kb_files() -> str:
    """列出知识库目录 data/raw 下当前可用的教材文件及其字数，用于确认文件名是否正确。"""
    return json.dumps(list_kb_files_raw(), ensure_ascii=False)


KB_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".docx"}


def list_kb_files_raw() -> list[dict]:
    items = []
    if not DATA_DIR.exists():
        return items
    for p in sorted(DATA_DIR.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in KB_SUFFIXES:
            continue
        entry = {"file": p.name, "format": p.suffix.lstrip("."), "bytes": p.stat().st_size}
        if p.suffix.lower() in TEXT_SUFFIXES:
            entry["chars"] = len(p.read_text(encoding="utf-8", errors="ignore"))
        items.append(entry)
    return items


if __name__ == "__main__":
    available = list_kb_files_raw()
    print(f"知识库目录: {DATA_DIR}")
    print(f"共 {len(available)} 个文件:")
    for a in available:
        print("  -", a)

    text_files = [a["file"] for a in available if "chars" in a]
    print("\n[单工具调用测试] list_kb_files        ->")
    print(" ", list_kb_files.invoke({})[:200], "...")

    if text_files:
        print(f"\n[单工具调用测试] count_chapter_words({text_files[0]!r}) ->")
        print(" ", count_chapter_words.invoke({"chapter_file": text_files[0]}))
    else:
        print("\n[单工具调用测试] data/raw 下暂无 .md/.txt 文件，改测错误分支 ->")
        print(" ", count_chapter_words.invoke({"chapter_file": "不存在的章节.md"}))
