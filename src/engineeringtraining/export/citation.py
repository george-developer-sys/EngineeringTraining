"""来源注册表：让全文的来源编号唯一且可反查。

为什么必须是全局的：每章各自检索 Top-6，若每章独立编号，第 1 章的 [2] 和第 3 章的 [2]
指向不同文件，文末参考来源就永远对不上正文——这是 D8 溯源最容易做错的地方。
"""

import datetime as dt
from dataclasses import dataclass, field


@dataclass
class SourceRegistry:
    items: list[dict] = field(default_factory=list)
    _index: dict = field(default_factory=dict, repr=False)
    retrieved_on: str = field(default_factory=lambda: dt.date.today().isoformat())

    def register(self, doc) -> int:
        """按 (文件名, 页码) 去重登记，返回从 1 开始的编号。同一文件不同页算不同来源。"""
        md = doc.metadata
        source = md.get("source", "未知来源")
        page = md.get("page", -1)
        page = int(page) if page is not None else -1
        key = (source, page)
        if key in self._index:
            return self._index[key]
        self.items.append(
            {
                "source": source,
                "page": page,
                "kind": "web" if md.get("url") else "local",
                "url": md.get("url", ""),
                "fmt": md.get("fmt", ""),
                "path": md.get("path", source),
            }
        )
        n = len(self.items)
        self._index[key] = n
        return n

    def label(self, n: int) -> str:
        return f"[{n}]"

    def render(self) -> str:
        """生成文末参考来源。本地教材与网络来源分两类列出（方案 D8 任务②要求区分）。"""
        local = [(i, s) for i, s in enumerate(self.items, 1) if s["kind"] == "local"]
        web = [(i, s) for i, s in enumerate(self.items, 1) if s["kind"] == "web"]
        lines = []
        if local:
            lines.append("### 本地教材")
            for i, s in local:
                pg = f" 第{s['page']}页" if s["page"] >= 0 else ""
                lines.append(f"[{i}] 《{s['source']}》{pg}（{s['fmt']}，路径 `{s['path']}`）")
        if web:
            lines.append("")
            lines.append("### 网络来源")
            for i, s in web:
                lines.append(f"[{i}] {s['source']}，{s['url']}（检索于 {self.retrieved_on}）")
        return "\n".join(lines)

    def to_dict(self) -> list[dict]:
        return [dict(n=n, **s) for n, s in enumerate(self.items, 1)]
