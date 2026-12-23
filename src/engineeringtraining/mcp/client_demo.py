"""MCP 客户端冒烟：列服务清单 + 逐个调用，产出可直接贴进服务清单文档的原始输出。

先启动服务端：python -m engineeringtraining.mcp.server
"""

import asyncio
import json

from fastmcp import Client
from fastmcp.exceptions import ToolError

from engineeringtraining.config import MCP_SERVER_URL

CALLS = [
    ("list_textbooks", {}),
    ("chapter_stats", {"file_name": "Runnable协议与链"}),
    ("read_chapter", {"file_name": "milvus 单实例docker配置说明", "keyword": "MinIO"}),
    ("read_chapter", {"file_name": "不存在的教材.pdf", "keyword": "x"}),  # 故意测异常分支
]


async def main() -> None:
    print(f"连接：{MCP_SERVER_URL}\n")
    async with Client(MCP_SERVER_URL) as c:
        tools = await c.list_tools()
        print(f"--- 可用 MCP 服务列表（{len(tools)} 个）---")
        for t in tools:
            first = (t.description or "").strip().splitlines()
            print(f"  {t.name}")
            print(f"    说明：{first[0] if first else '—'}")
            props = (t.inputSchema or {}).get("properties", {})
            req = set((t.inputSchema or {}).get("required", []))
            for pname, p in props.items():
                print(f"    入参：{pname}: {p.get('type', '?')}{'（必填）' if pname in req else '（可选）'} "
                      f"{p.get('description', '')[:50]}")

        print("\n--- 逐个调用 ---")
        for name, args in CALLS:
            try:
                r = await c.call_tool(name, args)
                data = r.data if hasattr(r, "data") else r
                text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
                print(f"  {name}({args})")
                print(f"    -> {text[:220]}{'…' if len(text) > 220 else ''}")
            except ToolError as e:
                print(f"  {name}({args})\n    -> ToolError: {e}")
            except Exception as e:
                print(f"  {name}({args})\n    -> {type(e).__name__}: {e}")


if __name__ == "__main__":
    asyncio.run(main())
