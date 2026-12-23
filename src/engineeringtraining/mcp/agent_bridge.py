"""把 MCP 服务端的工具接入 LangChain Agent（D5 交付物：服务接入）。

第 6 天的 Skill 执行会复用 load_mcp_tools()，所以这里做成可导入的模块，
而不是一个跑完就退出的脚本。
"""

import asyncio

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from engineeringtraining.config import MCP_SERVER_URL, get_llm

SERVERS = {"teaching": {"transport": "streamable_http", "url": MCP_SERVER_URL}}


async def load_mcp_tools():
    client = MultiServerMCPClient(SERVERS)
    return await client.get_tools()


async def ask(question: str, max_rounds: int = 6) -> str:
    tools = await load_mcp_tools()
    agent = create_agent(get_llm(), tools)
    out = await agent.ainvoke({"messages": [("user", question)]})
    # 记录完整往返，便于确认工具确实被调用而不是模型凭空作答
    for m in out["messages"]:
        for tc in getattr(m, "tool_calls", []) or []:
            print(f"  [agent] 调用 {tc['name']}({tc['args']})")
    return out["messages"][-1].content


QUESTIONS = [
    "知识库里有哪些教材文件？《Runnable协议与链》大概多少字，需不需要分步生成？",
    "在 milvus 单实例docker配置说明 里，MinIO 是干什么用的？把命中的原文段落给我。",
]

if __name__ == "__main__":
    async def run() -> None:
        tools = await load_mcp_tools()
        print(f"已接入 MCP 工具 {len(tools)} 个：{[t.name for t in tools]}\n")
        for q in QUESTIONS:
            print("=" * 72)
            print(f"Q: {q}")
            print(f"A: {await ask(q)}")
            print()

    asyncio.run(run())
