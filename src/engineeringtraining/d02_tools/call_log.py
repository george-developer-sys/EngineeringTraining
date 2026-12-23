import datetime as dt

from langchain_core.messages import HumanMessage, ToolMessage

from engineeringtraining.config import LOG_DIR, get_llm
from engineeringtraining.d02_tools.my_tools import count_chapter_words, list_kb_files

MAX_ROUNDS = 5
TOOLS = {"count_chapter_words": count_chapter_words, "list_kb_files": list_kb_files}

llm = get_llm().bind_tools(list(TOOLS.values()))
lines: list[str] = []


def log(text: str) -> None:
    print(text)
    lines.append(text)


question = "先看看知识库里有哪些文件，然后告诉我《Runnable协议与链》这篇有多少字，并判断它要不要切片。"
messages: list = [HumanMessage(question)]
log(f"提问：{question}\n")

for round_no in range(1, MAX_ROUNDS + 1):
    reply = llm.invoke(messages)
    messages.append(reply)

    if not reply.tool_calls:
        log(f"[第 {round_no} 轮] 模型不再请求工具，给出最终答复：")
        log(reply.content.strip() or "(空)")
        break

    log(f"[第 {round_no} 轮] 模型请求调用 {len(reply.tool_calls)} 个工具：")
    for tc in reply.tool_calls:
        tool = TOOLS.get(tc["name"])
        if tool is None:
            result = f'{{"error": "未注册的工具 {tc["name"]}"}}'
        else:
            result = tool.invoke(tc).content
        log(f"  - {tc['name']}({tc['args']})")
        log(f"    -> {result}")
        messages.append(ToolMessage(tool_call_id=tc["id"], content=result))
else:
    log(f"[中止] 连续 {MAX_ROUNDS} 轮仍在请求工具，判定为循环，停止。")

# 把完整消息序列也留一份，答辩时可证明工具执行发生在本地而非模型侧
log("\n" + "=" * 70)
log("消息序列（type / 是否带 tool_calls）：")
for i, m in enumerate(messages):
    kind = type(m).__name__
    calls = getattr(m, "tool_calls", None)
    detail = f"tool_calls={[c['name'] for c in calls]}" if calls else (m.content or "")[:70].replace("\n", " ")
    log(f"  {i:2d}. {kind:12s} {detail}")

LOG_DIR.mkdir(parents=True, exist_ok=True)
path = LOG_DIR / "d02_call.log"
with path.open("a", encoding="utf-8") as f:
    f.write(f"\n===== {dt.datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
    f.write("\n".join(lines) + "\n")
print(f"\n调用日志已写入 → {path}")
