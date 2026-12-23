import json

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from engineeringtraining.config import OUTPUT_DIR, get_llm

QUESTION = "从教材提取一个知识点：索引的B+树结构"


class KnowledgePoint(BaseModel):
    name: str = Field(description="知识点名称")
    definition: str = Field(description="教材中的定义原文或等义转述")
    difficulty: int = Field(ge=1, le=5, description="难度 1-5")


parser = PydanticOutputParser(pydantic_object=KnowledgePoint)

# ---------- 写法 A：schema 写进 prompt，模型输出文本，再用 parser 解析 ----------
prompt_a = ChatPromptTemplate.from_messages(
    [
        ("system", "只输出 JSON，不要解释，不要包裹代码围栏。\n{format_instructions}"),
        ("human", "{question}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

chain_a = prompt_a | get_llm() | parser

raw_text = (prompt_a | get_llm()).invoke({"question": QUESTION}).content
item_a = chain_a.invoke({"question": QUESTION})

print("=" * 60)
print("写法 A：Prompt 注入 schema + PydanticOutputParser")
print("=" * 60)
print("[模型原始输出]")
print(raw_text.strip())
print("\n[parser 解析结果]")
print(item_a.model_dump_json(indent=2))

# ---------- 写法 B：原生 Function Calling ----------
item_b = get_llm().with_structured_output(KnowledgePoint).invoke(QUESTION)

print("\n" + "=" * 60)
print("写法 B：with_structured_output（原生工具调用）")
print("=" * 60)
print(item_b.model_dump_json(indent=2))

# ---------- 两者差异 ----------
print("\n" + "=" * 60)
print("两种写法的区别")
print("=" * 60)
print(f"  A 走文本通道：schema 靠 prompt 约束，需要 parser 兜住格式；模型输出被截断或加寒暄就会抛 ParseException")
print(f"  B 走 tool_calls 通道：由服务端强制约束参数，几乎不需要额外解析，但不能自定义 prompt")
print(f"  两者都产出 KnowledgePoint：A={item_a.name!r}  B={item_b.name!r}")

records = {
    "question": QUESTION,
    "raw_model_text": raw_text.strip(),
    "via_parser": item_a.model_dump(),
    "via_function_calling": item_b.model_dump(),
}
out = OUTPUT_DIR / "d02_structured_output_sample.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n已保存结构化输出示例 → {out}")
