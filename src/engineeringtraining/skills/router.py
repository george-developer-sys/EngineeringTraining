"""Skill 路由：判断用户请求属于哪个技能，并检查前置条件是否齐备。

路由用结构化输出而不是关键词匹配：关键词匹配处理不了"帮我出个题"这种没有主题的说法，
而技能本身要求"缺失前置条件必须先追问"，所以路由阶段就要把缺失项识别出来。
"""

from pydantic import BaseModel, Field

from engineeringtraining.config import get_llm
from engineeringtraining.skills.registry import catalog, load_all

MIN_CONFIDENCE = 60


class RouteResult(BaseModel):
    skill: str = Field(description="命中的 Skill 名称，无法匹配时填 none")
    confidence: int = Field(ge=0, le=100, description="把握度")
    reason: str = Field(description="判定依据，须引用用户原话中的词")
    topic: str = Field(default="", description="从请求中提取的主题/章节，没有则留空")
    missing_slots: list[str] = Field(default_factory=list, description="缺失的前置条件参数名")


def route(user_input: str) -> RouteResult:
    return get_llm().with_structured_output(RouteResult).invoke(
        f"可选技能清单：\n{catalog()}\n\n"
        f"用户请求：{user_input}\n\n"
        "规则：\n"
        "1. 只选一个最匹配的技能；把握度低于 60 或明显不属于以上技能时，skill 填 none。\n"
        "2. 按各技能 SKILL.md 的前置条件检查用户请求，把缺失的参数名写进 missing_slots（如 ['课时长度']）。\n"
        "3. topic 提取用户想覆盖的章节或主题原文，不要自行扩写。"
    )


def dispatch(user_input: str) -> tuple[RouteResult, str | None]:
    """返回 (路由结果, 需要向用户追问的话术)。追问话术为 None 表示可以直接执行。"""
    r = route(user_input)
    if r.skill == "none" or r.confidence < MIN_CONFIDENCE:
        return r, "这个需求不在我已有的技能范围内（我可做：讲义、知识点提取、试卷、教案）。请说明要生成哪一类。"
    if r.missing_slots:
        return r, "开始之前需要补充：" + "、".join(r.missing_slots) + "。"
    if not r.topic:
        return r, "请给出具体章节或主题，否则我无法检索教材。"
    return r, None


if __name__ == "__main__":
    probes = [
        "按第三章的知识点生成一份课堂测验",
        "把 Milvus 的存算分离整理成一份讲义",
        "列一下 Docker 数据卷的考点",
        "给我写个教案",                       # 缺课时/对象，应触发追问
        "今天下午天气怎么样",                  # 应路由到 none
        "帮我把这份简历改一下",                # 应路由到 none
    ]
    print(f"已加载技能：{list(load_all())}\n")
    for p in probes:
        r, ask = dispatch(p)
        flag = "追问" if ask else "执行"
        print(f"  {flag}  {p}")
        print(f"        skill={r.skill} conf={r.confidence} topic={r.topic!r} missing={r.missing_slots}")
        print(f"        依据：{r.reason[:70]}")
        if ask:
            print(f"        → 回复：{ask}")
        print()
