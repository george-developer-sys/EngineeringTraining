from pydantic import BaseModel
from engineeringtraining.config import get_llm


class Chapter(BaseModel):
    no: int
    title: str
    goal: str
    points: list[str]


class Outline(BaseModel):
    title: str
    chapters: list[Chapter]


def make_outline(topic: str, context: str) -> Outline:
    return get_llm().with_structured_output(Outline).invoke(
        f"为教师生成一份《{topic}》的讲义大纲。只允许依据【教材】规划章节与知识点，"
        f"章节数 3-5，每章 3-6 个要点。\n【教材】\n{context}",
    )
