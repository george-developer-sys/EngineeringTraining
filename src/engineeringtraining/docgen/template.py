"""长文档的固定骨架与结构校验基准。

改这里就等于改模板：generate.py 会按 REQUIRED_SECTIONS 检查成品是否缺段。
"""

# 成品必须出现的段落（缺一即视为结构失控）
REQUIRED_SECTIONS = ["# ", "## 引言", "## 参考来源"]

# 每章必须出现的小节
CHAPTER_SUBSECTIONS = ["### 知识讲解", "### 典型案例", "### 本节小结"]

OUTLINE_SCHEMA_DESC = """输出 JSON：
{"title": str, "chapters": [{"no": int, "title": str, "goal": str, "points": [str]}]}"""
