"""核心函数单元测试：异常分层、来源注册表、去重、markdown 解析。

全部离线可跑（不请求大模型与向量库），因此可以频繁执行。
运行：python -m engineeringtraining.eval.test_guard
"""

import json
import re
import sys
import traceback
from pathlib import Path

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append((name, detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  | {detail}" if detail and not cond else ""))


class FakeDoc:
    def __init__(self, text, **meta):
        self.page_content = text
        self.metadata = {"source": meta.get("source", "x.pdf"), "page": meta.get("page", -1),
                         "fmt": meta.get("fmt", "pdf"), "doc_id": meta.get("doc_id", "d1"),
                         "path": meta.get("path", "x.pdf"), "url": meta.get("url", "")}


# ---------- 1. 异常分层 ----------
from engineeringtraining.guard.exceptions import (
    ConfigError, DataError, EmptyRetrieval, ModelError, ParseError, RetrievalError, SEVERITY, describe)

check("ModelError 标记为可重试", ModelError.retryable is True)
check("ConfigError 不可重试", ConfigError.retryable is False)
check("EmptyRetrieval 不计缺陷", describe(EmptyRetrieval())[ "counts_as_defect"] is False)
check("EmptyRetrieval 日志级别 INFO", describe(EmptyRetrieval())["level"] == "INFO")
check("ParseError 计入缺陷", describe(ParseError("x"))["counts_as_defect"] is True)
check("每类异常都有用户话术", all(getattr(e, "user_message", "") for e in
      (ConfigError, DataError, RetrievalError, ModelError, ParseError)))
check("SEVERITY 覆盖全部分子类", set(SEVERITY) >= {ConfigError, DataError, RetrievalError,
      EmptyRetrieval, ModelError, ParseError})

from engineeringtraining.guard.retry import resilient

calls = {"n": 0}


@resilient(retries=3, base_delay=0.01)
def flaky():
    calls["n"] += 1
    if calls["n"] < 3:
        raise ParseError("结构缺段")
    return "ok"


check("解析失败会重试并最终成功", flaky() == "ok" and calls["n"] == 3, f"实际调用 {calls['n']} 次")


@resilient(retries=2, base_delay=0.01)
def always_bad():
    raise ParseError("一直失败")


try:
    always_bad()
    check("重试用尽后上抛", False)
except ParseError:
    check("重试用尽后上抛", True)

from engineeringtraining.guard.retry import guard


@guard
def boom():
    raise DataError("文件不存在")


ok, val, info = boom()
check("guard 把业务异常转成结构化结果", ok is False and val is None and info["type"] == "DataError")
check("guard 保留用户话术", "资料读取失败" in info["user_message"], info.get("user_message"))


@guard
def weird():
    raise ZeroDivisionError("unexpected")


ok, val, info = weird()
check("未预期异常也被兜住", ok is False and info["type"] == "ZeroDivisionError")

# ---------- 2. 来源注册表 ----------
from engineeringtraining.export.citation import SourceRegistry

reg = SourceRegistry()
a = FakeDoc("A", source="教材.pdf", page=3)
b = FakeDoc("B", source="教材.pdf", page=3)
c = FakeDoc("C", source="教材.pdf", page=7)
d = FakeDoc("D", source="笔记.md", page=-1)
e = FakeDoc("E", source="某网页", url="https://example.com/a")
n1, n2, n3, n4, n5 = reg.register(a), reg.register(b), reg.register(c), reg.register(d), reg.register(e)
check("同文件同页复用编号", n1 == n2 == 1, f"{n1} vs {n2}")
check("同文件不同页算不同来源", n3 == 2, f"{n3}")
check("非分页来源不带页码", n4 == 3)
check("带 url 的来源归为 web", reg.items[n5 - 1]["kind"] == "web")
rendered = reg.render()
check("参考来源分本地/网络两节", "本地教材" in rendered and "网络来源" in rendered)
check("本地条目带页码", "第3页" in rendered and "第7页" in rendered, rendered[:120])
check("非分页条目不写页码", "《笔记.md》（" in rendered or "[4] 《笔记.md》" in rendered, rendered)
check("网络条目带检索日期", "检索于" in rendered and "https://example.com/a" in rendered)

# ---------- 3. 去重 ----------
from engineeringtraining.rag.store import dedupe

x = FakeDoc("甲" * 200 + "尾部标识XYZ")
y = FakeDoc("开头abc" + "乙" * 190 + "甲" * 60)  # 首 100 字与 x 重叠区不同，应保留
z = FakeDoc("甲" * 200 + "尾部标识XYZ" + "多余")  # 首 100 字与 x 完全相同 → 视为重叠块
kept = dedupe([x, y, z])
check("完全重叠的块被去掉", len(kept) == 2, f"保留 {len(kept)}")
check("不重叠的块保留", y in kept)

long1, long2 = FakeDoc("内" * 4000), FakeDoc("容" * 4000)
kept2 = dedupe([long1, long2], max_chars=3000)
check("上下文按 max_chars 截断", len(kept2) == 1, f"{len(kept2)} 块")
check("空输入不报错", dedupe([]) == [])

# ---------- 4. Markdown → Word ----------
from engineeringtraining.export.md2docx import md_to_docx

tmp = Path("_test_out.docx")
md = """# 标题一

## 二级

正文 **加粗** 与 `代码` 混排。

- 无序项
1. 有序项

| A | B |
|---|---|
| 1 | 2 |
| 3 |

```bash
echo hi
```

> 引用行
"""
doc = md_to_docx(md, tmp)
back_txt = "\n".join(p.text for p in doc.paragraphs)
check("行内代码反引号被剥离", "`代码`" not in back_txt and "代码" in back_txt)
check("加粗标记被剥离", "**加粗**" not in back_txt and "加粗" in back_txt)
check("标题不残留井号", not re.search(r"^#{1,6}\s", back_txt, re.M))
check("表格列数不齐时补齐", len(doc.tables) == 1 and len(doc.tables[0].columns) == 2)
check("引用块内容保留", "引用行" in back_txt)
tmp.unlink(missing_ok=True)

# ---------- 5. 切片器 ----------
from engineeringtraining.rag.splitter import SEPARATORS, make_splitter, validate_probes

docs = [FakeDoc("# 标题\n\n第一段内容。\n\n## 二级\n第二段内容。"), FakeDoc("第三段" * 100)]
chunks = make_splitter(50, 10).split_documents(docs)
check("切片产生多块", len(chunks) > 1, f"{len(chunks)}")
check("metadata 被继承", all(c.metadata.get("source") for c in chunks))
check("中文分隔符链含句读", "。" in SEPARATORS and "，" in SEPARATORS)
kept_p, dropped_p = validate_probes([FakeDoc("Milvus 与 chunk_size 的定义是……")])
check("语料外的探针词被剔除", "Milvus" in kept_p and "Redis" not in kept_p, str(kept_p))

# ---------- 6. Skill 注册表 ----------
from engineeringtraining.skills.registry import REQUIRED_SECTIONS, SKILLS_DIR, load_all

skills = load_all()
check("五个 Skill 全部加载", len(skills) == 5, f"{list(skills)}")
check("Skill 目录指向包内而非 CWD", SKILLS_DIR == Path(__file__).resolve().parents[1] / "skills", str(SKILLS_DIR))
for name, s in skills.items():
    check(f"{name} 四段结构完整", not s["missing_sections"], f"缺 {s['missing_sections']}")
    check(f"{name} 有 description", len(s.get("description", "")) > 10)
check("REQUIRED_SECTIONS 被 registry 检查", set(REQUIRED_SECTIONS) == {"前置条件", "执行步骤", "约束", "输出结构"})

# ---------- 汇总 ----------
print("\n" + "=" * 60)
print(f"通过 {len(PASS)} / {len(PASS) + len(FAIL)}")
if FAIL:
    print("失败项：")
    for n, d in FAIL:
        print(f"  - {n}  {d}")
    sys.exit(1)
print("全部通过")
