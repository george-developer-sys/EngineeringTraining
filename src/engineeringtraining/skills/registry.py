"""Skill 注册表：扫描目录下的 SKILL.md，解析 frontmatter 与正文。

Skill 的本质是"把业务流程写成模型能读的文档"。路由命中后才把正文注入上下文——
如果每次都把四个技能的全文发给模型，token 会成倍膨胀且互相干扰，这就是渐进式加载。
"""

import os
import re
from pathlib import Path

# 默认取本包内的 skills/ 目录（与 registry.py 同级），可用环境变量覆盖到项目根
SKILLS_DIR = Path(os.environ.get("SKILLS_DIR", Path(__file__).resolve().parent))

REQUIRED_SECTIONS = ["前置条件", "执行步骤", "约束", "输出结构"]


def parse_skill(md: Path) -> dict:
    raw = md.read_text(encoding="utf-8")
    fm = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, re.S)
    meta = {}
    if fm:
        for line in fm.group(1).splitlines():
            if ":" in line and not line.strip().startswith("#"):
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip("\"'")
    meta.setdefault("name", md.parent.name)
    # 前置条件用 frontmatter 声明，交给代码判断而不是让模型自由裁量（见 router.dispatch）
    meta["requires_topic"] = meta.get("requires_topic", "true").lower() == "true"
    raw_extra = meta.get("requires_extra", "")
    meta["requires_extra"] = [x.strip() for x in raw_extra.strip().strip("[]").split(",") if x.strip()]
    meta["body"] = raw[fm.end():].strip() if fm else raw.strip()
    meta["path"] = str(md)
    # 缺段就报警：SKILL.md 少一段，模型就少一段可执行规范，评审时会被问住
    meta["missing_sections"] = [s for s in REQUIRED_SECTIONS if s not in meta["body"]]
    return meta


def load_all(refresh: bool = True) -> dict[str, dict]:
    if not SKILLS_DIR.exists():
        return {}
    out = {}
    for p in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        s = parse_skill(p)
        out[s["name"]] = s
    return out


def catalog() -> str:
    return "\n".join(
        f"- {s['name']}: {s.get('description', '（无 description）')}" for s in load_all().values()
    )


if __name__ == "__main__":
    print(f"Skill 目录：{SKILLS_DIR}\n")
    skills = load_all()
    if not skills:
        raise SystemExit("未找到任何 SKILL.md，请检查目录结构 skills/<名称>/SKILL.md")
    for name, s in skills.items():
        warn = f"  ⚠️ 缺段落 {s['missing_sections']}" if s["missing_sections"] else ""
        print(f"  {name:20s} v{s.get('version', '?'):6s} 正文 {len(s['body']):5d} 字{warn}")
        print(f"  {'':20s} {s.get('description', '')[:70]}")
