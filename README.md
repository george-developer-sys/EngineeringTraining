# 教学辅助 Agent

安徽工业大学软件工程专业企业项目实训项目 —— 面向高校教师备课与命题场景的智能助手。

链路：**知识库 → 检索 → 编排 → 生成 → 交付**。教材经加载/切片/嵌入后存入 Milvus，
Agent 按 Skill 规范路由业务流程，产出标准 Markdown 并导出为带来源标注的 Word 文档。

## 环境要求

- Python 3.12（`requires-python = ">=3.12,<3.13"`）
- Milvus 单机版（Docker Compose，`docker compose up -d` 后等三个容器都变 `healthy`）
- 大模型 API：老师下发的统一网关（硅基流动），对话与嵌入共用一把 Key

## 快速开始

```bash
uv sync                                  # 按 uv.lock 复现环境
cp .env.example .env                     # 填入自己的密钥
uv pip freeze > requirements.txt         # 或用 Git Bash 生成锁定文件
python -m engineeringtraining.test       # 冒烟：确认能连上 Milvus
```

## 目录结构

| 路径 | 说明 |
|---|---|
| `src/engineeringtraining/config.py` | 统一读取 `.env`，提供 `get_llm()` / `get_embeddings()` |
| `d01_basic/` | 最小 LLM 调用与变量化提示词 |
| `rag/` | 文档加载、切片、入 Milvus、检索问答链 |
| `mcp/` | FastMCP 服务与 Agent 接入 |
| `skills/` | 各业务的 `SKILL.md` 与路由 |
| `docgen/` `export/` | 长文档分步生成、Markdown 转 Word 与溯源 |
| `guard/` `eval/` | 异常兜底与评测集 |
| `docs/` | 五类工程文档（交付物） |

## 依赖说明

`pyproject.toml` 声明直接依赖，`uv.lock` 锁定完整依赖树，`requirements.txt` 由锁定结果导出。
其中 `fastmcp==3.2.4` / `mcp<2` / `langchain-mcp-adapters>=0.3,<0.4` 三者版本互相制约，
不要单独升级，原因见 [实训D1-D9任务与操作步骤.md](实训D1-D9任务与操作步骤.md) §6。
