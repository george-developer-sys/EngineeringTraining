# MCP 服务与 Skill 定义文档

对应方案表3-2 序号 3（提交节点 D7）：每个 Skill 的用途、前置条件、执行步骤、约束；MCP 服务的入参与返回。

---

## 一、MCP 服务

| 项 | 值 |
|---|---|
| 服务名 | `teaching-tools` |
| 实现 | `fastmcp 3.2.4`（版本被依赖三角锁死，见 `实训D1-D9任务与操作步骤.md` §6） |
| 传输 | streamable HTTP，挂载点 `/mcp` |
| 监听 | `settings.host = 0.0.0.0`，`settings.port = 8000`（由 `.env` 的 `MCP_HOST` / `MCP_PORT` 覆盖） |
| 启动 | `python -m engineeringtraining.mcp.server` |
| 代码 | `src/engineeringtraining/mcp/server.py` |

### 工具清单（实测 `list_tools()` 返回 3 个）

#### 1. `list_textbooks`

| 项 | 内容 |
|---|---|
| 用途 | 返回 `data/raw` 下可用作教材的文件名、格式、字节大小 |
| 入参 | 无 |
| 返回 | `{"count": int, "files": [{"file","format","bytes"}]}` |
| 异常 | 目录不存在时返回 `{"count": 0, "files": []}` |
| 实测 | 返回全部教材文件（数量随语料变化） |

#### 2. `read_chapter`

| 项 | 内容 |
|---|---|
| 用途 | 按关键词从指定教材文件摘取命中段落，用于精确引用原文（弥补向量检索拿不到完整原文的问题） |
| 入参 | `file_name: string`（必填，可省略扩展名）；`keyword: string`（必填）；`max_paras: integer`（可选，默认 5，上限 20） |
| 返回 | `{"file","keyword","matched","returned","paragraphs": [...]}` |
| 异常返回 | ① `keyword` 为空 → `{"error":"keyword 不能为空"}`；② 文件不存在 → `{"error":..., "available":[全部文件名]}`；③ 提取不到文本（扫描件）→ `{"error":"... 提取不到文本（可能是扫描件）"}` |
| 实测 | 对 `milvus 单实例docker配置说明.pdf` 查 `MinIO` 命中 10 段，返回 5 段 |

**两个设计要点**

1. **PDF/DOCX 走 `rag.loaders` 提取文本再匹配**，不是 `read_text()`。直接把 PDF 当文本读只会得到二进制乱码，关键词永远命中不了。
2. 提取结果同样做 `NFKC` 归一化，并把查询词也归一化后才比对——否则 PDF 里的 `⽐` 与用户输入的 `比` 码位不同，匹配不上。

#### 3. `chapter_stats`

| 项 | 内容 |
|---|---|
| 用途 | 统计文件字符数/行数，给出是否需要分步生成的判断（供第 7 天长文档策略使用） |
| 入参 | `file_name: string`（必填） |
| 返回 | `{"file","chars","lines","need_stepwise"}`，阈值 6000 字 |
| 实测 | `Runnable协议与链.md` → 5797 字 / 187 行 / `need_stepwise=false` |

### 通用约定

- 所有返回值都是 **JSON 字符串**，`ensure_ascii=False` 保证中文可读。
- **错误也返回 JSON，不抛异常**。工具抛出去会中断 Agent 链路，模型拿不到反馈就会反复重试同一个错误调用。
- 文件名一律 `Path(name).name` 取基名，挡住 `../` 目录穿越。
- 找不到文件时在错误里带上 `available` 清单——实测这能让模型下一轮自我纠正，而不是继续编文件名。

### 跨机部署

服务跑在 Windows 本机时客户端用 `http://127.0.0.1:8000/mcp`。若挪到 Linux 虚拟机：

```bash
firewall-cmd --add-port=8000/tcp --permanent && firewall-cmd --reload
```

并把 `.env` 的 `MCP_SERVER_URL` 改成 `http://<虚拟机IP>:8000/mcp`。绑 `127.0.0.1` 时外部连不上。

---

## 二、Skill 定义

Skill = 一份写成文档的业务流程。目录结构：

```
src/engineeringtraining/skills/
├── lecture-note/SKILL.md
├── knowledge-extract/SKILL.md
├── exam-paper/SKILL.md
├── lesson-plan/SKILL.md
├── textbook-relayout/SKILL.md
├── registry.py     # 扫描 + frontmatter 解析
├── router.py       # 意图路由 + 前置条件检查
└── runner.py       # 执行：检索注入 + 结构校验
```

共 5 个 Skill。每个 `SKILL.md` 固定四段：**前置条件 / 执行步骤 / 约束 / 输出结构**。
`registry.REQUIRED_SECTIONS` 会检查缺段并在 `missing_sections` 里报警。

| Skill | 用途 | 关键前置条件 | 核心约束 |
|---|---|---|---|
| `lecture-note` | 生成结构化讲义 | 主题已知；检索 Top-6 有命中；超 6000 字转分步生成 | 技术细节只能来自检索；冲突双方都列并注明出处；纯 Markdown |
| `knowledge-extract` | 提取知识点清单 | 范围明确；命中非 0；用途（备课/复习）明确 | 定义可追溯文件名页码；难度须给理由；同义不拆条凑数 |
| `exam-paper` | 生成试卷+答案 | 章节明确；命中非 0；未指定配比则声明默认 | 分值合计必须 100；同一知识点不重复出题；干扰项须来自教材 |
| `lesson-plan` | 生成教案 | 课题+课时长度+授课对象齐备 | 时间段之和等于课时；目标动词可检验（禁"了解/掌握"）；1200–2000 字 |
| `textbook-relayout` | 把教材原文按认知梯度重排 | 必须拿到原文（粘贴或文件名+范围） | **逐字保留术语/数值/命令**，不得新增原文没有的知识点，缺失写"（原文未涉及）" |

### 路由与执行机制

1. `router.route()` 用 `with_structured_output(RouteResult)` 做意图判定，返回
   `skill / confidence / reason / topic / missing_slots`。
2. `router.dispatch()` 决定三种走向：直接执行、追问缺失参数、判定超范围。
   **是否追问由 frontmatter 声明决定**（`requires_topic` / `requires_extra`），不采信模型自报的
   `confidence`：换成老师下发的网关模型后，同一句“整理成一份讲义”被报 `confidence=0`，
   拿它当闸门会把全部正常请求拦掉。`missing_slots` 也只在已声明的 required 集合内生效。
3. `runner.run_skill()` 才是关键：**先由代码调用向量检索取 Top-8 并 dedupe，
   再把 SKILL.md 正文与检索资料一起注入 prompt**。
   SKILL.md 里写的"调用向量检索 Top-8"是给评审看的流程描述，模型本身无法执行工具——
   这一步由我们的代码完成，就是方案表2-7 所说"通过 Skill 整合 Function Calling"。
4. **渐进式加载**：技能正文只在路由命中后才注入，否则每次请求都要带上五份全文。

### 实测记录

路由测试 7 条（含 textbook-relayout 专项，`python -m engineeringtraining.skills.router`）：

| 输入 | 期望 | 实际 |
|---|---|---|
| 按第三章的知识点生成一份课堂测验 | exam-paper | exam-paper |
| 把 Milvus 的存算分离整理成一份讲义 | lecture-note | lecture-note |
| 列一下 Docker 数据卷的考点 | knowledge-extract | knowledge-extract |
| 给我写个教案 | 追问缺失参数 | 追问 `['主题或章节','课时长度']` |
| 今天下午天气怎么样 | none | none |
| 帮我把这份简历改一下 | none | none |
| 把这段 Docker 教材原文按认知顺序重新排一下 | textbook-relayout | textbook-relayout，并要求补原文 |

执行测试（`python -m engineeringtraining.skills.runner`）：

- `exam-paper` → 4933 字试卷，5 道单选全部落在教材真实事实（端口 19530、etcd 镜像 tag、
  MinIO 控制台 9001、`MILVUS_URL: milvus-standalone:19530`），每题带来源编号。
- `lecture-note` → 讲义含"教学目标/引言/核心内容"结构，句末标注 `[3][5]`。
