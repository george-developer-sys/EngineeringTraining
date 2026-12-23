import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# config.py 位于 src/engineeringtraining/ 下，上溯两级即项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOG_DIR = PROJECT_ROOT / "logs"
DOCS_DIR = PROJECT_ROOT / "docs"

# 显式指向项目根的 .env：裸 load_dotenv() 按当前工作目录查找，换种启动方式就读不到
load_dotenv(PROJECT_ROOT / ".env")


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    # 复用实例是关键：本机首个 HTTPS 请求要 ~42 秒才落到 IPv4（DNS 有 AAAA 记录
    # 但 IPv6 链路不通，每候选地址各白等 21 秒）。不缓存客户端就等于每次调用重付一次，
    # D4 调优实验曾被这一点拖到 15 分钟超时。批量脚本请统一走这里取实例。
    return ChatOpenAI(
        model=os.environ["LLM_MODEL"],
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        temperature=temperature,
        timeout=60,
        max_retries=2,
    )


@lru_cache(maxsize=2)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=os.environ["EMBED_MODEL"],
        api_key=os.environ["EMBED_API_KEY"],
        base_url=os.environ["EMBED_BASE_URL"],
        dimensions=int(os.environ["EMBED_DIM"]),
        # 第三方 OpenAI 兼容端点不接受 langchain 默认的 tiktoken 预切分请求，必须关闭
        check_embedding_ctx_length=False,
    )


MILVUS_URI = os.environ["MILVUS_URI"]
# 写进文档时一律用脱敏形式：方案 3.3.3 禁止把内网地址提交到仓库
MILVUS_URI_DISPLAY = re.sub(r"//[^/]+:", "//<虚拟机IP>:", MILVUS_URI)
COLLECTION = os.environ.get("MILVUS_COLLECTION", "course_kb")

# MCP 服务地址。本机跑服务用 127.0.0.1；放到虚拟机上时改成对应 IP 并放行端口
MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:8000/mcp")
MCP_HOST = os.environ.get("MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.environ.get("MCP_PORT", "8000"))
