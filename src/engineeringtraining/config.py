import os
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


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ["LLM_MODEL"],
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        temperature=temperature,
        timeout=60,
        max_retries=2,
    )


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
COLLECTION = os.environ.get("MILVUS_COLLECTION", "course_kb")
