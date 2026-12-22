import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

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
        # 关键：第三方 OpenAI 兼容端点不支持 langchain 默认的 tiktoken 预切分
        check_embedding_ctx_length=False,
    )

MILVUS_URI = os.environ["MILVUS_URI"]
COLLECTION = os.environ.get("MILVUS_COLLECTION", "course_kb")