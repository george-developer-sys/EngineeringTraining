from engineeringtraining.config import get_llm

llm = get_llm()
print(llm.invoke("用一句话解释什么是 RAG。").content)