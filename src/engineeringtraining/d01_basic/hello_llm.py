from engineeringtraining.config import get_llm

llm = get_llm()
print(llm.invoke("阐述说明什么是向量数据库和LangChain？其用途是什么？").content)