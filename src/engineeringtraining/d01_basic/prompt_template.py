from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from engineeringtraining.config import get_llm

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是高校教学助理。面向{audience}，用不超过{max_words}字解释：{topic}"),
    ("human", "{question}"),
])

chain = prompt | get_llm() | StrOutputParser()
print(chain.invoke({
    "audience": "软件工程大三学生",
    "max_words": 120,
    "topic": "向量数据库",
    "question": "为什么教材切片要设置 overlap？",
}))