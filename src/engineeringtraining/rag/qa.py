from langchain.chains import RetrievalQA
from langchain_milvus import Milvus
from engineeringtraining.config import get_embeddings, get_llm, MILVUS_URI, COLLECTION

vs = Milvus(
    embedding_function=get_embeddings(), collection_name=COLLECTION,
    connection_args={"uri": MILVUS_URI}, vector_field="embedding",
    search_params={"metric_type": "COSINE", "params": {"ef": 64}},
)

qa = RetrievalQA.from_chain_type(
    llm=get_llm(), chain_type="stuff",
    retriever=vs.as_retriever(search_kwargs={"k": 4}),
    return_source_documents=True,
)
res = qa.invoke({"query": "数据库的三级模式是什么？"})
print(res["result"])
for d in res["source_documents"]:
    print("-", d.metadata["source"], d.page_content[:60])
