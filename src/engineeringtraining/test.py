from pymilvus import MilvusClient

from engineeringtraining.config import MILVUS_URI

print(MilvusClient(uri=MILVUS_URI).list_collections())
