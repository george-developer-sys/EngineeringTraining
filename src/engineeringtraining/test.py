from pymilvus import MilvusClient

client = MilvusClient(uri="http://192.168.68.128:19530")
print(client.list_collections())