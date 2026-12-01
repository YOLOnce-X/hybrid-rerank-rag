from pymilvus import AnnSearchRequest, FunctionType, Function
from rag_agent.milvus import client, collection_name
import re

# 去除无效字符
def sanitizer(s: str) -> str:
    return re.sub(r'[\ud800-\udfff]', '', s) #清洗过后的string字符串

def hybrid_search(query, ranker, filter_expr=None):
    client.load_collection(collection_name)
    query = sanitizer(query)

    dense_request = AnnSearchRequest(
        data=[query],
        anns_field="dense_vector",
        param={},
        limit=10,
        filter=filter_expr
    )
    sparse_request = AnnSearchRequest(
        data=[query],
        anns_field="sparse_vector",
        param={},
        limit=10,
        filter=filter_expr
    )
    reqs = [dense_request, sparse_request]

    result = client.hybrid_search(
        collection_name=collection_name,
        reqs=reqs,
        ranker=ranker,
        limit=5,
        output_fields=["doc_id", "title", "h2", "content", "source"]
    )
    return result[0]

# 用gte-rerank-v2进行rerank精排
def create_cross_encoder_ranker(query): #绑定唯一query
    query = sanitizer(query)
    return Function(
        name="dashscope_reranker",
        input_field_names=["content"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",
            "provider": "ali",
            "model_name": "gte-rerank-v2",
            "queries": [query],
            "max_client_batch": 5
        }
    )