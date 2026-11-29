from pymilvus import AnnSearchRequest, WeightedRanker, FunctionType, Function
from rag_agent.milvus import client, collection_name

def hybrid_search(query, ranker):
    client.load_collection(collection_name)

    dense_request = AnnSearchRequest(
        data=[query],
        anns_field="dense_vector",
        param={},
        limit=10,
    )
    sparse_request = AnnSearchRequest(
        data=[query],
        anns_field="sparse_vector",
        param={},
        limit=10
    )
    reqs = [dense_request, sparse_request]

    result = client.hybrid_search(
        collection_name=collection_name,
        reqs=reqs,
        ranker=ranker,
        limit=5,
        output_fields=["h2", "content", "source"]
    )
    return result[0]

def create_cross_encoder_ranker(query): #绑定唯一query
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
