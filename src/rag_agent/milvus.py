from dotenv import load_dotenv
from pymilvus import MilvusClient, DataType, Function, FunctionType
import os

load_dotenv()

client = MilvusClient(uri='http://localhost:19530')
collection_name = "collection_01"

def create_collection():
    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_field = True
    )
    # Schema field
    schema.add_field("id", DataType.VARCHAR, max_length=256, is_primary=True)
    schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("h2", DataType.VARCHAR, max_length=512)
    schema.add_field("source", DataType.VARCHAR, max_length=256)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
    schema.add_field("title", DataType.VARCHAR, max_length=512)
    schema.add_field("page", DataType.INT64)
    schema.add_field("content",
                     DataType.VARCHAR,
                     max_length=65535,
                     enable_analyzer=True,
                     analyze_params={"type": "english"})

    # Sparse Vector & Dense Vector
    bm25_function = Function(
        name="text_bm25_emb",
        input_field_names=["content"],
        output_field_names=["sparse_vector"],
        function_type=FunctionType.BM25
    )
    schema.add_function(bm25_function)

    text_embedding_function = Function(
        name="dashscope_embedding",
        function_type=FunctionType.TEXTEMBEDDING,
        input_field_names=["content"],
        output_field_names=["dense_vector"],
        params={
            "provider": "dashscope",
            "model_name": "text-embedding-v4",
            "dim": 1024
        }
    )
    schema.add_function(text_embedding_function)
    # Index
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )
    index_params.add_index(field_name="h2", index_type="INVERTED")

    client.create_collection(collection_name=collection_name,
                             schema=schema,
                             index_params=index_params
                             )

def create():
    if client.has_collection(collection_name):
        return
    create_collection()

def upsert(data):
    return client.upsert(collection_name=collection_name, data=data)

def list_documents():
    """返回知识库里所有文档的 doc_id（去重、排序）。"""
    rows = client.query(collection_name, filter='', output_fields=['doc_id'], limit=10000)
    return sorted({r['doc_id'] for r in rows})

if __name__ == "__main__":
    create()
    print(client.list_collections())