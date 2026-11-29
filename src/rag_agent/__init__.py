from rag_agent.search import create_cross_encoder_ranker


def main() -> None:
    """RAG 问答入口（`rag-agent` 命令执行这里）。"""
    from pymilvus import WeightedRanker

    from rag_agent.generator import generate
    from rag_agent.milvus import client, collection_name
    from rag_agent.search import hybrid_search

    if not client.has_collection(collection_name):
        print(
            f"向量库集合 {collection_name!r} 不存在，"
            "请先入库：uv run python src/rag_agent/ingestions.py"
        )
        return

    query = input("请输入你的问题: ").strip()  # 从命令行读问题
    if not query:
        print("问题不能为空")
        return

    ranker = create_cross_encoder_ranker(query)
    hits = hybrid_search(query, ranker)        # ① 检索
    answer = generate(query, hits)             # ② 生成
    print("\n" + answer)                       # ③ 输出答案


if __name__ == "__main__":
    main()
