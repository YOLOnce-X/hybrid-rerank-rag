def main() -> None:
    """RAG 问答入口（`rag-agent` 命令执行这里）。"""
    from rag_agent.generator import generate, summarize_history
    from rag_agent.milvus import client, collection_name, list_documents
    from rag_agent.search import hybrid_search, create_cross_encoder_ranker

    if not client.has_collection(collection_name):
        print(
            f"向量库集合 {collection_name!r} 不存在，"
            "请先入库：uv run python src/rag_agent/ingestions.py"
        )
        return

    # ① 选择文档（一轮会话固定在一个范围）
    docs = list_documents()
    print("知识库文档：")
    for i, d in enumerate(docs, 1):
        print(f"  {i}. {d}")
    choice = input("选择文档编号（回车=全部）: ").strip()

    filter_expr = None
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(docs):
            filter_expr = f'doc_id == "{docs[idx]}"'

    # ② 多轮对话状态
    summary = ""  # 滚动摘要
    recent = []  # 最近几轮 [(q, a), ...]
    WINDOW, BATCH = 10, 5  # 窗口 10 轮，每次压 5 轮

    while True:
        query = input("请输入你的问题，对话过程中输入'exit'即可退出：").strip()
        if query.lower() == "exit":
            print("下次再见👋！")
            break

        ranker = create_cross_encoder_ranker(query)
        hits = hybrid_search(query, ranker, filter_expr)        # ① 检索
        answer = generate(query, hits, summary, recent)         # ② 生成（结合summary）
        answer = answer.encode("utf-8", "ignore").decode("utf-8")  # 存前清洗
        print("\n" + answer)                       # ③ 输出答案

        # ④ 更新历史 + 超窗口压缩
        recent.append((query, answer))
        if len(recent) > WINDOW:
            summary = summarize_history(summary, recent[:BATCH])
            recent = recent[BATCH:]


if __name__ == "__main__":
    main()
