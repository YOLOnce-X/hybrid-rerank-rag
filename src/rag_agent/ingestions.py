from rag_agent.splitter import split_markdown
from rag_agent.milvus import upsert, create
from pathlib import Path

def ingestion_markdown(md_path: str | Path) -> int:
    """读取 Markdown → 切分 → 向量化入库，返回入库条数。

    会自动确保集合存在（幂等），因此可直接作为库函数调用。
    """
    create()  # 确保集合已创建（已存在时直接返回）
    md = Path(md_path).read_text(encoding="utf-8")
    docs = split_markdown(md)
    doc_id = Path(md_path).name
    data = [
        {
            "id": f"{doc_id}#{i}",
            "doc_id": doc_id,
            "title": Path(md_path).stem,
            "page": 0,
            "h2": doc.metadata.get("h2", ""),
            "content": doc.page_content,
            "source": Path(md_path).name
        }
        for i, doc in enumerate(docs)
    ]
    # 分批 insert，每批最多 10 条（DashScope embedding 批量上限）
    BATCH = 10
    for i in range(0, len(data), BATCH):
        upsert(data[i:i + BATCH])
    return len(data)

def ingestion_directory(dir_path):
    total = 0
    for f in sorted(Path(dir_path).glob("*.md")):  # 遍历所有 .md
        total += ingestion_markdown(f)
    return total

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    n = ingestion_directory(PROJECT_ROOT / "resources")
    print(f"已入库 {n} 条 chunk")