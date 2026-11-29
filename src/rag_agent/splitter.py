from pathlib import Path
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]

def split_markdown(md: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> list:
    """标题切分 + 长度二次切分 + 过滤空段。"""
    docs = MarkdownHeaderTextSplitter(_HEADERS, strip_headers=False).split_text(md)
    docs = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    ).split_documents(docs)
    return [d for d in docs if len(d.page_content.strip()) >= 50]

if __name__ == "__main__":
    md_path = Path(__file__).resolve().parents[2] / "resources" / "ReAct.md"
    docs = split_markdown(md_path.read_text(encoding="utf-8"))
    print(docs[0].model_dump_json(indent=2))
    print(f"切分成了 {len(docs)} 份")

