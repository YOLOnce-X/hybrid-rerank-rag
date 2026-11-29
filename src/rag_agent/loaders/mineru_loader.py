import os
from pathlib import Path

from dotenv import load_dotenv
from mineru import MinerU

load_dotenv()

# 本文件在 src/rag_agent/loaders/ 下，往上 3 级是项目根 RAG_Agent/
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def extract_pdf_to_markdown(
    pdf_path: str | Path,
    md_path: str | Path | None = None,
) -> str:
    """用 MinerU 解析 PDF 并保存为 markdown，返回 markdown 路径。

    Args:
        pdf_path: PDF 文件路径。
        md_path: 输出 markdown 路径；缺省时与 PDF 同目录、同名、.md 后缀。

    Returns:
        生成的 markdown 文件路径字符串。
    """
    client = MinerU(os.getenv("MINERU_TOKEN"))
    result = client.extract(str(pdf_path))

    if md_path is None:
        md_path = Path(pdf_path).with_suffix(".md")

    result.save_markdown(str(md_path), with_images=False)
    return str(md_path)


if __name__ == "__main__":
    pdf = PROJECT_ROOT / "resources" / "ReAct.pdf"
    md = PROJECT_ROOT / "resources" / "ReAct.md"
    output = extract_pdf_to_markdown(pdf, md)
    print(f"已解析并保存: {output}")
