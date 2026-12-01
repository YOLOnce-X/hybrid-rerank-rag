import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from rag_agent.search import sanitizer

load_dotenv()

DeepSeek_API = os.getenv("DEEPSEEK_API_KEY")
DeepSeek_Base_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

model = ChatOpenAI(
    model="deepseek-chat",
    api_key=DeepSeek_API,
    base_url=DeepSeek_Base_URL,
)

def summarize_history(summary: str, turns: list) -> str:
    """把旧对话压缩进滚动摘要。"""
    summary = sanitizer(summary)
    turns = [(sanitizer(q), sanitizer(a)) for q, a in turns]

    text = "\n".join(f"用户：{q}\n助手：{a}" for q, a in turns)
    prompt = f"""你是对话摘要器，把下面的旧对话合并进已有摘要，保留关键信息
（主题、结论、专有名词、未解决事项），丢弃寒暄细节，摘要控制在 300 字内。

已有摘要：
{summary or "（无）"}

新对话：
{text}

输出合并后的摘要："""
    return sanitizer(model.invoke(prompt).content) # 返回前再清洗一次，防止摘要本身带坏字符
# 拼接提示词
def build_prompt(query: str, hits: list[dict], summary: str = "", recent_history: list[tuple[str, str]] | None = None) -> str:
    recent_history = recent_history or []
    context = "\n\n".join(sanitizer(hit["entity"]["content"]) for hit in hits)  # 清洗 content
    summary = sanitizer(summary)  # 清洗摘要
    recent_history = [(sanitizer(q), sanitizer(a)) for q, a in recent_history]  # 清洗历史
    query = sanitizer(query)

    history = ""
    if summary:
        history += f"【历史摘要】\n{summary}\n\n"
    if recent_history:
        turns = "\n".join(f"用户：{q}\n助手：{a}" for q, a in recent_history)
        history += f"【最近对话】\n{turns}\n\n"
    return f"""你是问答助手，请仅根据下面的【资料】回答用户的问题。
如果【资料】中没有足够的信息，请如实回答"资料中未找到相关信息"，不要编造。

【资料】
{context}

【问题】
{query}

【回答】"""

def generate(query: str, hits: list[dict], summary: str = "", recent_history: list[tuple[str, str]] | None = None) -> str:
    return model.invoke(build_prompt(query, hits, summary, recent_history)).content

if __name__ == "__main__":
    # 只测 generate 函数，用假数据
    fake_hits = [{"entity": {"content": "ReAct 是 reasoning + acting 的框架"}}]
    print(generate("ReAct是什么", fake_hits))