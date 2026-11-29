import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

DeepSeek_API = os.getenv("DEEPSEEK_API_KEY")
DeepSeek_Base_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

model = ChatOpenAI(
    model="deepseek-chat",
    api_key=DeepSeek_API,
    base_url=DeepSeek_Base_URL,
)

def build_prompt(query: str, hits: list[dict]) -> str:
    context = "\n\n".join(hit["entity"]["content"] for hit in hits)
    return f"""你是问答助手，请仅根据下面的【资料】回答用户的问题。
如果【资料】中没有足够的信息，请如实回答"资料中未找到相关信息"，不要编造。

【资料】
{context}

【问题】
{query}

【回答】"""

def generate(query: str, hits: list[dict]) -> str:
    """接收 query + 检索结果，调 DeepSeek 生成答案。"""
    prompt = build_prompt(query, hits)
    resp = model.invoke(prompt)          # 返回 AIMessage 对象
    return resp.content

if __name__ == "__main__":
    # 只测 generate 函数，用假数据
    fake_hits = [{"entity": {"content": "ReAct 是 reasoning + acting 的框架"}}]
    print(generate("ReAct是什么", fake_hits))