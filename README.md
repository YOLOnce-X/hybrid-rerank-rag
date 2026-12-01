# RAG Agent

基于 **Milvus Standalone** 的**多文档**检索增强生成（Retrieval-Augmented Generation）智能问答系统。支持 PDF 解析、切分、向量化入库，并通过**混合检索（稠密 + 稀疏）+ Rerank 精排 + 文档级过滤 + 多轮对话 + LLM** 实现基于文档的精准问答。

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)
![Version](https://img.shields.io/badge/Version-0.2.0-orange)

---

## ✨ 特性

- 📄 **多模态文档解析**：基于 MinerU 将 PDF 解析为结构化 Markdown，支持批量转换。
- ✂️ **智能切分**：标题层级切分 + 长度二次切分，过滤空段。
- 📚 **多文档知识库**：一次性入库多篇文档，每篇带唯一 `doc_id`，互不干扰。
- 🧮 **服务端自动向量化**：基于 Milvus Function 在服务端自动生成**稠密向量**（DashScope `text-embedding-v4`）与**稀疏向量**（BM25），无需手动调用 embedding。
- 🔍 **混合检索**：稠密语义检索 + 稀疏关键词检索，双路召回，兼顾语义与精确匹配。
- 🎯 **Rerank 精排**：召回候选后用 DashScope `gte-rerank-v2` 做相关性重排，显著提升 top 命中质量。
- 🗂️ **文档级过滤**：检索时可限定到某一篇文档（交互式选择），避免跨文档误命中。
- 🔁 **幂等入库**：基于稳定主键 + `upsert`，重复入库不会产生重复数据。
- 💬 **多轮对话**：支持连续追问，上下文贯穿多轮会话。
- 🧠 **历史压缩**：滑动窗口 + 滚动摘要，超阈值自动压缩老对话，控制 token 成本。
- 🤖 **LLM 生成**：基于 DeepSeek 大模型，检索结果 + 提示词生成答案，约束「不编造」。

---

## 🧰 技术栈

| 类别 | 技术 | 用途 |
|---|---|---|
| 向量数据库 | [Milvus](https://milvus.io)（Standalone，Docker 部署） | 向量存储与检索 |
| 向量客户端 | `pymilvus 3.x` | Milvus 交互 |
| 稠密向量 | DashScope `text-embedding-v4`（1024 维） | 语义向量化（服务端 Function） |
| 稀疏向量 | BM25（Milvus Function 内置） | 关键词检索 |
| Rerank | DashScope `gte-rerank-v2` | 召回后精排 |
| 大语言模型 | DeepSeek `deepseek-chat` | 答案生成 |
| 框架 | LangChain（text-splitters / openai） | 切分 + LLM 集成 |
| 文档解析 | MinerU | PDF → Markdown |

---

## 🏗️ 架构流程

```
【离线：知识入库】
PDF ──MinerU──> Markdown ──切分──> chunks ──Milvus Function──> 向量库（多文档，带 doc_id）
                (解析)      (LangChain)     (服务端 embedding：dense + sparse)

【在线：问答】
用户 query ──选择文档(可选)──> 混合检索 ──> 候选 ──Rerank 精排──> top-5 chunk ──拼 prompt + LLM──> 答案
            (文档级过滤)      (dense + sparse 双路)   (gte-rerank-v2)         (DeepSeek)
```

### 项目结构

```
src/rag_agent/
├── __init__.py            # main() 命令行入口（文档选择 + 多轮问答）
├── generator.py           # LLM 生成 + 历史摘要压缩（summarize_history）
├── ingestions.py          # 入库流程（多文档遍历 → upsert）
├── search.py              # 混合检索 + Rerank（create_cross_encoder_ranker）
├── splitter.py            # 文档切分
├── milvus.py              # 向量库（建表 / Function / upsert / list_documents）
└── loaders/
    └── mineru_loader.py   # PDF 解析（MinerU，批量转换）
```

---

## 🚀 快速开始

### 前置条件

- Python >= 3.12
- [Docker](https://www.docker.com/)（运行 Milvus Standalone）
- [uv](https://docs.astral.sh/uv/)（推荐，或用 pip）
- 阿里云百炼（DashScope）API Key
- DeepSeek API Key
- MinerU Token

### 1. 安装依赖

```bash
uv sync
```

### 2. 启动 Milvus Standalone

下载官方 docker-compose 配置并启动：

```bash
curl -L -o docker-compose.yaml \
  https://github.com/milvus-io/milvus/releases/download/v3.0.5/milvus-standalone-docker-compose.yaml
```

编辑 `docker-compose.yaml`，在 `standalone` 服务的 `environment:` 中加入 DashScope API Key（服务端 embedding 用）：

```yaml
    environment:
      # ... 其他变量 ...
      MILVUS_DASHSCOPE_API_KEY: <你的 DashScope Key>
```

启动并等待就绪：

```bash
docker compose up -d
docker compose ps        # 等 milvus-standalone 变成 healthy
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env`，填入你的密钥：

```bash
cp .env.example .env
```

| 变量 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek API Key（用于 LLM 生成） |
| `DEEPSEEK_BASE_URL` | （可选）DeepSeek 端点，默认 `https://api.deepseek.com` |
| `MINERU_TOKEN` | MinerU 文档解析 Token |

> 说明：稠密向量的 DashScope API Key 已配置在 **Milvus 容器**的 `MILVUS_DASHSCOPE_API_KEY`（见第 2 步），无需写入项目 `.env`。

### 4. 入库文档

将**你自己的 PDF** 放入 `resources/` 目录（仓库默认不含示例文档，请自备），然后依次执行：

```bash
# ① 解析 PDF → Markdown（批量）
uv run python src/rag_agent/loaders/mineru_loader.py

# ② 切分 + 向量化 + 入库（多文档，幂等）
uv run python src/rag_agent/ingestions.py
```

> 支持一次放入多篇 PDF，自动批量解析并入库；重复入库不会产生重复数据（upsert 幂等）。

### 5. 启动问答

```bash
uv run rag-agent
```

启动后先选择文档（编号 = 只搜该文档，回车 = 全库），然后即可**连续多轮提问**；输入 `exit` / `quit` 退出。

---

## 📖 使用说明

### 离线入库（多文档）

```python
from rag_agent.ingestions import ingestion_directory

ingestion_directory("resources/")
```

内部流程：遍历 Markdown → 切分 → 构造数据（含 `doc_id`/`title`）→ 分批 upsert（每批 10 条），由服务端 Function 自动生成 dense + sparse 向量。

### 在线检索 + 精排 + 文档过滤

```python
from rag_agent.search import hybrid_search, create_cross_encoder_ranker

query = "What is self-attention?"
ranker = create_cross_encoder_ranker(query)

# 全库检索
hits = hybrid_search(query, ranker)

# 只检索某篇文档
hits = hybrid_search(query, ranker, filter_expr='doc_id == "Attention is All You Need.md"')
```

### 生成答案

```python
from rag_agent.generator import generate

answer = generate(query, hits)
```

### 多轮对话 + 历史压缩

```python
from rag_agent.generator import generate, summarize_history

summary = ""          # 滚动摘要（老对话浓缩）
recent = []           # 最近几轮 [(query, answer), ...]

while True:
    query = input("你: ")
    if query.lower() in ("exit", "quit"):
        break
    hits = hybrid_search(query, ranker)
    answer = generate(query, hits, summary, recent)   # 带历史生成

    recent.append((query, answer))
    if len(recent) > 10:                              # 超 10 轮触发压缩
        summary = summarize_history(summary, recent[:5])  # 最旧 5 轮压进摘要
        recent = recent[5:]
```

---

## 🔧 检索链路说明

本项目的检索由「可选过滤 → 召回 → 精排」构成：

**① 文档级过滤**（可选）：

| 字段 | 作用 |
|---|---|
| `doc_id` | 唯一标识文档，`filter_expr='doc_id == "xxx.md"'` 可限定检索范围 |

**② 召回**（稠密 + 稀疏双路）：

| 路径 | 字段 | 作用 |
|---|---|---|
| 稠密检索 | `dense_vector`（1024 维） | 语义相似（同义不同词也能命中） |
| 稀疏检索 | `sparse_vector`（BM25） | 关键词精确匹配 |

两条路径各自召回 top-10 候选。

**③ 精排**（Rerank）：

用 DashScope `gte-rerank-v2`（`create_cross_encoder_ranker`）对召回候选按相关性重新排序，最终返回 top-5 最相关 chunk。

---

## 📦 版本

当前版本：**0.2.0**

- [x] 文档解析、切分、入库
- [x] 多文档知识库
- [x] 混合检索（dense + sparse）
- [x] Rerank 精排（召回 → 重排）
- [x] 文档级过滤
- [x] 幂等入库（upsert）
- [x] 多轮对话（历史滑动窗口 + 摘要压缩）
- [x] LLM 生成答案
- [x] 命令行问答入口

### Roadmap

- [ ] 引用溯源
- [ ] RAGAS 评估

---

## 📄 License

[MIT](./LICENSE)
