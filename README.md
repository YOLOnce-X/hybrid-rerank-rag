# RAG Agent

基于 **Milvus Standalone** 向量数据库的检索增强生成（Retrieval-Augmented Generation）智能问答系统。支持将 PDF 文档解析、切分、向量化入库，并通过**混合检索（稠密语义 + 稀疏关键词）+ Rerank 精排 + LLM** 实现基于文档的问答。

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)
![Version](https://img.shields.io/badge/Version-0.1.0-orange)

---

## ✨ 特性

- 📄 **多模态文档解析**：基于 MinerU 将 PDF 解析为结构化 Markdown。
- ✂️ **智能切分**：标题层级切分 + 长度二次切分，过滤空段。
- 🧮 **服务端自动向量化**：基于 Milvus Function 在服务端自动生成**稠密向量**（DashScope `text-embedding-v4`）与**稀疏向量**（BM25），无需手动调用 embedding。
- 🔍 **混合检索**：稠密语义检索 + 稀疏关键词检索，双路召回，兼顾语义与精确匹配。
- 🎯 **Rerank 精排**：召回候选后用 DashScope `gte-rerank-v2` 做相关性重排，显著提升 top 命中质量。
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
PDF ──MinerU──> Markdown ──切分──> chunks ──Milvus Function──> 向量库
                (解析)      (LangChain)     (服务端 embedding：dense + sparse)

【在线：问答】
用户 query ──混合检索──> 候选 ──Rerank 精排──> top-5 chunk ──拼 prompt + LLM──> 答案
           (dense + sparse 双路召回)   (gte-rerank-v2)         (DeepSeek)
```

### 项目结构

```
src/rag_agent/
├── __init__.py            # main() 命令行入口
├── generator.py           # LLM 生成（拼 prompt + DeepSeek）
├── ingestions.py          # 入库流程（切分 → 转换 → insert）
├── search.py              # 混合检索 + Rerank（create_cross_encoder_ranker）
├── splitter.py            # 文档切分
├── milvus.py              # 向量库（连接 Standalone / 建表 / Function / 插入）
└── loaders/
    └── mineru_loader.py   # PDF 解析（MinerU）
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

将 PDF 放入 `resources/`，依次执行：

```bash
# ① 解析 PDF → Markdown
uv run python src/rag_agent/loaders/mineru_loader.py

# ② 切分 + 向量化 + 入库
uv run python src/rag_agent/ingestions.py
```

### 5. 启动问答

```bash
uv run rag-agent
# 请输入你的问题: ReAct 的核心思想是什么？
```

---

## 📖 使用说明

### 离线入库

```python
from rag_agent.ingestions import ingestion_markdown

ingestion_markdown("resources/ReAct.md")
```

内部流程：读 Markdown → 切分 → 构造数据 → 分批 insert（每批 10 条），由服务端 Function 自动生成 dense + sparse 向量。

### 在线检索 + 精排

```python
from rag_agent.search import hybrid_search, create_cross_encoder_ranker

query = "ReAct 是什么"
hits = hybrid_search(query, create_cross_encoder_ranker(query))
# 返回 top-5 相关 chunk，含 content / h2 / source
```

### 生成答案

```python
from rag_agent.generator import generate

answer = generate("ReAct 是什么", hits)
```

---

## 🔧 混合检索说明

本项目的检索由「召回 + 精排」两阶段构成：

**① 召回**（稠密 + 稀疏双路）：

| 路径 | 字段 | 作用 |
|---|---|---|
| 稠密检索 | `dense_vector`（1024 维） | 语义相似（同义不同词也能命中） |
| 稀疏检索 | `sparse_vector`（BM25） | 关键词精确匹配 |

两条路径各自召回 top-10 候选。

**② 精排**（Rerank）：

用 DashScope `gte-rerank-v2`（`create_cross_encoder_ranker`）对召回候选按相关性重新排序，最终返回 top-5 最相关 chunk。

---

## 📦 版本

当前版本：**0.1.0**

- [x] 文档解析、切分、入库
- [x] 混合检索（dense + sparse）
- [x] Rerank 精排（召回 → 重排）
- [x] LLM 生成答案
- [x] 命令行问答入口

### Roadmap

- [ ] 多文档知识库
- [ ] 多轮对话
- [ ] 引用溯源
- [ ] RAGAS 评估

---

## 📄 License

[MIT](./LICENSE)
