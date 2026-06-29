# RAG + Agent 从零手搓学习项目

从零开始，一步步手搓一个 RAG + Agent 系统，理解每一块为什么存在，再做工程化。

使用 Gemini API（免费层，无需信用卡）+ LangChain + LangGraph + ChromaDB + FastAPI，全程不靠 OpenAI。

---

## 学习路径

```
Day 1
├── 1. 跑通一次 LLM 调用          hello_llm.py
├── 2. 手动 RAG（理解"增强"是什么） manual_rag.py
└── 3. 自动检索
    ├── 3a. embedding 直觉         embed_intro.py
    ├── 3b. 向量库 + similarity     build_and_search.py
    └── 3c. 完整自动 RAG            rag.py

Day 2
├── 4. 持久化向量库（PDF → 切块 → 存盘）  build_vector_store.py
├── 5. 从磁盘加载 + 问答 + 显示来源页码   rag_persistent.py
└── 6. RAG 变成 Agent（LLM 自主决策）    rag_agent.py

Day 3
├── 7. FastAPI 接口（同步 + SSE 流式）   api.py
└── 8. 聊天前端（Markdown 渲染 + 来源）  index.html

Coming soon
├── 9. LLM-as-Judge 评测
└── 10. Docker + GitHub
```

---

## 快速开始

### 1. 环境准备

```bash
conda create -n fin-rag python=3.11
conda activate fin-rag
pip install langchain-google-genai langchain-chroma chromadb langchain-community langchain langchain-text-splitters pypdf python-dotenv langgraph fastapi "uvicorn[standard]"
```

### 2. 配置 API Key

在 [Google AI Studio](https://aistudio.google.com/app/apikey) 免费获取 Gemini API Key，创建 `.env`：

```
GOOGLE_API_KEY=你的key粘在这里
```

> `.env` 已被 `.gitignore` 排除，不会被提交。

### 3. 准备文档

把任意 PDF 放入 `docs/` 文件夹（课件、文档、笔记均可），然后建库：

```bash
python build_vector_store.py
```

> 免费层限速 100 次/分钟，782 个 chunk 约需 10 分钟建完，之后每次秒级加载。

### 4. 启动 API 服务

```bash
uvicorn api:app --reload
```

服务启动后：
- 接口文档（自动生成）：`http://localhost:8000/docs`
- 聊天前端：直接在浏览器打开 `index.html`

---

## 各脚本说明

| 文件 | 运行方式 | 说明 |
|---|---|---|
| `hello_llm.py` | `python hello_llm.py` | 最小 LLM 调用，确认环境和 key 正常 |
| `manual_rag.py` | `python manual_rag.py` | 手动粘 context，对比有无资料的回答差别 |
| `embed_intro.py` | `python embed_intro.py` | embedding 直觉：相似度如何把语义变成数字 |
| `build_and_search.py` | `python build_and_search.py` | 内存版向量库 + similarity_search |
| `rag.py` | `python rag.py` | 完整自动 RAG（检索 → prompt → 回答） |
| `build_vector_store.py` | `python build_vector_store.py` | 一次性建持久化向量库（先跑这个） |
| `rag_persistent.py` | `python rag_persistent.py` | 从磁盘加载向量库，交互式问答，显示命中来源 |
| `rag_agent.py` | `python rag_agent.py` | LangGraph Agent，LLM 自主决定要不要检索 |
| `api.py` | `uvicorn api:app --reload` | FastAPI 服务，暴露 HTTP 接口（同步 + SSE 流式） |
| `index.html` | 浏览器直接打开 | 聊天前端，流式渲染回答 + 来源 badge |

---

## API 接口

服务启动后（`uvicorn api:app --reload`）暴露三个端点：

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查，返回向量库条数 |
| `POST` | `/chat` | 同步聊天，等回答生成完毕后一次性返回 |
| `POST` | `/chat/stream` | 流式聊天（SSE），逐字推送 token |

### 流式接口事件格式

`/chat/stream` 返回 Server-Sent Events，每条格式为 `data: {json}\n\n`：

| `type` | 含义 | 附带字段 |
|---|---|---|
| `searching` | Agent 正在检索 | `query`：检索词 |
| `sources` | 检索命中的来源 | `sources`：来源列表 |
| `token` | LLM 生成的文字片段 | `content`：文本 |
| `done` | 流结束 | — |

---

## 核心概念速览

**RAG 三段式**
```
[指令]  请只依据资料回答，没有就说"资料中没有提到"
[资料]  {从向量库检索出来的相关段落}
[问题]  {用户的提问}
```

**RAG vs Agent 的核心区别**

| | 固定流程 RAG | Agent |
|---|---|---|
| 谁决定要不要检索 | 代码写死，永远检索 | LLM 自己决定 |
| 检索几次 | 固定 1 次 | 可以 0 次或多次 |
| 问"你好" | 浪费一次检索 | 直接回答 |

**SSE vs WebSocket**

| | SSE | WebSocket |
|---|---|---|
| 方向 | 服务端 → 客户端（单向） | 双向 |
| 协议 | 普通 HTTP | 需要升级握手 |
| 适合 | LLM 流式输出、通知推送 | 实时聊天室、协作文档 |

---

## 项目结构

```
fin-rag-dev/
├── .env                    # API Key（不提交）
├── .gitignore
├── README.md
├── docs/                   # 放你的 PDF（不提交）
├── chroma_db/              # 持久化向量库（自动生成，不提交）
├── hello_llm.py
├── manual_rag.py
├── embed_intro.py
├── build_and_search.py
├── rag.py
├── build_vector_store.py
├── rag_persistent.py
├── rag_agent.py
├── api.py                  # FastAPI 服务
├── index.html              # 聊天前端
├── RAG_学习笔记_Day1.md
├── RAG_学习笔记_Day2.md
└── RAG_学习笔记_Day3.md
```

---

## 学习笔记

- [Day 1 笔记](RAG_学习笔记_Day1.md)：LLM 调用、手动 RAG、embedding、向量库
- [Day 2 笔记](RAG_学习笔记_Day2.md)：持久化向量库、PDF 切块、限速处理、LangGraph Agent
- [Day 3 笔记](RAG_学习笔记_Day3.md)：FastAPI、SSE 流式接口、前端聊天页面、Markdown 渲染

---

## 使用的模型

| 用途 | 模型 |
|---|---|
| 对话生成 | `gemini-3.1-flash-lite` |
| 向量嵌入 | `gemini-embedding-001` |

> Gemini 免费层含对话和 embedding，一个 Key 全包，无需信用卡。
