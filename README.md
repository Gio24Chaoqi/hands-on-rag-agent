# RAG + Agent 从零手搓学习项目

从零开始，一步步手搓一个 RAG + Agent 系统，理解每一块为什么存在，再做工程化。

使用阿里云百炼（Qwen）+ LangChain + LangGraph + ChromaDB + FastAPI。模型通过百炼北京地域调用，OpenAI 兼容协议仅作为 SDK 接口。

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

Day 4
├── 9. 两阶段检索（向量召回 12 → qwen3-rerank 重排 4） api.py
└── 10. 会话记忆（session_id + LangGraph checkpointer） api.py / index.html

Day 5
├── 11. Docker 容器化（API + 前端 + 向量库挂载） Dockerfile / compose.yaml
└── 12. 迁移到阿里云百炼（生成 + Embedding + 专用 Rerank） model_provider.py

Coming soon
├── 13. SQLite/Postgres 持久化记忆
├── 14. LLM-as-Judge 评测
└── 15. GitHub CI/CD
```

---

## 快速开始

### 1. 环境准备

```bash
conda create -n fin-rag python=3.11
conda activate fin-rag
pip install -r requirements.txt
```

### 2. 配置 API Key

在阿里云百炼创建 API Key，并把 `.env.example` 复制为 `.env`：

```dotenv
DASHSCOPE_API_KEY=你的百炼_API_Key
DASHSCOPE_BASE_URL=https://你的北京业务空间地址/compatible-mode/v1
```

> `.env` 已被 `.gitignore` 排除，不会被提交。

### 3. 准备文档

把任意 PDF 放入 `docs/` 文件夹（课件、文档、笔记均可），然后建库：

```bash
python build_vector_store.py
```

> Embedding 模型迁移后必须重新建库。新库默认写入 `chroma_db_bailian/`，不会覆盖旧库。

### 4. 启动 API 服务

```bash
uvicorn api:app --reload
```

服务启动后：
- 接口文档（自动生成）：`http://localhost:8000/docs`
- 聊天前端：`http://localhost:8000`

---

## Docker 一键启动

前置条件：已安装 Docker Desktop，项目根目录已有 `.env` 和建好的 `chroma_db_bailian/`。

```bash
docker compose up --build -d
```

启动后访问：

- 聊天页面：`http://localhost:8000`
- API 文档：`http://localhost:8000/docs`
- 健康检查：`http://localhost:8000/health`

查看日志和停止服务：

```bash
docker compose logs -f rag-api
docker compose down
```

如果新增了 PDF，可以在容器中重建向量库：

```bash
docker compose --profile tools run --rm rag-indexer
```

> `.env`、`docs/` 和 `chroma_db_bailian/` 都不会被打进镜像。Compose 在运行时注入 API Key，并把文档/向量库作为目录挂载。

如需更换宿主机端口，在 `.env` 中增加：

```dotenv
APP_PORT=8080
```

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
| `api.py` | `uvicorn api:app --reload` | FastAPI 服务，两阶段检索 + 会话记忆 + SSE 流式 |
| `index.html` | 访问 `http://localhost:8000` | 聊天前端，保持 session_id，支持“新对话”清除记忆 |

---

## API 接口

服务启动后（`uvicorn api:app --reload`）暴露四个端点：

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查，返回向量库条数 |
| `POST` | `/chat` | 同步聊天，等回答生成完毕后一次性返回 |
| `POST` | `/chat/stream` | 流式聊天（SSE），逐字推送 token |
| `DELETE` | `/sessions/{session_id}` | 清除指定会话的短期记忆 |

`POST` 请求传入同一个 `session_id` 即可延续上下文：

```json
{
  "question": "那它和流动比率有什么区别？",
  "session_id": "browser-tab-123"
}
```

### 流式接口事件格式

`/chat/stream` 返回 Server-Sent Events，每条格式为 `data: {json}\n\n`：

| `type` | 含义 | 附带字段 |
|---|---|---|
| `searching` | Agent 正在检索 | `query`：检索词 |
| `sources` | 检索命中的来源 | `sources`：来源列表 |
| `token` | LLM 生成的文字片段 | `content`：文本 |
| `error` | 模型服务请求失败 | `message`：可读错误原因 |
| `done` | 流结束 | `session_id`：本次会话 ID |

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

**为什么要 rerank**

```text
用户问题 → Chroma 向量召回 12 段（快、宽）
         → qwen3-rerank 专用模型语义重排
         → 只把最相关的 4 段交给 Agent（准、窄）
```

向量检索擅长快速找候选，reranker 擅长把“真能回答问题”的片段排到前面。若 reranker 调用失败，系统会自动回退到向量排序的前 4 段。

**记忆层**

LangGraph `InMemorySaver` 以 `session_id` 为隔离边界保存对话历史。同一 ID 可以追问，不同 ID 互不串话。它属于短期记忆，API 进程重启后会清空；生产环境可再换成 SQLite/Postgres checkpointer。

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
├── .env.example            # 环境变量模板
├── .gitignore
├── .dockerignore           # Docker 构建上下文排除规则
├── Dockerfile              # API 镜像
├── compose.yaml            # API + 向量库挂载 + indexer
├── requirements.txt        # 容器 Python 依赖
├── README.md
├── docs/                   # 放你的 PDF（不提交）
├── chroma_db_bailian/      # 百炼 Embedding 向量库（自动生成，不提交）
├── model_provider.py       # 百炼模型配置与客户端工厂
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
├── RAG_学习笔记_Day3.md
├── RAG_学习笔记_Day4.md
└── RAG_学习笔记_Day5.md
```

---

## 学习笔记

- [Day 1 笔记](RAG_学习笔记_Day1.md)：LLM 调用、手动 RAG、embedding、向量库
- [Day 2 笔记](RAG_学习笔记_Day2.md)：持久化向量库、PDF 切块、限速处理、LangGraph Agent
- [Day 3 笔记](RAG_学习笔记_Day3.md)：FastAPI、SSE 流式接口、前端聊天页面、Markdown 渲染
- [Day 4 笔记](RAG_学习笔记_Day4.md)：两阶段检索、专用 rerank、会话记忆、session_id
- [Day 5 笔记](RAG_学习笔记_Day5.md)：Docker 容器化、百炼模型迁移、向量库重建、网络错误排查

---

## 使用的模型

| 用途 | 模型 |
|---|---|
| 对话生成 | `qwen3.5-flash` |
| 候选重排 | `qwen3-rerank` |
| 向量嵌入 | `text-embedding-v4`（1024 维） |

模型名称和维度都可通过 `.env` 覆盖；生成、Embedding 和 Rerank 共用同一个百炼 API Key。
