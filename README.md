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

Day 6
├── 13. SQLite 持久化记忆（跨重启恢复 + Docker 命名卷） api.py
└── 14. 摘要 + 最近 Token 窗口（控制长对话上下文） api.py

Day 7
└── 15. 对话列表（完整历史 + 重命名 + 删除 + 移动端抽屉） conversation_store.py / index.html

Day 8
├── 16. 课件讲解与单选练习（按需加载 Skill + 承接主题） api.py / course_study.py
└── 17. 程序判分与错题复习（练习状态 + 审计日志） course_study.py / conversation_store.py

Coming soon
├── 18. LLM-as-Judge 评测
└── 19. GitHub CI/CD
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
CHAT_MODEL=qwen3.8-flash
SUMMARY_MODEL=qwen3.8-flash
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

更新代码或 Skill 文件后，用 `docker compose up -d --build rag-api` 重建服务。只修改 `.env` 中的模型配置时，用 `docker compose up -d --force-recreate rag-api` 让容器重新读取配置。两种方式都会保留 SQLite 命名卷。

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

SQLite 会话记忆保存在 Docker 命名卷 `rag_memory` 中。`docker compose down` 会保留记忆；只有 `docker compose down -v` 才会删除该卷。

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
| `api.py` | `uvicorn api:app --reload` | FastAPI 服务，两阶段检索 + SQLite 持久记忆 + SSE 流式 |
| `conversation_store.py` | 由 API 调用 | SQLite 会话、页面消息、练习状态和审计事件 |
| `course_study.py` | 由 API 调用 | Skill 加载、课件引用核验和练习流程 |
| `index.html` | 访问 `http://localhost:8000` | 聊天历史、引用、练习题和判题进度 |

---

## API 接口

服务启动后（`uvicorn api:app --reload`）暴露以下端点：

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查，返回向量库条数 |
| `POST` | `/chat` | 同步聊天，等回答生成完毕后一次性返回 |
| `POST` | `/chat/stream` | SSE 聊天，逐段推送普通回答，并推送检索和学习进度 |
| `GET` | `/sessions` | 获取左侧会话列表 |
| `GET` | `/sessions/{session_id}` | 获取完整页面聊天记录 |
| `PATCH` | `/sessions/{session_id}` | 重命名会话 |
| `DELETE` | `/sessions/{session_id}` | 删除会话记录和 Agent 记忆 |

`POST` 请求传入同一个 `session_id` 即可延续上下文：

```json
{
  "question": "那它和流动比率有什么区别？",
  "session_id": "browser-tab-123"
}
```

提交选项时，将 `question` 换成 `quiz_answer`，带上当前题的 ID 和选项。例如 `{"session_id":"browser-tab-123","quiz_answer":{"question_id":"从 study.question.id 取得","option":"A"}}`。服务端校验题目仍在待答，再用 SQLite 保存的标准答案判分。重复或已过期的题目提交会返回 HTTP 409，SSE 则发送带 `status: 409` 的错误事件。

### 流式接口事件格式

`/chat/stream` 返回 Server-Sent Events，每条格式为 `data: {json}\n\n`：

| `type` | 含义 | 附带字段 |
|---|---|---|
| `searching` | Agent 正在检索课件 | 可选 `query`：普通问答的检索词 |
| `sources` | 回答的课件出处 | `sources`：文件名和 PDF 阅读器页码 |
| `token` | 回答的文字增量 | `content`：文本。若有 `replace: true`，以该文本替换已显示的正文 |
| `study_progress` | 学习步骤进行中 | `progress`：进度文本 |
| `study` | 已保存的学习结果 | `progress`、`question`（待答题）、`grade`（已判题） |
| `error` | 本轮请求失败 | `message`：可读错误原因，过期题目提交带 `status: 409` |
| `warning` | 回答成功但页面记录保存失败 | `message`：警告信息 |
| `done` | 流结束 | `session_id`：本次会话 ID |

普通问答随模型生成逐段显示。出题和错题复习先显示进度，再返回经过校验的讲解、公开题目与判题结果。

### 讲解、单选和错题复习演示

在新会话里先问「你能出题吗？」时，助手会询问知识点。回复「GraphQL」后，它会查课件并开始出题。

如果在同一会话里刚问完「什么是用户认证」，直接发「帮我出一道练习题吧」，助手会沿用用户认证作为出题主题。

1. 确认向量库已收录 `docs/GraphQL.pdf`，启动服务并打开聊天页。
2. 新建对话并发送「我总分不清 REST 和 GraphQL。按课件讲一下，再出两道题。」确认讲解附有 `GraphQL.pdf` 的页码，聊天里只出现第 1 题的题干和选项。
3. 刷新页面，重新打开该会话。第 1 题仍待答，可以点击选项或输入「我选 A」等。
4. 选对时，页面显示判题结果、关键点和第 2 题。另开一轮练习并故意选错，页面会显示「正在复习错题」，再给出错项解释和课件出处。如果已引用的片段不足，Agent 会补查。依据充分时，先做同一知识点的针对性练习，再回到原练习队列。
5. 用原始验收问题「我总分不清数据湖和数据仓库。按课件讲一下，再出两道题。」试缺资料路径。当前课件的 `Week1_data_access.pdf` 第 2 页只把数据湖标为超出课程范围，没有提供数据湖和数据仓库的对比依据。助手应指出缺少的定义或对比资料。要用这个主题完整演示，请先将含相关内容的课件加入 `docs/` 并重新建库。
6. 再问一句普通课程问题，例如「用一句话回答什么是 REST」。确认仍能得到带课件出处的回答。

Agent 按需加载 `course-explain`。只有程序判错后才能加载 `quiz-review`。同步接口、SSE 和历史记录中的待答题均只返回公开字段。SQLite 的 `course_events.audit_json` 可查看实际加载的 Skill、检索词与引用、题目编号、判题结果和下一步动作。自动化测试用同一道题验证了答对和答错的分支。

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

LangGraph `AsyncSqliteSaver` 以 `session_id` 为隔离边界，把 Agent checkpoint 保存到 `memory_data/checkpoints.sqlite3`。同一 ID 可以跨服务重启继续追问，不同 ID 互不串话；只有明确执行“删除对话”才会从 SQLite 清除旧会话。SQLite 适合单机部署，多实例部署可再迁移到 Postgres checkpointer。

长对话通过 `SummarizationMiddleware` 控制上下文。默认累计到约 24K Token 时，用 `SUMMARY_MODEL` 摘要较早消息并写回 checkpoint，同时保留最近约 8K Token 的原始消息。单次问题最多 8,000 字符，这些阈值都可在 `.env` 中覆盖。

页面聊天记录由独立的 `conversation_messages` 表完整保存，不受摘要裁剪影响。新对话会保留旧历史；删除操作才会同时清除页面记录和对应的 Agent checkpoint。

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
├── memory_data/            # SQLite 会话记忆（自动生成，不提交）
├── model_provider.py       # 百炼模型配置与客户端工厂
├── conversation_store.py   # 会话消息、练习状态和审计事件
├── course_study.py         # Skill 加载、课件引用和练习流程
├── skills/
│   ├── course-notes-search/SKILL.md
│   ├── course-explain/SKILL.md
│   └── quiz-review/SKILL.md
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
├── RAG_学习笔记_Day5.md
├── RAG_学习笔记_Day6.md
├── RAG_学习笔记_Day7.md
└── RAG_学习笔记_Day8.md
```

---

## 学习笔记

- [Day 1 笔记](RAG_学习笔记_Day1.md)：LLM 调用、手动 RAG、embedding、向量库
- [Day 2 笔记](RAG_学习笔记_Day2.md)：持久化向量库、PDF 切块、限速处理、LangGraph Agent
- [Day 3 笔记](RAG_学习笔记_Day3.md)：FastAPI、SSE 流式接口、前端聊天页面、Markdown 渲染
- [Day 4 笔记](RAG_学习笔记_Day4.md)：两阶段检索、专用 rerank、会话记忆、session_id
- [Day 5 笔记](RAG_学习笔记_Day5.md)：Docker 容器化、百炼模型迁移、向量库重建、网络错误排查
- [Day 6 笔记](RAG_学习笔记_Day6.md)：AsyncSqliteSaver、跨重启记忆、摘要压缩、最近 Token 窗口
- [Day 7 笔记](RAG_学习笔记_Day7.md)：对话列表、完整历史、右键菜单、重命名与删除
- 课件讲解、程序判分、错题复习、主题分流和 SSE 排查。[Day 8 笔记](RAG_学习笔记_Day8.md)

---

## 使用的模型

| 用途 | 代码默认值 |
|---|---|
| 对话生成 | `qwen3.8-flash` |
| 历史摘要 | 随 `CHAT_MODEL`，可用 `SUMMARY_MODEL` 单独设置 |
| 候选重排 | `qwen3-rerank` |
| 向量嵌入 | `text-embedding-v4`（1024 维） |

模型名称和维度都可通过 `.env` 设置。若从 `.env.example` 复制了模型项，实际调用会使用其中显式配置的值。运行中的对话模型和摘要模型可通过 `/health` 确认。生成、Embedding 和 Rerank 共用同一个百炼 API Key。
