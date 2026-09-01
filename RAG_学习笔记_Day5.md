# RAG 学习笔记 Day 5：Docker 容器化与百炼模型迁移

## 今天的目标

前四天已经完成了 RAG、Agent、流式 API、Rerank 和短期记忆。今天解决两个更接近真实部署的问题：

1. 用 Docker 固化运行环境，让项目不依赖本机手工安装的 Python 包。
2. 把生成、Embedding 和 Rerank 从原模型服务迁移到当前地区可用的阿里云百炼。

最终链路如下：

```text
浏览器
  ↓ HTTP / SSE
FastAPI + LangGraph Agent
  ├─ qwen3.5-flash：判断是否检索并生成回答
  ├─ text-embedding-v4：把问题变成 1024 维向量
  ├─ Chroma：召回 12 个候选片段
  ├─ qwen3-rerank：精排并保留 4 个片段
  └─ InMemorySaver：按 session_id 保存短期对话
```

---

## 一、为什么先做模型配置层

如果每个脚本都直接写模型名、API Key 和地址，换供应商时就要逐个修改，很容易漏掉。项目现在把这些配置统一放在 `model_provider.py`：

```python
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
RERANK_MODEL = os.getenv("RERANK_MODEL", "qwen3-rerank")
```

业务脚本只调用工厂函数：

```python
llm = create_chat_model(temperature=0.2)
embeddings = create_embeddings()
reranker = DashScopeReranker()
```

这样做的收益是：

- 模型和地域地址只在一个地方处理。
- 本地脚本、FastAPI 和 Docker 使用同一套配置。
- 以后换模型通常只改 `.env`，不必改所有业务代码。
- API Key 不会硬编码进源码。

---

## 二、百炼的三类模型调用并不完全相同

### 1. 生成模型

`qwen3.5-flash` 负责 Agent 决策、工具调用和最终回答。百炼提供 OpenAI 兼容接口，因此可以用 LangChain 的 `ChatOpenAI`，但请求实际发往百炼，而不是 OpenAI 服务。

### 2. Embedding 模型

`text-embedding-v4` 把文档片段和用户问题映射为向量。本项目固定为 1024 维：

```python
OpenAIEmbeddings(
    model="text-embedding-v4",
    dimensions=1024,
    chunk_size=10,
)
```

这里的 `chunk_size=10` 是一次请求发送的文本数量，不是文档切块时的字符长度。文档切块仍由 `CHUNK_SIZE=800` 和 `CHUNK_OVERLAP=100` 控制。

### 3. Rerank 模型

`qwen3-rerank` 使用百炼专用的 Rerank 接口，不是聊天补全接口。它接收一个问题和多段候选文本，然后返回相关性排序。

```json
{
  "model": "qwen3-rerank",
  "query": "什么是 REST？",
  "documents": ["候选一", "候选二"],
  "top_n": 2
}
```

百炼返回的候选下标从 0 开始，而项目的 `_select_ranked_docs()` 使用从 1 开始的编号，因此客户端需要执行 `index + 1`。这是迁移中很容易出现的错位问题。

---

## 三、为什么换 Embedding 后必须重建向量库

向量库保存的不是原文，而是某个 Embedding 模型生成的数字坐标。不同模型或不同维度产生的坐标空间不兼容：

```text
旧模型生成的文档向量 + 新模型生成的问题向量
                    ≠
            可比较的语义距离
```

所以只修改查询端模型是不够的，所有 PDF 必须用 `text-embedding-v4` 重新向量化。

本次没有覆盖旧库，而是新建：

```text
chroma_db/           旧向量库，保留用于回退
chroma_db_bailian/   百炼新向量库，当前服务使用
```

重建命令：

```bash
python build_vector_store.py
```

本次实测加载 762 页 PDF，切成并成功写入 782 个向量。以后只要更换 Embedding 模型、向量维度、切块规则或原始 PDF，就应重新建库。

---

## 四、Docker 容器化解决了什么

Docker 把应用依赖和启动方式固化下来，但数据和密钥仍放在容器外：

```text
Docker 镜像
  ├─ Python 3.11
  ├─ requirements.txt 中的依赖
  ├─ API、前端和建库脚本
  └─ 不包含 API Key、PDF、Chroma 数据

宿主机
  ├─ .env                         → 运行时注入
  ├─ docs/                        → 只读挂载给 indexer
  └─ chroma_db_bailian/           → 挂载到容器持久化
```

### 1. 两个 Compose 服务

`compose.yaml` 定义了两个用途不同、但复用同一镜像的服务：

- `rag-api`：长期运行 FastAPI，暴露 8000 端口。
- `rag-indexer`：只在需要建库时运行一次，通过 `tools` profile 避免平时自动启动。

```bash
docker compose up --build -d
docker compose --profile tools run --rm rag-indexer
```

### 2. 为什么向量库必须挂载

容器可以删除和重建。如果把 Chroma 数据只写在容器内部，重建容器时数据就会一起消失。绑定挂载把 `/app/chroma_db_bailian` 映射到宿主机目录，因此容器更新不会抹掉向量库。

### 3. 为什么 `.dockerignore` 也很重要

`.gitignore` 只控制 Git，不能阻止 Docker 把文件发送到构建上下文。`.dockerignore` 单独排除了：

- `.env` 和其他本地密钥文件；
- PDF 文档和向量库；
- Git 历史、缓存和学习笔记。

这既减少镜像体积，也避免把敏感信息意外打包。

---

## 五、`network error` 应该怎么分层排查

浏览器只显示 `network error` 时，不能直接认定是模型服务故障。请求经过了多层：

```text
浏览器 → FastAPI → 生成模型 / Embedding / Rerank
                 ↘ Chroma 本地向量库
```

建议按下面顺序定位：

1. 打开 `GET /health`，确认 API 是否启动、向量数量是否正确。
2. 查看后端日志，区分 API Key、模型权限、地域地址、额度、超时等错误。
3. 分别做最小的 Chat、Embedding 和 Rerank 调用，确定是哪条链路失败。
4. 如果 Docker 镜像拉取失败，检查 Docker Hub 的 DNS/代理；这和百炼 API 是否可用是两条不同网络链路。
5. 如果浏览器能打开首页但聊天失败，重点检查 `/chat` 或 `/chat/stream` 的 HTTP 状态和返回内容。

API 还把常见底层异常转换成更容易理解的提示，例如 Key 无效、模型未开通、额度限制和连接超时。Rerank 属于增益层，调用失败时会自动回退到原始向量顺序，避免整个问答不可用。

---

## 六、迁移后的验收清单

只看到代码能运行还不够，完整迁移至少要验证：

- `qwen3.5-flash` 能真实生成文本。
- `text-embedding-v4` 返回 1024 维向量。
- `qwen3-rerank` 能把相关候选排在前面。
- 新 Chroma 库条数与切块数一致，本次均为 782。
- `/health` 返回三个实际模型名和 `provider=aliyun-bailian`。
- 完整问题触发 RAG，并返回课件文件名和页码。
- 使用相同 `session_id` 的代词追问能理解上下文。
- 自动化测试通过，Rerank 失败时仍能降级回答。
- Docker Compose 配置能够正确解析。

本次真实端到端测试使用“什么是 REST？”以及后续追问“它有哪些核心约束？”，两轮都触发了检索、专用重排并返回了课件来源。

---

## 七、当前边界与下一步

现在模型和向量库已经适合当前地区使用，Docker 配置也完成，但记忆仍是 `InMemorySaver`：

- 服务重启后历史会消失。
- 多个 API 进程之间不能共享记忆。
- 长对话尚未做裁剪或摘要。

下一步可以把 checkpointer 升级为 SQLite（适合单机学习和小型部署）或 Postgres（适合多实例和生产环境），同时增加历史窗口限制与摘要压缩。

---

## 今天最重要的结论

1. **模型供应商迁移不是只换一个模型名**，生成、Embedding、Rerank 的协议和职责需要分别验证。
2. **Embedding 一换，文档库必须一起重建**，而且最好用新目录保留回退能力。
3. **配置层把业务逻辑和供应商细节隔离开**，以后换模型会轻松很多。
4. **Docker 镜像负责代码与依赖，挂载目录负责数据，`.env` 负责密钥**。
5. **排查网络错误要逐层验证**，浏览器、API、Docker Hub 和模型服务可能是完全不同的问题。
