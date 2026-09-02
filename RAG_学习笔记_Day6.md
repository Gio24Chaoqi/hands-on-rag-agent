# RAG 学习笔记 Day 6：SQLite 持久化记忆与上下文压缩

## 今天的目标

Day 4 使用 `InMemorySaver` 跑通了按 `session_id` 隔离的对话记忆，但它只存在于当前 Python 进程中：一旦重启 API，所有历史都会消失。

今天把记忆层替换为 LangGraph 的 `AsyncSqliteSaver`，实现：

- 服务重启后仍能继续同一段对话；
- 不同 `session_id` 的历史互相隔离；
- 通过删除接口从数据库清除指定会话；
- Docker 重建容器后，记忆仍保存在命名卷中；
- 数据库连接跟随 FastAPI 生命周期安全打开和关闭。

新的链路是：

```text
用户消息 + session_id
          ↓
LangGraph Agent
          ↓ 每个执行步骤保存 checkpoint
memory_data/checkpoints.sqlite3
          ↓ 下次请求或服务重启后恢复
完整会话状态 → Agent 继续回答
```

---

## 一、这里的“记忆”到底是什么

当前实现使用的是 LangGraph **checkpointer**。它保存 Agent 执行状态，其中包括用户消息、AI 回复、工具调用和工具结果。

它和知识库不是一回事：

| 数据 | 保存位置 | 作用 |
|---|---|---|
| PDF 切块与向量 | Chroma | 回答课程知识问题 |
| 某个会话的消息历史 | SQLite checkpoint | 理解追问和代词指代 |
| 跨会话的用户画像或偏好 | 尚未实现 | 长期用户记忆 |

因此，SQLite checkpointer 解决的是“这段对话说过什么”，不是把所有用户的信息自动抽取成长期档案。

---

## 二、为什么使用异步 SQLite Saver

项目的 FastAPI 路由、Agent、向量检索和模型调用都使用异步接口：

```python
await agent.ainvoke(...)
async for event in agent.astream_events(...):
```

所以记忆层使用：

```python
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
```

而不是同步的 `SqliteSaver`。这样数据库读写不会用同步接口阻塞当前事件循环，也和 `ainvoke()`、`astream_events()` 的调用方式保持一致。

对应依赖是：

```text
langgraph-checkpoint-sqlite==3.1.1
```

它内部通过 `aiosqlite` 异步访问 SQLite。

---

## 三、数据库生命周期为什么放在 FastAPI lifespan 中

SQLite 连接不能在每个请求中反复创建，也不能在模块导入时永久打开却不关闭。最合适的位置是 FastAPI 的 `lifespan`：

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
        await checkpointer.setup()
        agent = create_agent(..., checkpointer=checkpointer)
        yield
```

这段代码的执行顺序是：

1. API 启动时创建数据库目录并打开连接。
2. `setup()` 创建 checkpoint 所需的数据表和索引。
3. 用这个 checkpointer 编译 Agent。
4. 服务运行期间，所有请求复用同一个 checkpointer。
5. API 停止时退出 `async with`，自动关闭 SQLite 连接。

显式调用 `setup()` 还有一个好处：如果新数据库收到的第一个操作恰好是“删除会话”，也不会因数据表尚未创建而报错。

---

## 四、`session_id` 如何映射到 SQLite

前端每次请求都携带 `session_id`。API 将它传给 LangGraph 的 `thread_id`：

```python
def _session_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}
```

LangGraph 以 `thread_id` 查找最新 checkpoint：

```text
session-a → session-a 的完整状态
session-b → session-b 的完整状态
```

同一个 ID 能延续历史，不同 ID 互不串话。数据库持久化改变的是保存介质，并没有改变会话隔离规则。

如果请求不提供 `session_id`，后端会生成 UUID 并返回给调用方；调用方必须在后续请求中继续携带这个 ID，才能读到之前的对话。

---

## 五、清除会话不是删除聊天气泡

需要彻底删除一段对话时调用：

```http
DELETE /sessions/{session_id}
```

后端执行：

```python
await checkpointer.adelete_thread(session_id)
```

它会删除该 `thread_id` 对应的 checkpoints 和 pending writes。只清空浏览器页面而不删除数据库记录，并不算真正清除了记忆。

Day 7 加入会话列表后，“新对话”只会生成新的 `session_id` 并保留旧历史；只有用户明确选择“删除对话”才调用这个接口。删除后即使旧 ID 被意外复用，也读不到已经清除的历史。

---

## 六、本地与 Docker 中的数据放在哪里

### 1. 本地运行

默认路径为：

```text
memory_data/checkpoints.sqlite3
```

可以通过环境变量修改：

```dotenv
MEMORY_DB_PATH=memory_data/checkpoints.sqlite3
```

`memory_data/` 已加入 `.gitignore` 和 `.dockerignore`。对话历史可能包含私人信息，不应提交到 Git 或打包进镜像。

### 2. Docker 运行

Compose 把 `/app/memory_data` 挂载到命名卷 `rag_memory`：

```yaml
services:
  rag-api:
    volumes:
      - rag_memory:/app/memory_data

volumes:
  rag_memory:
```

普通的：

```bash
docker compose down
```

只删除容器，不删除命名卷，所以下次启动仍能恢复会话。只有明确执行：

```bash
docker compose down -v
```

才会连同 SQLite 记忆卷一起删除。

---

## 七、安全设置

Checkpoint 中包含序列化后的 LangChain 消息对象。项目启用了：

```dotenv
LANGGRAPH_STRICT_MSGPACK=true
```

严格模式会限制 MessagePack 反序列化可加载的对象范围，降低数据库文件被恶意篡改后执行危险对象的风险。

仍需遵守以下边界：

- 不把 SQLite 数据库提交到公开仓库；
- 不允许用户直接下载或替换数据库文件；
- 不把可猜测的短 ID 当成用户身份认证；
- 生产环境还要给会话增加真正的用户鉴权和所有权检查。

`session_id` 是会话分区键，不是访问控制系统。

---

## 八、如何验证“重启后仍有记忆”

最关键的测试不是同一进程连续问两次，而是关闭并重新打开数据库：

```text
第一次启动
  session-a：A 的第一问
  ↓ 关闭 SQLite 连接

模拟服务重启
  ↓ 重新打开同一个数据库文件
  session-a：A 的追问 → 能看到第一问
  session-b：B 的第一问 → 看不到 A 的历史
```

自动化测试还会调用 `adelete_thread("session-a")`，确认删除后无法再读取该会话 checkpoint。

完整 API 验收可以这样做：

1. 启动服务，告诉助手“请记住我的代号是蓝鲸”。
2. 停止并重新启动服务。
3. 使用相同 `session_id` 询问“我的代号是什么？”。
4. 应回答“蓝鲸”。
5. 调用删除会话接口，再问同样问题，此时不应知道答案。

---

## 九、SQLite 的适用边界

SQLite 很适合当前阶段：零额外服务、一个文件即可持久化、便于学习和备份。但它不是所有部署的最终答案：

- 适合单机、单个 API 实例和中小并发。
- 不适合多个容器跨主机共享同一个本地文件。
- 对话持续增长时，需要清理过期 checkpoint。
- 长历史还会增加发送给生成模型的上下文长度和费用。

当项目升级到多实例部署时，可以迁移到 Postgres checkpointer。两者都遵循 LangGraph checkpointer 接口，Agent 和 `session_id` 逻辑基本不用重写。

持久化也不等于无限保存。后续还需要增加：

- 会话保留期限；
- 历史消息裁剪；
- 早期对话摘要；
- 按用户鉴权的会话管理。

---

## 十、摘要 + 最近消息窗口

SQLite 解决了“重启后会不会丢”，但没有解决“同一个会话会不会无限变长”。如果直接把所有历史交给模型，会逐渐增加延迟、费用，并最终碰到模型上下文上限。

项目现在使用 LangChain 的 `SummarizationMiddleware`：

```python
SummarizationMiddleware(
    model=summary_llm,
    trigger=("tokens", 24000),
    keep=("tokens", 8000),
    trim_tokens_to_summarize=16000,
)
```

执行过程如下：

```text
完整历史尚未达到 24K Token
  → 原样继续对话

完整历史达到约 24K Token
  → 找到安全切分点，不拆开 AI 工具调用与 ToolMessage
  → 用摘要模型压缩较早历史
  → 保留最近约 8K Token 原始消息
  → 摘要 + 最近消息写回 SQLite checkpoint
  → 后续请求只读取压缩后的当前状态
```

### 1. 为什么按 Token 而不是消息条数

一条“你好”和一条包含四段 RAG 资料的工具结果都算一条消息，但长度可能相差几百倍。模型限制和调用费用主要与 Token 相关，所以 Token 窗口比固定保留 20 条消息更稳定。

这里使用 LangChain 的近似 Token 计数器，不会为了计数再调用一次百炼 API。它适合做安全阈值，但不是百炼服务端账单 Token 的逐字精确复刻。

### 2. 摘要必须保留什么

项目为摘要模型提供了专门的中文提示词，要求保留：

- 用户身份、偏好、约束和目标；
- 已确认的事实、决定和重要结论；
- 已完成工作和未解决问题；
- 与课程问答有关的关键上下文。

寒暄、重复内容和已被纠正的信息可以省略。摘要模型只能压缩已有内容，不能替用户回答问题或补充新事实。

### 3. 摘要为什么能跨重启保留

中间件不是临时修改一次模型请求，而是用一条带 `lc_source=summarization` 标记的摘要消息替换较早历史。这个更新进入 Agent state，并由 `AsyncSqliteSaver` 写回数据库。因此重启 API 后，恢复的是“摘要 + 最近窗口”，不会重新加载已经被替换的完整旧消息。

需要注意：SQLite 仍会保存历史 checkpoint 版本用于状态恢复，所以这项功能控制的是**当前模型上下文**，不是数据库文件的永久容量。数据库保留期限和旧 checkpoint 清理仍要单独设计。

### 4. 可调参数

```dotenv
SUMMARY_MODEL=qwen3.5-flash
MAX_QUESTION_CHARS=8000
SUMMARY_TRIGGER_TOKENS=24000
SUMMARY_KEEP_TOKENS=8000
SUMMARY_SOURCE_TOKENS=16000
```

参数含义：

| 参数 | 作用 |
|---|---|
| `SUMMARY_MODEL` | 生成摘要的模型，可与主生成模型不同 |
| `MAX_QUESTION_CHARS` | 单次用户问题的字符上限 |
| `SUMMARY_TRIGGER_TOKENS` | 当前历史达到多少 Token 时触发摘要 |
| `SUMMARY_KEEP_TOKENS` | 摘要后保留多少最近原始消息 Token |
| `SUMMARY_SOURCE_TOKENS` | 单次交给摘要模型的旧历史上限 |

`SUMMARY_KEEP_TOKENS` 必须小于触发阈值，所有数值都必须是正整数。摘要会额外产生一次模型调用，因此阈值越低，压缩越频繁、费用也越高。

### 5. 本次如何验证

自动化测试使用确定性的字符计数器和假模型，把阈值调低后验证：

- 较早原始消息被删除；
- 摘要消息进入当前 Agent state；
- 关闭并重新打开 SQLite 后仍能读到摘要；
- 超过 8,000 字符的单次问题被拒绝。

真实百炼测试也临时降低了阈值。两轮长消息后，当前状态被压缩为 1 条摘要加最近消息，共 4 条；摘要保留了“用户代号是蓝鲸”，下一轮仍正确回答“蓝鲸”。

---

## 今天最重要的结论

1. **Checkpointer 保存的是 Agent 会话状态，不是 Chroma 知识库。**
2. **持久化验收必须跨数据库连接或跨服务重启进行。**
3. **`session_id` 决定读写哪个会话，但它本身不等于用户身份认证。**
4. **SQLite 连接应该跟随 FastAPI lifespan 打开和关闭。**
5. **Docker 里必须给数据库配置持久卷，否则重建容器仍会丢记忆。**
6. **SQLite 适合单机阶段；多实例和更高并发再迁移 Postgres。**
7. **持久化不等于把全部历史永久塞给模型，当前上下文仍需要有界。**
8. **摘要保留长期关键信息，最近 Token 窗口保留原始对话细节。**
