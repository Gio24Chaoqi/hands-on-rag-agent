# 金融 RAG + Agent 学习笔记（Day 3）

> 接 Day 2：把 Agent 包成 FastAPI 服务，加流式输出（SSE），再套一个简单的聊天前端。
> 今天做完之后，整个项目有了真正可以被访问的 HTTP 接口和可以在浏览器里用的界面。

---

## 0. 今日进度对照全局地图

1. 跑通一次 LLM 调用 ✅
2. 手动 RAG ✅
3. 自动检索 ✅
4. 持久化向量库 ✅
5. 把 RAG 变成 Agent ✅
6. **FastAPI 接口 + 流式输出 + 前端页面** ✅（今天）
7. evaluation / Docker / README ⬜

---

## 1. 前后端分离是什么意思

"前后端分离"这个词在今天之前是模糊的，今天算是踩了一遍：

| | 今天这个项目 | 生产级做法 |
|---|---|---|
| **后端** | `api.py`（FastAPI，跑在 `:8000`）| 同，暴露 REST 接口 |
| **前端** | `index.html`（单文件，直接双击浏览器打开）| React/Vue + Vite，开发时跑在 `:5173`，打包输出 `dist/` |
| **通信** | 浏览器直接 `fetch` 打后端 | 开发时 Vite proxy 转发 `/api/*`；生产时静态文件放 CDN，后端单独部署 |
| **接口** | HTTP JSON + SSE | 同 |

**今天这种单文件前端**：零依赖、零构建，适合学习和内部工具。  
**生产做法**：前端加 React 是为了组件化、状态管理、类型安全，代价是要跑一个 Node.js 开发服务器和构建工具，但接口层逻辑完全一样。

**核心结论**：前后端分离 = **接口定义清楚（URL + 请求/响应格式）**，前后端各自独立开发和部署。今天这个项目已经是前后端分离的，只是前端还没上框架。

---

## 2. FastAPI 基础结构

`api.py` 的主干：

```python
from fastapi import FastAPI
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- 启动逻辑（yield 前）---
    # 加载向量库、构建 Agent，存到全局 _app_state
    yield
    # --- 关闭逻辑（yield 后）---
    _app_state.clear()

app = FastAPI(lifespan=lifespan)
```

**关键设计：单例 Agent**。向量库 + Agent 只在服务启动时加载一次，存在 `_app_state` 字典里，之后每个请求共用同一个实例，避免每次请求重新加载 ChromaDB 和重新创建 LangGraph 图（慢且浪费）。

### Pydantic 数据模型

```python
from pydantic import BaseModel

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    used_rag: bool
    sources: list[str]
```

FastAPI 用 Pydantic 自动做**请求校验**和**响应序列化**——传进来的 JSON 自动对应到 Python 对象，类型不对直接 422 报错，不用自己写 if 判断。

### CORS 中间件

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # 生产环境要改成具体域名
    allow_methods=["*"],
    allow_headers=["*"],
)
```

**为什么需要**：浏览器的安全策略（同源策略）默认不允许 `file://` 或 `localhost:5173` 的页面请求 `localhost:8000` 的接口。CORS 中间件在响应头里加 `Access-Control-Allow-Origin`，告诉浏览器"我允许你跨域"。

---

## 3. 两种接口：同步 vs 流式

### 3.1 同步接口（`POST /chat`）

```python
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    result = await agent.ainvoke({"messages": [HumanMessage(content=req.question)]})
    # 等 Agent 全部跑完，再一次性返回
    ...
```

- `ainvoke`：LangGraph Agent 的**异步版 invoke**，等所有步骤（思考 → 检索 → 再思考 → 回答）全部完成才返回。
- 适合：回答很快的场景，或后续要对结果做处理再返回。
- 缺点：用户要等所有内容生成完才看到任何东西，体验像"转圈圈"。

### 3.2 流式接口（`POST /chat/stream`）—— SSE

```python
from fastapi.responses import StreamingResponse

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    return StreamingResponse(
        _sse_generator(req.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

**SSE（Server-Sent Events）** 是 HTTP 的一个特性：服务端可以在**一个 HTTP 连接上持续推送数据**，每条消息格式是：

```
data: {"type": "token", "content": "REST"}\n\n
```

- 每条消息以 `data: ` 开头，以 `\n\n`（两个换行）结尾
- `ensure_ascii=False`：让中文直接输出，不转成 `\uXXXX` 转义序列
- `X-Accel-Buffering: no`：关闭 Nginx 的缓冲，确保数据立即转发，不被积攒成一批再发

**为什么不用 WebSocket**：SSE 是单向推送（服务端 → 客户端），实现更简单，HTTP 原生支持，够用了。WebSocket 是双向实时通信，用在需要客户端也频繁向服务端发消息的场景（实时聊天室、在线协作文档）。

### 3.3 用 `astream_events` 获取流式事件

LangGraph Agent 的 `astream_events` 会在执行过程中持续吐出事件，我们关心三种：

```python
async for event in agent.astream_events({"messages": [...]}, version="v2"):
    kind = event["event"]
    name = event.get("name", "")

    if kind == "on_tool_start" and name == "search_course_notes":
        # Agent 刚决定要检索，此时把检索词推给前端
        query = event["data"]["input"]["query"]
        yield _sse({"type": "searching", "query": query})

    elif kind == "on_tool_end" and name == "search_course_notes":
        # 检索完成，提取来源
        yield _sse({"type": "sources", "sources": [...]})

    elif kind == "on_chat_model_stream":
        # LLM 每吐一小段文字触发一次，实现打字机效果
        text = event["data"]["chunk"].content
        yield _sse({"type": "token", "content": text})
```

**事件流时序**：
```
searching（检索词）
  → sources（命中的课件来源）
  → token token token...（LLM 逐字生成回答）
  → done
```

---

## 4. 前端：原生 JS + SSE

不用框架，单文件 `index.html`。前端接收 SSE 的关键代码：

```javascript
const res = await fetch('/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: q }),
});

const reader = res.body.getReader();   // 拿到可读流
const decoder = new TextDecoder();
let buf = '';

while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buf += decoder.decode(value, { stream: true });
    const parts = buf.split('\n\n');
    buf = parts.pop();  // 最后一段可能不完整，留着等下一批

    for (const part of parts) {
        if (!part.startsWith('data: ')) continue;
        const ev = JSON.parse(part.slice(6));
        // 根据 ev.type 分别处理...
    }
}
```

**为什么不用 `EventSource`**：浏览器原生的 `EventSource` 只支持 GET 请求，我们的接口是 POST（需要传 body），所以用 `fetch` + `ReadableStream` 手动读。

### Markdown 渲染

LLM 输出的是 Markdown 格式（有 `**加粗**`、`### 标题`、列表、代码块），需要渲染成 HTML：

```javascript
// 引入 marked.js（CDN）
<script src="https://cdn.jsdelivr.net/npm/marked@9/marked.min.js"></script>

function renderMd(text) {
    const tmp = document.createElement('div');
    tmp.innerHTML = marked.parse(text);
    // marked 对有空行的列表（loose list）会把每个 <li> 包进 <p>
    // <p> 自带上下 margin，造成列表间距过大，用 DOM 直接拆掉
    tmp.querySelectorAll('li > p').forEach(p => {
        while (p.firstChild) p.parentNode.insertBefore(p.firstChild, p);
        p.remove();
    });
    return tmp.innerHTML;
}
```

---

## 5. 今天踩过的坑（附真正原因）

| 坑 | 表面现象 | 真正原因 | 解法 |
|---|---|---|---|
| `429 RESOURCE_EXHAUSTED` | API 调用失败 | 把模型名从 `gemini-3.1-flash-lite` 改成了 `gemini-2.0-flash-lite`，新名字在这个 key 下没有配额 | 改回原来的模型名 |
| PowerShell `curl` 报错 | 参数格式错误 | PowerShell 里 `curl` 是 `Invoke-WebRequest` 的别名，语法和 bash curl 不同 | 用 `Invoke-RestMethod`（`irm`） |
| `on_tool_end` 的 `output` 报 `TypeError` | `expected string, got ToolMessage` | LangGraph v2 事件里 `output` 是 `ToolMessage` 对象，不是字符串 | `raw.content if hasattr(raw, "content") else str(raw)` |
| 列表间距超大 | 渲染出来每条之间有大空行 | `white-space: pre-wrap` 把 marked 生成的 HTML 标签间 `\n` 当成真实换行渲染出来了 | 把 `pre-wrap` 只留给用户气泡（纯文本），助手气泡渲染的是 HTML，不需要它 |
| 列表间距修了好几次没效果 | CSS 改了不生效 | 浏览器缓存了旧版 HTML | 每次改前端后用 `Ctrl+Shift+R` 硬刷新 |

> **调试心法**：列表间距那个坑绕了很多圈（先改 `li > p` margin → 再加 `renderMd` 正则 → 再换 DOM unwrap），最后是打开 F12 选中有问题的元素，直接看 Computed 盒模型，才发现真凶是 `white-space: pre-wrap`，不是 `<p>` 的 margin。**遇到 CSS 问题，比猜代码更快的路是 DevTools 直接看。**

---

## 6. 今天学到的核心概念清单

- **FastAPI lifespan**：`yield` 前是启动，`yield` 后是关闭；单例放 `_app_state`，整个服务共用
- **Pydantic BaseModel**：自动做请求校验和响应序列化，FastAPI 的基础
- **CORS**：浏览器同源策略限制跨域请求；`CORSMiddleware` 在响应头加白名单解决
- **`ainvoke` vs `astream_events`**：前者等全部跑完再返回；后者实时推事件，适合流式 UI
- **SSE 格式**：`data: {json}\n\n`，HTTP 原生支持，适合服务端单向推流，比 WebSocket 简单
- **`astream_events` 三类事件**：`on_tool_start`（工具调用前）/ `on_tool_end`（工具返回后）/ `on_chat_model_stream`（LLM 吐字）
- **Markdown 渲染**：`marked.js` 把 LLM 输出的 md 转 HTML；loose list 的 `<p>` 问题用 DOM unwrap 解决
- **`fetch` 手动读 SSE**：`EventSource` 不支持 POST，用 `fetch` + `ReadableStream.getReader()` 手动解析

---

## 7. 下次从这里继续

**第七步：LLM-as-Judge 评测**
- 给 RAG 回答打两个分：**忠实度（faithfulness）**（回答有没有跑出检索内容范围）和**相关度（relevance）**（有没有答到点上）
- 用另一个 LLM 调用来评判主 LLM 的输出——这是 RAG 工程里很常用的自动化评测套路
- 这一步做完之后，才能说这个 RAG 是"可信的"，而不只是"能跑的"

**之后的路**：
- Docker 容器化（把 Python 环境、向量库、API 打包成一个镜像）
- README 完善 + GitHub 发布

---

## 附：今天创建 / 修改的文件

| 文件 | 作用 |
|---|---|
| `api.py` | FastAPI 服务：`GET /health`、`POST /chat`（同步）、`POST /chat/stream`（SSE 流式） |
| `index.html` | 单文件聊天前端：流式展示回答 + 来源 badge + Markdown 渲染 |
