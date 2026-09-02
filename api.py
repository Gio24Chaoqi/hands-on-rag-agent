"""
FastAPI RAG 服务：暴露 HTTP 接口，支持同步和流式（SSE）两种模式。

启动：uvicorn api:app --reload
端口：http://localhost:8000
文档：http://localhost:8000/docs
"""

import json                          # 把 Python dict 转成 JSON 字符串，用于 SSE 格式化
import os                            # 读取 Docker/本地环境变量
import re                            # 正则表达式，用于从工具输出里提取来源信息
from pathlib import Path             # 定位与 api.py 同目录的前端文件
from uuid import uuid4               # 当调用方没传 session_id 时生成临时会话 ID
from contextlib import asynccontextmanager  # 用来写 async with 形式的生命周期钩子

# 限制 checkpoint 反序列化范围，数据库文件被篡改时更安全。
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from dotenv import load_dotenv       # 从 .env 文件读取环境变量
from fastapi import FastAPI, HTTPException          # FastAPI 主框架 + HTTP 错误响应
from fastapi.middleware.cors import CORSMiddleware  # 跨域中间件，允许浏览器前端访问
from fastapi.responses import FileResponse, StreamingResponse  # 首页与 SSE 流式响应
from langchain.agents import create_agent           # 创建会自主调用工具的 Agent
from langchain.agents.middleware import SummarizationMiddleware  # 摘要旧历史并保留最近窗口
from langchain_chroma import Chroma                 # ChromaDB 向量库的 LangChain 封装
from langchain_core.messages import HumanMessage, ToolMessage  # 消息类型：用户消息、工具返回消息
from langchain_core.tools import tool              # 把普通函数变成 Agent 可调用的工具
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # SQLite 持久化会话消息
from pydantic import BaseModel, Field  # 数据校验，定义请求/响应的字段结构

from conversation_store import ConversationStore
from model_provider import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    RERANK_MODEL,
    SUMMARY_MODEL,
    DashScopeReranker,
    create_chat_model,
    create_embeddings,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db_bailian"))
MEMORY_DB_PATH = os.getenv(
    "MEMORY_DB_PATH",
    str(BASE_DIR / "memory_data" / "checkpoints.sqlite3"),
)
INDEX_FILE = BASE_DIR / "index.html"
RETRIEVAL_K = 12          # 第一阶段：向量检索尽量多召回一些候选
RERANK_TOP_K = 4          # 第二阶段：reranker 精排后只保留 4 个片段
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "8000"))
SUMMARY_TRIGGER_TOKENS = int(os.getenv("SUMMARY_TRIGGER_TOKENS", "24000"))
SUMMARY_KEEP_TOKENS = int(os.getenv("SUMMARY_KEEP_TOKENS", "8000"))
SUMMARY_SOURCE_TOKENS = int(os.getenv("SUMMARY_SOURCE_TOKENS", "16000"))

if min(
    MAX_QUESTION_CHARS,
    SUMMARY_TRIGGER_TOKENS,
    SUMMARY_KEEP_TOKENS,
    SUMMARY_SOURCE_TOKENS,
) <= 0:
    raise RuntimeError("上下文长度配置必须是正整数。")
if SUMMARY_KEEP_TOKENS >= SUMMARY_TRIGGER_TOKENS:
    raise RuntimeError("SUMMARY_KEEP_TOKENS 必须小于 SUMMARY_TRIGGER_TOKENS。")

SUMMARY_PROMPT = """你是对话记忆压缩器。请把下面的较早对话压缩成一份供后续回答使用的中文记忆。

必须保留：
- 用户明确提供的身份信息、偏好、约束和目标
- 已经确认的事实、决定、定义和重要结论
- 已完成的工作，以及仍待解决的问题
- 与当前课程问答相关的关键上下文

可以省略：寒暄、重复表达、无关细节和已经被后文纠正的旧信息。
不要回答对话中的问题，不要添加对话中没有的信息。只输出简洁、结构清晰的摘要。

需要压缩的历史：
{messages}
"""

_app_state: dict = {}  # 全局单例：存放 agent 和向量库数量，避免每次请求重新加载

# 匹配工具返回文本里的来源标记，格式如 "[1] Week5_REST.pdf 第3页"
SOURCE_PATTERN = re.compile(r"^\[(\d+)\]\s+(.+?第.+?页)", re.MULTILINE)


def _parse_sources(tool_output: str) -> list[str]:
    # 用正则找出所有 "[N] 文件名 第N页" 格式的来源，返回去重后的列表
    return [m.group(2).strip() for m in SOURCE_PATTERN.finditer(tool_output)]


def _extract_text(content) -> str:
    # 部分兼容接口会返回 list[dict] 格式的 content，需要手动拼接 text 字段
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return content or ""


def _select_ranked_docs(docs, ranked_ids: list[int], top_k: int):
    """把 reranker 返回的 1-based ID 转成文档列表。

    对越界、重复或漏掉的 ID 做容错，不让一次不完美的模型输出弄断检索。
    """
    selected = []
    seen: set[int] = set()
    for candidate_id in ranked_ids:
        index = candidate_id - 1
        if 0 <= index < len(docs) and index not in seen:
            seen.add(index)
            selected.append(docs[index])
        if len(selected) == top_k:
            return selected

    # reranker 若少返了 ID，按原始向量相似度顺序补齐。
    for index, doc in enumerate(docs):
        if index not in seen:
            selected.append(doc)
        if len(selected) == top_k:
            break
    return selected


async def _rerank(query: str, docs, reranker):
    """用百炼 qwen3-rerank 对向量召回候选做专用语义重排。"""
    if not docs:
        return []

    try:
        ranked_ids = await reranker.arank_ids(
            query=query,
            documents=[doc.page_content for doc in docs],
            top_n=RERANK_TOP_K,
        )
        return _select_ranked_docs(docs, ranked_ids, RERANK_TOP_K)
    except Exception as exc:
        # rerank 是增益层，失败时降级到原始向量排序，主问答仍可用。
        print(f"rerank 失败，已回退到向量排序：{exc}")
        return docs[:RERANK_TOP_K]


def _build_agent(retriever, reranker, checkpointer):
    # 把 retriever 闭包进工具函数，避免用全局变量
    @tool
    async def search_course_notes(query: str) -> str:
        """
        在数据服务课件向量库中搜索相关内容。
        当需要回答课程知识点、概念定义、算法细节时调用。
        query 应为简洁的中英文关键词或短句。
        """
        candidates = await retriever.ainvoke(query)  # 第一阶段：向量召回 RETRIEVAL_K 个候选
        docs = await _rerank(query, candidates, reranker)  # 第二阶段：语义精排取 Top-K
        if not docs:
            return "向量库中未找到相关内容。"
        parts = []
        for i, doc in enumerate(docs, 1):
            # 只取文件名部分，去掉前面的路径（兼容 Windows 和 Linux 路径分隔符）
            src = doc.metadata.get("source", "未知").split("\\")[-1].split("/")[-1]
            page = doc.metadata.get("page", "?")
            parts.append(f"[{i}] {src} 第{page}页\n{doc.page_content}")
        return "\n\n".join(parts)  # 把多个片段拼成一整段文字返回给 LLM

    system_prompt = """你是一个数据服务课程的智能学习助手。

你有一个工具 `search_course_notes`，可以在课件向量库中检索内容。
使用原则：
- 涉及课程知识点时，先调用工具检索，再综合回答
- 可以用不同关键词多次调用，以获取更全面的信息
- 如果检索结果不足以回答，诚实说明，不要编造
- 与课程无关的日常问题（打招呼、聊天等）直接回答，无需检索

回答用中文，条理清晰。"""

    llm = create_chat_model(temperature=0.2)
    summary_llm = create_chat_model(temperature=0, model=SUMMARY_MODEL)
    # temperature=0.2：接近 0 表示回答更确定、不乱发挥；1.0 附近更有创意但容易编造
    return create_agent(
        llm,
        [search_course_notes],
        system_prompt=system_prompt,
        middleware=[
            SummarizationMiddleware(
                model=summary_llm,
                trigger=("tokens", SUMMARY_TRIGGER_TOKENS),
                keep=("tokens", SUMMARY_KEEP_TOKENS),
                summary_prompt=SUMMARY_PROMPT,
                trim_tokens_to_summarize=SUMMARY_SOURCE_TOKENS,
            )
        ],
        checkpointer=checkpointer,
    )
    # create_agent：LangChain 当前的 Agent 入口
    # ReAct = Reasoning + Acting，LLM 自己判断：要不要调工具、调什么、调几次


@asynccontextmanager
async def lifespan(app: FastAPI):
    # lifespan 是 FastAPI 的生命周期钩子：yield 前是启动逻辑，yield 后是关闭逻辑
    print("加载向量库...")
    embeddings = create_embeddings()
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)  # 从磁盘加载已有向量库
    count = vectorstore._collection.count()  # 获取向量库里存了多少条数据

    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    reranker = DashScopeReranker()
    memory_path = Path(MEMORY_DB_PATH)
    memory_path.parent.mkdir(parents=True, exist_ok=True)

    # context manager 会在服务停止时关闭 SQLite 连接；setup() 预先创建表，
    # 也保证第一次操作就是“删除会话”时不会遇到表不存在。
    conversation_store = ConversationStore(memory_path)
    await conversation_store.open()
    try:
        async with AsyncSqliteSaver.from_conn_string(str(memory_path)) as checkpointer:
            await checkpointer.setup()
            _app_state["checkpointer"] = checkpointer
            _app_state["conversation_store"] = conversation_store
            _app_state["agent"] = _build_agent(retriever, reranker, checkpointer)
            _app_state["doc_count"] = count
            print(f"就绪：{count} 条向量已加载，记忆库 {memory_path}")
            yield  # 服务在这里运行，收到 Ctrl+C 后继续往下执行关闭逻辑
    finally:
        await conversation_store.close()
        await reranker.aclose()
        _app_state.clear()  # 清理 state，释放资源


app = FastAPI(title="课程 RAG API", version="2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # 允许任意域名的前端发请求（生产环境应改为具体域名）
    allow_methods=["*"],   # 允许 GET、POST 等所有 HTTP 方法
    allow_headers=["*"],   # 允许所有请求头（包括 Content-Type）
)


# ---------- 请求 / 响应模型 ----------

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class ChatResponse(BaseModel):
    answer: str        # LLM 生成的最终回答
    used_rag: bool     # 是否触发了检索（True = Agent 调用了 search_course_notes）
    sources: list[str] # 检索命中的来源列表，如 ["Week5_REST.pdf 第3页"]
    session_id: str    # 会话 ID，后续请求携带它才能读到之前的对话


class RenameSessionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class ConversationSummary(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class StoredChatMessage(BaseModel):
    id: int
    role: str
    content: str
    used_rag: bool
    sources: list[str]
    created_at: str


class ConversationDetail(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[StoredChatMessage]


def _session_config(session_id: str) -> dict:
    """LangGraph 用 thread_id 区分不同会话的记忆。"""
    return {"configurable": {"thread_id": session_id}}


async def _record_exchange(
    session_id: str,
    question: str,
    answer: str,
    used_rag: bool,
    sources: list[str],
) -> bool:
    """保存页面聊天记录；失败不影响已经生成好的模型回答。"""
    store: ConversationStore | None = _app_state.get("conversation_store")
    if store is None:
        return False
    try:
        await store.append_exchange(session_id, question, answer, used_rag, sources)
        return True
    except Exception as exc:
        print(f"保存会话记录失败：{exc}")
        return False


def _friendly_model_error(exc: Exception) -> str:
    """将模型 SDK 异常转换为可安全展示给用户的信息。"""
    error_text = str(exc).lower()
    if (
        "invalidapi-key" in error_text
        or "api_key_invalid" in error_text
        or "invalid_api_key" in error_text
        or "invalid token" in error_text
    ):
        return "百炼 API Key 无效，请检查 .env 中的 DASHSCOPE_API_KEY。"
    if "model_not_found" in error_text or "model not exist" in error_text:
        return "百炼模型不存在或尚未开通，请检查模型名称和业务空间。"
    if "resource_exhausted" in error_text or "quota" in error_text:
        return "百炼 API 额度或频率限制已触发，请稍后重试。"
    if "timeout" in error_text or "connection" in error_text or "network" in error_text:
        return "连接百炼 API 失败，请检查后端网络或百炼地域地址。"
    return "模型服务请求失败，请查看后端日志获取详细原因。"


# ---------- 路由 ----------

@app.get("/", include_in_schema=False)
async def home():
    """由 FastAPI 直接托管前端，Docker 中只需暴露一个端口。"""
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="index.html 不存在")
    return FileResponse(INDEX_FILE)

@app.get("/health")
async def health():
    if "agent" not in _app_state:
        raise HTTPException(status_code=503, detail="Agent 未就绪")
    return {
        "status": "ok",
        "doc_count": _app_state["doc_count"],
        "retrieval_k": RETRIEVAL_K,
        "rerank_top_k": RERANK_TOP_K,
        "provider": "aliyun-bailian",
        "chat_model": CHAT_MODEL,
        "summary_model": SUMMARY_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "rerank_model": RERANK_MODEL,
        "memory": "sqlite",
        "memory_db": Path(MEMORY_DB_PATH).name,
        "context_strategy": "summary_recent_window",
        "summary_trigger_tokens": SUMMARY_TRIGGER_TOKENS,
        "recent_window_tokens": SUMMARY_KEEP_TOKENS,
        "max_question_chars": MAX_QUESTION_CHARS,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """同步聊天：等待完整回答后一次性返回。"""
    agent = _app_state.get("agent")
    if not agent:
        raise HTTPException(status_code=503, detail="Agent 未就绪")

    session_id = req.session_id or str(uuid4())
    try:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=req.question)]},
            config=_session_config(session_id),
        )
    except Exception as exc:
        print(f"模型请求失败：{exc}")
        raise HTTPException(status_code=502, detail=_friendly_model_error(exc)) from exc
    # ainvoke：异步运行 Agent，等待所有步骤（思考→检索→再思考→回答）全部完成
    messages = result["messages"]  # 取出完整的消息历史（包含用户消息、工具调用、工具结果、AI回答）

    # checkpointer 返回的是整段会话；来源只统计本轮问题之后的工具消息。
    last_human_index = max(
        (i for i, message in enumerate(messages) if isinstance(message, HumanMessage)),
        default=-1,
    )
    current_messages = messages[last_human_index + 1:]

    sources: list[str] = []
    seen: set[str] = set()
    for m in current_messages:
        if isinstance(m, ToolMessage):  # ToolMessage 是工具执行完后返回的消息，内容是检索结果文本
            for src in _parse_sources(m.content):
                if src not in seen:    # 用 set 去重，同一个来源只记录一次
                    seen.add(src)
                    sources.append(src)

    used_rag = bool(sources) or any(isinstance(m, ToolMessage) for m in current_messages)
    answer = _extract_text(messages[-1].content)  # 最后一条消息就是 AI 的最终回答
    await _record_exchange(session_id, req.question, answer, used_rag, sources)
    return ChatResponse(answer=answer, used_rag=used_rag, sources=sources, session_id=session_id)


async def _sse_generator(question: str, session_id: str):
    """产生 SSE 事件流：searching → sources → token → done/error。"""
    agent = _app_state["agent"]
    answer_parts: list[str] = []
    collected_sources: list[str] = []
    seen_sources: set[str] = set()
    used_rag = False

    try:
        async for event in agent.astream_events(
            {"messages": [HumanMessage(content=question)]},
            config=_session_config(session_id),
            version="v2",  # LangGraph 事件流协议版本，v2 更细粒度
        ):
            kind = event["event"]       # 事件类型，如 "on_tool_start"、"on_chat_model_stream"
            name = event.get("name", "") # 触发事件的组件名，如 "search_course_notes"

            if kind == "on_tool_start" and name == "search_course_notes":
                used_rag = True
                query = event["data"].get("input", {}).get("query", "")
                yield _sse({"type": "searching", "query": query})

            elif kind == "on_tool_end" and name == "search_course_notes":
                raw = event["data"].get("output", "")
                output = raw.content if hasattr(raw, "content") else str(raw)
                sources = _parse_sources(output)
                for source in sources:
                    if source not in seen_sources:
                        seen_sources.add(source)
                        collected_sources.append(source)
                if sources:
                    yield _sse({"type": "sources", "sources": sources})

            elif (
                kind == "on_chat_model_stream"
                and "reranker" not in event.get("tags", [])
                and event.get("metadata", {}).get("lc_source") != "summarization"
            ):
                chunk = event["data"].get("chunk")
                if chunk and hasattr(chunk, "content"):
                    text = _extract_text(chunk.content)
                    if text:
                        answer_parts.append(text)
                        yield _sse({"type": "token", "content": text})

    except Exception as exc:
        print(f"流式模型请求失败：{exc}")
        yield _sse({"type": "error", "message": _friendly_model_error(exc)})
        return

    saved = await _record_exchange(
        session_id,
        question,
        "".join(answer_parts),
        used_rag,
        collected_sources,
    )
    if not saved:
        yield _sse({"type": "warning", "message": "回答已生成，但会话记录保存失败。"})
    yield _sse({"type": "done", "session_id": session_id})


def _sse(data: dict) -> str:
    # SSE 协议格式：每条消息必须以 "data: " 开头，以 "\n\n" 结尾
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    # ensure_ascii=False：让中文直接输出，不转成 \uXXXX 转义序列


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    流式聊天（Server-Sent Events）。

    事件类型：
    - `searching`：Agent 正在检索，附带 query
    - `sources`：检索到的来源列表
    - `token`：LLM 生成的文字片段（逐字流式）
    - `error`：模型服务失败，附带可读错误信息
    - `warning`：回答成功，但页面聊天记录保存失败
    - `done`：流结束
    """
    if "agent" not in _app_state:
        raise HTTPException(status_code=503, detail="Agent 未就绪")

    return StreamingResponse(
        _sse_generator(req.question, req.session_id or str(uuid4())),
        media_type="text/event-stream", # 告诉浏览器这是 SSE 流，不要等响应结束再处理
        headers={
            "Cache-Control": "no-cache",      # 禁止缓存，每次都要实时数据
            "X-Accel-Buffering": "no",        # 关闭 Nginx 的缓冲，确保数据立即转发给客户端
        },
    )


@app.get("/sessions", response_model=list[ConversationSummary])
async def list_sessions():
    """按最近更新时间返回左侧栏会话列表。"""
    store: ConversationStore | None = _app_state.get("conversation_store")
    if store is None:
        raise HTTPException(status_code=503, detail="会话记录层未就绪")
    return await store.list_conversations()


@app.get("/sessions/{session_id}", response_model=ConversationDetail)
async def get_session(session_id: str):
    """加载一个会话的完整页面聊天记录。"""
    store: ConversationStore | None = _app_state.get("conversation_store")
    if store is None:
        raise HTTPException(status_code=503, detail="会话记录层未就绪")
    conversation = await store.get_conversation(session_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return conversation


@app.patch("/sessions/{session_id}", response_model=ConversationSummary)
async def rename_session(session_id: str, req: RenameSessionRequest):
    """重命名左侧栏中的会话。"""
    store: ConversationStore | None = _app_state.get("conversation_store")
    if store is None:
        raise HTTPException(status_code=503, detail="会话记录层未就绪")
    try:
        renamed = await store.rename_conversation(session_id, req.title)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not renamed:
        raise HTTPException(status_code=404, detail="会话不存在")
    conversation = await store.get_conversation(session_id)
    return {
        **{key: conversation[key] for key in ("session_id", "title", "created_at", "updated_at")},
        "message_count": len(conversation["messages"]),
    }


@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """同时删除 LangGraph 记忆、会话标题和完整页面聊天记录。"""
    checkpointer = _app_state.get("checkpointer")
    store: ConversationStore | None = _app_state.get("conversation_store")
    if not checkpointer or store is None:
        raise HTTPException(status_code=503, detail="记忆层未就绪")
    await checkpointer.adelete_thread(session_id)
    await store.delete_conversation(session_id)
    return {"status": "cleared", "session_id": session_id}
