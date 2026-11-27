"""
FastAPI RAG 服务：暴露 HTTP 接口，支持同步和流式（SSE）两种模式。

启动：uvicorn api:app --reload
端口：http://localhost:8000
文档：http://localhost:8000/docs
"""

import asyncio
import json                          # 把 Python dict 转成 JSON 字符串，用于 SSE 格式化
import os                            # 读取 Docker/本地环境变量
from collections.abc import Callable
from pathlib import Path             # 定位与 api.py 同目录的前端文件
from uuid import uuid4               # 当调用方没传 session_id 时生成临时会话 ID
from weakref import WeakValueDictionary
from contextlib import asynccontextmanager, suppress

# 限制 checkpoint 反序列化范围，数据库文件被篡改时更安全。
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from dotenv import load_dotenv       # 从 .env 文件读取环境变量
from fastapi import FastAPI, HTTPException          # FastAPI 主框架 + HTTP 错误响应
from fastapi.middleware.cors import CORSMiddleware  # 跨域中间件，允许浏览器前端访问
from fastapi.responses import FileResponse, StreamingResponse  # 首页与 SSE 流式响应
from langchain.agents import create_agent           # 创建会自主调用工具的 Agent
from langchain.agents.middleware import SummarizationMiddleware, after_agent
from langchain_chroma import Chroma                 # ChromaDB 向量库的 LangChain 封装
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, RemoveMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # SQLite 持久化会话消息
from pydantic import BaseModel, Field, model_validator

from conversation_store import ConversationStore, StudyConflict
from course_study import (
    ASK_QUIZ_TOPIC, CourseTurn, Evidence, Grade, StudyState, StudyUpdate, Submission,
    ask_quiz_topic, grade_result, is_topicless_quiz_request, lesson_result, load_skill,
    logger as study_logger, publish_course_result,
)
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
_session_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

def _session_lock(session_id: str) -> asyncio.Lock:
    return _session_locks.setdefault(session_id, asyncio.Lock())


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


SKILL_PATH = Path(__file__).resolve().parent / "skills" / "course-notes-search" / "SKILL.md"
STUDY_PROMPT = """
- course-explain：用户要求按课件讲解、比较概念或为明确的主题出题时，用于讲解和练习。
- quiz-review：仅在收到本轮程序判错通知时，用于复习实际答错的题目。
出题前先从本轮请求或同一会话的上文确定主题。刚回答过一个清楚的课件知识点时，“帮我出一道练习题”这类承接请求直接沿用该知识点，即使用户没有重复名称。找不到明确主题时，先调用 ask_quiz_topic，之后结束本轮。题型、难度、题数均不算主题。
如果程序提示正在等待出题知识点，用户只回复一个知识点或章节即表示要按它出题，沿用之前明确提出的题数等要求。如果用户改问其他问题，按新问题回答。只要求出题时直接提交题目，省略长篇讲解。
满足条件时先调用 load_skill(name)，再按它返回的说明操作。
已加载学习技能后，通过 publish_course_result 提交学习结果，结束时不要在直接回复中重复结果或题目。
普通课件问答继续使用 search_course_notes 并直接回答。
"""


@after_agent
async def keep_public_study_memory(state, runtime):
    turn: CourseTurn = runtime.context
    if not turn.loaded and not turn.review_question and not turn.needs_quiz_topic:
        return None
    messages = state["messages"]
    last_human = max(i for i, message in enumerate(messages) if isinstance(message, HumanMessage))
    draft = turn.draft
    summary = ASK_QUIZ_TOPIC if turn.needs_quiz_topic else (
        draft.explanation if draft and draft.explanation else "本轮已更新学习进度。"
    )
    return {
        "messages": [
            *(RemoveMessage(id=message.id) for message in messages[last_human + 1:]),
            AIMessage(content=summary),
        ],
    }


def _build_agent(retriever, reranker, checkpointer):
    # 把 retriever 闭包进工具函数，避免用全局变量
    @tool
    async def search_course_notes(query: str, runtime: ToolRuntime[CourseTurn]) -> str:
        """
        在数据服务课件向量库中搜索相关内容。
        当需要回答课程知识点、概念定义、算法细节时调用。
        query 应为简洁的中英文关键词或短句。
        """
        turn = runtime.context
        if turn.needs_quiz_topic:
            return "请等用户指定出题知识点。"
        event = {"type": "searching"}
        if not turn.loaded and not turn.review_question:
            event["query"] = query
        turn.emit(event)
        candidates = await retriever.ainvoke(query)  # 第一阶段：向量召回 RETRIEVAL_K 个候选
        docs = await _rerank(query, candidates, reranker)  # 第二阶段：语义精排取 Top-K
        parts = []
        sources = []
        for doc in docs:
            src = str(doc.metadata.get("source") or "").replace("\\", "/").split("/")[-1]
            page = doc.metadata.get("page")
            index = len(turn.evidence) + 1
            if src and type(page) is int and page >= 0:
                # PyPDFDirectoryLoader 的 page 从 0 开始，引用用 PDF 阅读器的一基页码。
                source = f"{src} 第{page + 1}页"
                turn.evidence[index] = Evidence(source=source, text=doc.page_content)
                sources.append(source)
            else:
                source = f"{src or '未知文件'}（页码未知）"
                turn.evidence[index] = None
            parts.append(f"[{index}] {source}\n{doc.page_content}")
        turn.searches.append({"query": query, "sources": list(dict.fromkeys(sources))})
        return "\n\n".join(parts) or "向量库中未找到相关内容。"

    system_prompt = SKILL_PATH.read_text(encoding="utf-8").split("---\n", 2)[2].strip()

    llm = create_chat_model(temperature=0.2)
    summary_llm = create_chat_model(temperature=0, model=SUMMARY_MODEL)
    # temperature=0.2：接近 0 表示回答更确定、不乱发挥；1.0 附近更有创意但容易编造
    return create_agent(
        llm,
        [search_course_notes, load_skill, publish_course_result, ask_quiz_topic],
        system_prompt=system_prompt + "\n" + STUDY_PROMPT,
        context_schema=CourseTurn,
        middleware=[
            keep_public_study_memory,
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
    question: str | None = Field(default=None, min_length=1, max_length=MAX_QUESTION_CHARS)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    quiz_answer: Submission | None = None

    @model_validator(mode="after")
    def validate_input(self):
        if (self.question is None) == (self.quiz_answer is None):
            raise ValueError("请提供 question 或 quiz_answer。")
        if self.quiz_answer and not self.session_id:
            raise ValueError("提交选项时需要 session_id。")
        return self


class ChatResponse(BaseModel):
    answer: str        # LLM 生成的最终回答
    used_rag: bool     # 是否触发了检索（True = Agent 调用了 search_course_notes）
    sources: list[str] # 检索命中的来源列表，如 ["Week5_REST.pdf 第3页"]
    session_id: str    # 会话 ID，后续请求携带它才能读到之前的对话
    study: StudyUpdate | None = None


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
    study: StudyUpdate | None = None


class ConversationDetail(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[StoredChatMessage]


def _session_config(session_id: str) -> dict:
    """LangGraph 用 thread_id 区分不同会话的记忆。"""
    return {"configurable": {"thread_id": session_id}}


async def _run_turn(
    req: ChatRequest,
    session_id: str,
    emit: Callable[[dict], None],
    emit_token: Callable[[str], None] | None = None,
) -> tuple[ChatResponse, bool]:
    agent = _app_state["agent"]
    store: ConversationStore = _app_state["conversation_store"]
    async with _session_lock(session_id):
        version, raw_state = await store.get_study(session_id)
        state = StudyState.model_validate(raw_state)
        question = state.current
        grade = None
        if req.quiz_answer:
            if question is None or question.id != req.quiz_answer.question_id:
                raise HTTPException(status_code=409, detail="这道题已提交或不再待答，请刷新会话。")
            selected = req.quiz_answer.option
            grade = Grade(
                question_id=question.id, number=question.number, selected=selected,
                correct=question.correct, is_correct=selected == question.correct,
            )
        wrong = grade is not None and not grade.is_correct
        turn = CourseTurn(emit=emit, review_question=question if wrong else None, grade=grade)
        request_text = req.question if grade is None else f"我选 {grade.selected}"
        prior_course_question = None
        if req.question is not None and is_topicless_quiz_request(req.question):
            prior_course_question = await store.latest_grounded_question(session_id)
            turn.needs_quiz_topic = prior_course_question is None
        messages = None
        if not turn.needs_quiz_topic and (grade is None or wrong):
            if wrong:
                emit({"type": "study_progress", "progress": f"第 {grade.number} 题答错 → 正在复习错题"})
            agent_input = (
                f"程序已判定本轮第 {grade.number} 题答错。请加载 quiz-review 读取错题记录。"
                if wrong else request_text
            )
            if prior_course_question:
                agent_input = (
                    f"同一会话前一轮有课件依据的用户问题：{prior_course_question}\n"
                    f"用户本轮请求：{request_text}\n"
                    "请沿用前一轮可确定的知识点，按本轮请求查课件并出题。"
                    "如果前一轮没有清楚的主题，再询问用户。"
                )
            elif grade is None and state.pending_quiz_request:
                agent_input = (
                    f"程序提示：正在等待用户指定出题知识点。先前请求：{state.pending_quiz_request}\n"
                    f"用户本轮消息：{request_text}"
                )
            try:
                model_input = {"messages": [HumanMessage(content=agent_input)]}
                config = _session_config(session_id)
                if emit_token is None or wrong or prior_course_question:
                    result = await agent.ainvoke(model_input, config=config, context=turn, durability="exit")
                    messages = result["messages"]
                else:
                    async for mode, data in agent.astream(
                        model_input, config=config, context=turn, durability="exit",
                        stream_mode=["messages", "values"],
                    ):
                        if mode == "values":
                            messages = data["messages"]
                        elif not turn.loaded and not turn.needs_quiz_topic:
                            chunk, metadata = data
                            if (
                                metadata.get("langgraph_node") == "model"
                                and isinstance(chunk, AIMessageChunk)
                                and not chunk.tool_call_chunks
                            ):
                                if text := _extract_text(chunk.content):
                                    emit_token(text)
            except Exception as exc:
                print(f"模型请求失败：{exc}")
                raise HTTPException(status_code=502, detail=_friendly_model_error(exc)) from exc

        update = None
        if grade:
            answer, sources, update, action = grade_result(turn, state, question, grade)
        elif turn.needs_quiz_topic:
            state.pending_quiz_request = request_text
            answer, sources, action = ASK_QUIZ_TOPIC, [], "await_quiz_topic"
            update = StudyUpdate(
                progress="等待指定知识点", question=question.public() if question else None,
            )
        elif "course-explain" in turn.loaded:
            answer, sources, update, action = lesson_result(turn, state, request_text)
        else:
            answer = _extract_text(messages[-1].content)
            sources = list(dict.fromkeys(source for search in turn.searches for source in search["sources"]))

        used_rag = bool(turn.searches)
        if update:
            audit = turn.audit(update, action, sources)
            try:
                await store.append_exchange(
                    session_id, request_text, answer, used_rag, sources,
                    study_state=state.model_dump(), study_version=version,
                    study_update=update.model_dump(), study_audit=audit,
                )
            except StudyConflict as exc:
                raise HTTPException(status_code=409, detail="练习已更新，请刷新会话。") from exc
            study_logger.info("course_turn %s", json.dumps(
                {"session_id": session_id, **audit}, ensure_ascii=False,
            ))
            saved = True
        else:
            try:
                await store.append_exchange(session_id, request_text, answer, used_rag, sources)
                saved = True
            except Exception as exc:
                print(f"保存会话记录失败：{exc}")
                saved = False

    return ChatResponse(
        answer=answer, sources=sources, used_rag=used_rag, session_id=session_id, study=update,
    ), saved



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
    if "agent" not in _app_state:
        raise HTTPException(status_code=503, detail="Agent 未就绪")
    response, _ = await _run_turn(req, req.session_id or str(uuid4()), lambda event: None)
    return response


async def _sse_generator(req: ChatRequest, session_id: str):
    events: asyncio.Queue[dict | None] = asyncio.Queue()
    streamed_parts: list[str] = []

    def emit_token(text: str):
        streamed_parts.append(text)
        events.put_nowait({"type": "token", "content": text})

    async def run():
        try:
            response, saved = await _run_turn(req, session_id, events.put_nowait, emit_token)
            if response.sources:
                events.put_nowait({"type": "sources", "sources": response.sources})
            streamed = "".join(streamed_parts)
            if response.answer.startswith(streamed):
                if remaining := response.answer[len(streamed):]:
                    emit_token(remaining)
            else:
                events.put_nowait({"type": "token", "content": response.answer, "replace": True})
            if response.study:
                events.put_nowait({"type": "study", **response.study.model_dump()})
            if not saved:
                events.put_nowait({"type": "warning", "message": "回答已生成，但会话记录保存失败。"})
            events.put_nowait({"type": "done", "session_id": session_id})
        except HTTPException as exc:
            events.put_nowait({"type": "error", "message": exc.detail, "status": exc.status_code})
        except Exception:
            study_logger.exception("保存课程会话失败")
            events.put_nowait({"type": "error", "message": "会话处理失败，请稍后重试。"})
        finally:
            events.put_nowait(None)

    worker = asyncio.create_task(run())
    try:
        while (event := await events.get()) is not None:
            yield _sse(event)
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker



def _sse(data: dict) -> str:
    # SSE 协议格式：每条消息必须以 "data: " 开头，以 "\n\n" 结尾
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    # ensure_ascii=False：让中文直接输出，不转成 \uXXXX 转义序列


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    流式聊天（Server-Sent Events）。

    事件类型：
    - `searching`：Agent 正在检索，普通问答可附带 query
    - `sources`：检索到的来源列表
    - `token`：回答增量，`replace: true` 表示以保存的正文替换已显示文字
    - `study_progress` / `study`：学习进度，以及可展示的题目和判题结果
    - `error`：模型服务失败，附带可读错误信息
    - `warning`：回答成功，但页面聊天记录保存失败
    - `done`：流结束
    """
    if "agent" not in _app_state:
        raise HTTPException(status_code=503, detail="Agent 未就绪")

    return StreamingResponse(
        _sse_generator(req, req.session_id or str(uuid4())),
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
    async with _session_lock(session_id):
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
    async with _session_lock(session_id):
        await checkpointer.adelete_thread(session_id)
        await store.delete_conversation(session_id)
    return {"status": "cleared", "session_id": session_id}
