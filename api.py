"""
FastAPI RAG 服务：暴露 HTTP 接口，支持同步和流式（SSE）两种模式。

启动：uvicorn api:app --reload
端口：http://localhost:8000
文档：http://localhost:8000/docs
"""

import json                          # 把 Python dict 转成 JSON 字符串，用于 SSE 格式化
import re                            # 正则表达式，用于从工具输出里提取来源信息
from contextlib import asynccontextmanager  # 用来写 async with 形式的生命周期钩子

from dotenv import load_dotenv       # 从 .env 文件读取环境变量（GOOGLE_API_KEY 等）
from fastapi import FastAPI, HTTPException          # FastAPI 主框架 + HTTP 错误响应
from fastapi.middleware.cors import CORSMiddleware  # 跨域中间件，允许浏览器前端访问
from fastapi.responses import StreamingResponse     # 流式响应，用于 SSE
from langchain_chroma import Chroma                 # ChromaDB 向量库的 LangChain 封装
from langchain_core.messages import HumanMessage, ToolMessage  # 消息类型：用户消息、工具返回消息
from langchain_core.tools import tool              # 把普通函数变成 Agent 可调用的工具
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings  # Gemini LLM + 向量嵌入模型
from langgraph.prebuilt import create_react_agent  # 创建 ReAct 风格的 Agent（会自己决定要不要调工具）
from pydantic import BaseModel       # 数据校验，定义请求/响应的字段结构

load_dotenv()  # 加载 .env，把 GOOGLE_API_KEY 注入到环境变量里

CHROMA_DIR = "chroma_db"  # 向量库存放目录
TOP_K = 4                 # 每次检索返回最相关的 4 个文档片段

_app_state: dict = {}  # 全局单例：存放 agent 和向量库数量，避免每次请求重新加载

# 匹配工具返回文本里的来源标记，格式如 "[1] Week5_REST.pdf 第3页"
SOURCE_PATTERN = re.compile(r"^\[(\d+)\]\s+(.+?第.+?页)", re.MULTILINE)


def _parse_sources(tool_output: str) -> list[str]:
    # 用正则找出所有 "[N] 文件名 第N页" 格式的来源，返回去重后的列表
    return [m.group(2).strip() for m in SOURCE_PATTERN.finditer(tool_output)]


def _extract_text(content) -> str:
    # Gemini 有时返回 list[dict] 格式的 content，需要手动把 text 字段拼在一起
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return content or ""


def _build_agent(retriever):
    # 把 retriever 闭包进工具函数，避免用全局变量
    @tool
    def search_course_notes(query: str) -> str:
        """
        在深度学习课件向量库中搜索相关内容。
        当需要回答课程知识点、概念定义、算法细节时调用。
        query 应为简洁的中英文关键词或短句。
        """
        docs = retriever.invoke(query)  # 用查询语句做向量相似度搜索，返回 TOP_K 个文档片段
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

    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.2)
    # temperature=0.2：接近 0 表示回答更确定、不乱发挥；1.0 附近更有创意但容易编造
    return create_react_agent(llm, [search_course_notes], prompt=system_prompt)
    # create_react_agent：LangGraph 内置的 ReAct Agent
    # ReAct = Reasoning + Acting，LLM 自己判断：要不要调工具、调什么、调几次


@asynccontextmanager
async def lifespan(app: FastAPI):
    # lifespan 是 FastAPI 的生命周期钩子：yield 前是启动逻辑，yield 后是关闭逻辑
    print("加载向量库...")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")  # 向量化模型，把文字转成数字向量
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)  # 从磁盘加载已有向量库
    count = vectorstore._collection.count()  # 获取向量库里存了多少条数据

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})  # 封装成 retriever 接口，固定每次返回 TOP_K 条
    _app_state["agent"] = _build_agent(retriever)   # 构建 Agent，存入全局 state，整个服务只创建一次
    _app_state["doc_count"] = count
    print(f"就绪：{count} 条向量已加载")
    yield  # 服务在这里运行，收到 Ctrl+C 后继续往下执行关闭逻辑
    _app_state.clear()  # 清理 state，释放资源


app = FastAPI(title="课程 RAG API", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # 允许任意域名的前端发请求（生产环境应改为具体域名）
    allow_methods=["*"],   # 允许 GET、POST 等所有 HTTP 方法
    allow_headers=["*"],   # 允许所有请求头（包括 Content-Type）
)


# ---------- 请求 / 响应模型 ----------

class ChatRequest(BaseModel):
    question: str  # 接收前端传来的问题字符串，FastAPI 自动做类型校验


class ChatResponse(BaseModel):
    answer: str        # LLM 生成的最终回答
    used_rag: bool     # 是否触发了检索（True = Agent 调用了 search_course_notes）
    sources: list[str] # 检索命中的来源列表，如 ["Week5_REST.pdf 第3页"]


# ---------- 路由 ----------

@app.get("/health")
async def health():
    if "agent" not in _app_state:
        raise HTTPException(status_code=503, detail="Agent 未就绪")
    return {"status": "ok", "doc_count": _app_state["doc_count"]}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """同步聊天：等待完整回答后一次性返回。"""
    agent = _app_state.get("agent")
    if not agent:
        raise HTTPException(status_code=503, detail="Agent 未就绪")

    result = await agent.ainvoke({"messages": [HumanMessage(content=req.question)]})
    # ainvoke：异步运行 Agent，等待所有步骤（思考→检索→再思考→回答）全部完成
    messages = result["messages"]  # 取出完整的消息历史（包含用户消息、工具调用、工具结果、AI回答）

    sources: list[str] = []
    seen: set[str] = set()
    for m in messages:
        if isinstance(m, ToolMessage):  # ToolMessage 是工具执行完后返回的消息，内容是检索结果文本
            for src in _parse_sources(m.content):
                if src not in seen:    # 用 set 去重，同一个来源只记录一次
                    seen.add(src)
                    sources.append(src)

    used_rag = bool(sources) or any(isinstance(m, ToolMessage) for m in messages)
    answer = _extract_text(messages[-1].content)  # 最后一条消息就是 AI 的最终回答
    return ChatResponse(answer=answer, used_rag=used_rag, sources=sources)


async def _sse_generator(question: str):
    """产生 SSE 事件流：searching → sources → token → done。"""
    agent = _app_state["agent"]

    async for event in agent.astream_events(
        {"messages": [HumanMessage(content=question)]},
        version="v2",  # LangGraph 事件流协议版本，v2 更细粒度
    ):
        kind = event["event"]       # 事件类型，如 "on_tool_start"、"on_chat_model_stream"
        name = event.get("name", "") # 触发事件的组件名，如 "search_course_notes"

        if kind == "on_tool_start" and name == "search_course_notes":
            # Agent 刚决定要调用检索工具，此时把检索词推给前端显示"检索中..."
            query = event["data"].get("input", {}).get("query", "")
            yield _sse({"type": "searching", "query": query})

        elif kind == "on_tool_end" and name == "search_course_notes":
            # 检索完成，解析工具返回的文本，提取来源信息推给前端
            raw = event["data"].get("output", "")
            output = raw.content if hasattr(raw, "content") else str(raw)
            # output 有时是 ToolMessage 对象，有时是字符串，统一转成字符串
            sources = _parse_sources(output)
            if sources:
                yield _sse({"type": "sources", "sources": sources})

        elif kind == "on_chat_model_stream":
            # LLM 每生成一小段文字就触发一次，把这个片段立即推给前端（实现打字机效果）
            chunk = event["data"].get("chunk")
            if chunk and hasattr(chunk, "content"):
                text = _extract_text(chunk.content)
                if text:
                    yield _sse({"type": "token", "content": text})

    yield _sse({"type": "done"})  # 所有事件处理完，发送结束信号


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
    - `done`：流结束
    """
    if "agent" not in _app_state:
        raise HTTPException(status_code=503, detail="Agent 未就绪")

    return StreamingResponse(
        _sse_generator(req.question),  # 传入异步生成器，FastAPI 会逐条 yield 发送
        media_type="text/event-stream", # 告诉浏览器这是 SSE 流，不要等响应结束再处理
        headers={
            "Cache-Control": "no-cache",      # 禁止缓存，每次都要实时数据
            "X-Accel-Buffering": "no",        # 关闭 Nginx 的缓冲，确保数据立即转发给客户端
        },
    )
