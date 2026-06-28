"""
RAG Agent：LLM 自己决定要不要检索、检索什么、检索几次。
对比 rag_persistent.py（永远强制检索），Agent 版本更灵活：
  - 简单问候 → 直接回答，不浪费检索
  - 复杂问题 → 可以用不同关键词多次搜索
  - 课件里没有的内容 → 明确告知，而不是硬凑
"""

from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

load_dotenv()

CHROMA_DIR = "chroma_db"
TOP_K = 4

# --- 全局状态（tool 里共享）---
_retriever = None
_retrieved_docs = []   # 记录每次问答中所有检索到的 docs


def format_docs(docs):
    parts = []
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "未知").split("\\")[-1].split("/")[-1]
        page = doc.metadata.get("page", "?")
        parts.append(f"[{i}] {src} 第{page}页\n{doc.page_content}")
    return "\n\n".join(parts)


@tool
def search_course_notes(query: str) -> str:
    """
    在深度学习课件向量库中搜索相关内容。
    当需要回答课程知识点、概念定义、算法细节时调用。
    query 应为简洁的中英文关键词或短句。
    """
    global _retrieved_docs
    docs = _retriever.invoke(query)
    _retrieved_docs.extend(docs)
    if not docs:
        return "向量库中未找到相关内容。"
    return format_docs(docs)


SYSTEM_PROMPT = """你是一个深度学习课程的智能学习助手。

你有一个工具 `search_course_notes`，可以在课件向量库中检索内容。
使用原则：
- 涉及课程知识点时，先调用工具检索，再综合回答
- 可以用不同关键词多次调用，以获取更全面的信息
- 如果检索结果不足以回答，诚实说明，不要编造
- 与课程无关的日常问题（打招呼、聊天等）直接回答，无需检索

回答用中文，条理清晰。"""


def build_agent(retriever):
    global _retriever
    _retriever = retriever

    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.2)
    return create_react_agent(llm, [search_course_notes], prompt=SYSTEM_PROMPT)


def main():
    print("加载向量库...")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    print(f"  已加载 {vectorstore._collection.count()} 条向量\n")

    agent = build_agent(retriever)

    print("Agent 已就绪，输入 q 退出\n" + "-" * 40)
    while True:
        question = input("问题：").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue

        print()
        global _retrieved_docs
        _retrieved_docs = []   # 每次问题前清空

        from langchain_core.messages import ToolMessage
        result = agent.invoke({"messages": [HumanMessage(content=question)]})

        used_rag = any(isinstance(m, ToolMessage) for m in result["messages"])
        if used_rag:
            seen = set()
            sources = []
            for doc in _retrieved_docs:
                src = doc.metadata.get("source", "未知").split("\\")[-1].split("/")[-1]
                page = doc.metadata.get("page", "?")
                if (src, page) not in seen:
                    seen.add((src, page))
                    sources.append(f"{src} 第{page}页")
            print(f"【RAG 命中】{' | '.join(sources)}")
        else:
            print("【未检索，直接回答】")

        content = result["messages"][-1].content
        if isinstance(content, list):
            final = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        else:
            final = content
        print("\n最终回答：")
        print(final)
        print("-" * 40)


if __name__ == "__main__":
    main()
