"""
第二步：从磁盘加载向量库，做 RAG 问答。
先跑 build_vector_store.py，再跑这个。
"""

import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

CHROMA_DIR = "chroma_db"
TOP_K = 4  # 每次检索返回几个 chunk

PROMPT_TEMPLATE = """你是一个学习助手，根据下面的参考资料回答问题。
如果资料里没有相关信息，请直接说"我在课件中没有找到相关内容"，不要编造。

参考资料：
{context}

问题：{question}

请用中文回答，条理清晰。"""


def format_docs(docs):
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{i}] 来源：{source}，第{page}页\n{doc.page_content}")
    return "\n\n".join(parts)


def build_chain():
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.2)
    return prompt | llm | StrOutputParser()


def print_sources(docs):
    print("命中来源：")
    seen = set()
    for doc in docs:
        src = doc.metadata.get("source", "未知").split("\\")[-1].split("/")[-1]
        page = doc.metadata.get("page", "?")
        key = (src, page)
        if key not in seen:
            print(f"  · {src}  第 {page} 页")
            seen.add(key)
    print()


def main():
    print("加载向量库...")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    count = vectorstore._collection.count()
    print(f"  已加载 {count} 条向量\n")

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    chain = build_chain()

    print("输入问题开始提问，输入 q 退出\n" + "-" * 40)
    while True:
        question = input("问题：").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue

        print("思考中...\n")
        docs = retriever.invoke(question)
        print_sources(docs)
        answer = chain.invoke({"context": format_docs(docs), "question": question})
        print(f"回答：\n{answer}\n" + "-" * 40)


if __name__ == "__main__":
    main()
