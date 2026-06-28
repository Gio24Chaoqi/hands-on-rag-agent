from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)

# ---------- 知识库（和上一步一样）----------
texts = [
    "流动比率等于流动资产除以流动负债，评估短期偿债能力。高于 1.0 表示流动资产足以覆盖短期负债，1.5~3.0 通常视为健康。",
    "速动比率把存货从流动资产里剔除，是更严格的流动性指标。",
    "Beta 衡量一只股票相对大盘的波动性，Beta 大于 1 表示波动比大盘更大。",
    "在险价值（VaR）估计在给定置信水平下，投资组合在一段时间内的最大预期损失。",
    "Kestrel Materials 公司 2026 Q2：流动资产 4,800,000，流动负债 6,000,000，经营性现金流为负 (-320,000)。",
]
metadatas = [{"source": s} for s in
             ["ratios.md", "ratios.md", "risk.md", "risk.md", "kestrel_q2.md"]]

db = Chroma.from_texts(texts, embedding=embeddings, metadatas=metadatas)


def rag_answer(question: str) -> str:
    # 1) 检索：自动找出最相关的几段（这就是第二步里手动粘的活）
    docs = db.similarity_search(question, k=3)
    context = "\n".join(f"- {d.page_content}" for d in docs)

    # 2) 填进三段式 prompt（和第二步那个结构一模一样）
    prompt = f"""请只依据下面【资料】回答问题。如果资料里没有相关信息，就直接说"资料中没有提到"，不要编造。

【资料】
{context}

【问题】
{question}
"""
    # 3) 模型作答
    return llm.invoke(prompt).text


if __name__ == "__main__":
    q = "Kestrel Materials 的流动比率是多少？短期偿债能力健康吗？" # Kestrel Materials 的 CEO 是谁？
    print("问题:", q, "\n")
    print(rag_answer(q))