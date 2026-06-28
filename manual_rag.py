import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)

question = "Kestrel Materials 这家公司的流动比率是多少？它的短期偿债能力健康吗？" # Kestrel Materials 的 CEO 是谁？

# ---------- 1) 不给 context（基线）----------
print("=" * 20, "没有 context", "=" * 20)
print(llm.invoke(question).text)
print()

# ---------- 2) 给 context（手动 RAG）----------
context = """
Kestrel Materials Inc. 2026 年第二季度财务摘要（内部文件）:
- 流动资产: 4,800,000
- 流动负债: 6,000,000
- 存货: 1,200,000
- 股东权益: 5,000,000
风险备注: 本季度经营性现金流为负 (-320,000)，主要因应收账款回收放缓。
"""

prompt = f"""请只依据下面【资料】回答问题。如果资料里没有相关信息，就直接说"资料中没有提到"，不要编造。

【资料】
{context}

【问题】
{question}
"""

print("=" * 20, "有 context（手动 RAG）", "=" * 20)
print(llm.invoke(prompt).text)