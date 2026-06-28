from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# ---------- 1) 我们的"知识库"：几段财务资料 ----------
texts = [
    "流动比率等于流动资产除以流动负债，评估短期偿债能力。高于 1.0 表示流动资产足以覆盖短期负债。",
    "速动比率把存货从流动资产里剔除，因为存货不一定能快速变现，是更严格的流动性指标。",
    "Beta 衡量一只股票相对大盘的波动性，Beta 大于 1 表示波动比大盘更大。",
    "在险价值（VaR）估计在给定置信水平下，投资组合在一段时间内的最大预期损失。",
    "Kestrel Materials 公司 2026 Q2：流动资产 4,800,000，流动负债 6,000,000，经营性现金流为负 (-320,000)。",
]
metadatas = [
    # 每个字典与上方 texts 列表里同索引的文本一一对应
    # 记录该段文字的来源文件，检索结果可通过 doc.metadata['source'] 溯源
    {"source": "ratios.md"}, {"source": "ratios.md"},   # 流动比率、速动比率 → 来自财务比率文档
    {"source": "risk.md"},   {"source": "risk.md"},      # Beta、VaR → 来自风险指标文档
    {"source": "kestrel_q2.md"},                         # Kestrel Q2 财务数据 → 来自季报文档
]

# ---------- 2) 建库：这一步自动把每段 embed 并存入 ----------
db = Chroma.from_texts(texts, embedding=embeddings, metadatas=metadatas)
print(f"已把 {len(texts)} 段资料存入向量库\n")

# ---------- 3) 用问题检索，返回最相关的 k 段 ----------
question = "怎么判断一家公司偿还短期债务的能力？"
results = db.similarity_search(question, k=2) # 把问题 embed → 和库里每个向量比相似度 → 返回最近的 2 个

print("问题:", question, "\n")
print(f"检索到最相关的 {len(results)} 段：")
for i, doc in enumerate(results, 1):
    print(f"\n[{i}] (来自 {doc.metadata['source']})")
    print(doc.page_content)