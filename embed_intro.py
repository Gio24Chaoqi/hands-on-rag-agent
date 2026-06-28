import math
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# ---------- 1) 先看一眼 embedding 长什么样 ----------
vec = embeddings.embed_query("流动比率")
print("一段文字被变成了多少个数字:", len(vec))
print("前 5 个:", vec[:5])
print()

# ---------- 2) 看"相似度"怎么帮我们找相关内容 ----------
def cosine(a, b):
    """余弦相似度：1=方向完全一致(意思最近)，越小越不相关"""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)

question = "怎么衡量一家公司偿还短期债务的能力？"

candidates = [
    "流动比率等于流动资产除以流动负债，用来评估短期偿债能力。",
    "Beta 衡量一只股票相对于大盘的波动性。",
    "今天悉尼天气晴朗，很适合去海滩。",
]

q_vec = embeddings.embed_query(question)
print("问题:", question, "\n")

scored = []
for text in candidates:
    sim = cosine(q_vec, embeddings.embed_query(text))
    scored.append((sim, text))

print("按相关度从高到低:")
for sim, text in sorted(scored, reverse=True):
    print(f"  {sim:.3f}  {text}")