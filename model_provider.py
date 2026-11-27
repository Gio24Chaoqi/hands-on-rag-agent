"""百炼模型配置与客户端工厂。

生成和 Embedding 使用百炼 OpenAI 兼容接口，Rerank 使用专用
qwen3-rerank 接口。所有模型名称都可用环境变量覆盖。
"""

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.8-flash")
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", CHAT_MODEL)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
RERANK_MODEL = os.getenv("RERANK_MODEL", "qwen3-rerank")


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"缺少环境变量 {name}，请在 .env 中配置。")
    return value


def dashscope_api_key() -> str:
    return _required_env("DASHSCOPE_API_KEY")


def dashscope_base_url() -> str:
    return _required_env("DASHSCOPE_BASE_URL").rstrip("/")


def dashscope_rerank_url() -> str:
    explicit_url = os.getenv("DASHSCOPE_RERANK_URL", "").strip()
    if explicit_url:
        return explicit_url.rstrip("/")

    base_url = dashscope_base_url()
    suffix = "/compatible-mode/v1"
    if not base_url.endswith(suffix):
        raise RuntimeError(
            "DASHSCOPE_BASE_URL 应以 /compatible-mode/v1 结尾，"
            "或显式配置 DASHSCOPE_RERANK_URL。"
        )
    return f"{base_url[:-len(suffix)]}/compatible-api/v1/reranks"


def create_chat_model(
    temperature: float = 0.2,
    model: str | None = None,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or CHAT_MODEL,
        api_key=dashscope_api_key(),
        base_url=dashscope_base_url(),
        temperature=temperature,
        max_retries=2,
        timeout=60,
    )


def create_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSIONS,
        api_key=dashscope_api_key(),
        base_url=dashscope_base_url(),
        chunk_size=10,
        check_embedding_ctx_length=False,
        max_retries=3,
        timeout=60,
    )


class DashScopeReranker:
    """qwen3-rerank 异步客户端，返回 1-based 候选编号。"""

    def __init__(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(60),
            headers={
                "Authorization": f"Bearer {dashscope_api_key()}",
                "Content-Type": "application/json",
            },
        )
        self._url = dashscope_rerank_url()

    async def arank_ids(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[int]:
        response = await self._client.post(
            self._url,
            json={
                "model": RERANK_MODEL,
                "query": query,
                "documents": documents,
                "top_n": min(top_n, len(documents)),
                "return_documents": False,
                "instruct": "Given a question, rank passages by how directly they answer it.",
            },
        )
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results", [])
        if not results:
            raise RuntimeError("qwen3-rerank 未返回排序结果。")

        # 百炼返回 0-based index；项目内部统一使用 1-based ID。
        return [int(item["index"]) + 1 for item in results]

    async def aclose(self):
        await self._client.aclose()
