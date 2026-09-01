import asyncio

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from api import _friendly_model_error, _rerank, _select_ranked_docs, _session_config
from build_vector_store import clear_directory


def _docs(count: int) -> list[Document]:
    return [Document(page_content=f"chunk-{i}", metadata={"source": "test.pdf", "page": i}) for i in range(1, count + 1)]


def test_select_ranked_docs_ignores_bad_ids_and_backfills():
    docs = _docs(4)

    selected = _select_ranked_docs(docs, ranked_ids=[3, 3, 99, 1], top_k=3)

    assert [doc.page_content for doc in selected] == ["chunk-3", "chunk-1", "chunk-2"]


def test_rerank_uses_dedicated_ranking_service():
    class FakeReranker:
        async def arank_ids(self, query, documents, top_n):
            assert query == "测试查询"
            assert documents[-1] == "chunk-4"
            assert top_n == 4
            return [4, 2]

    selected = asyncio.run(_rerank("测试查询", _docs(4), FakeReranker()))

    # reranker 选 4、2，还差两条时用原始向量顺序补齐 1、3。
    assert [doc.page_content for doc in selected] == ["chunk-4", "chunk-2", "chunk-1", "chunk-3"]


def test_rerank_failure_falls_back_to_vector_order():
    class BrokenReranker:
        async def arank_ids(self, query, documents, top_n):
            raise RuntimeError("temporary failure")

    selected = asyncio.run(_rerank("测试查询", _docs(6), BrokenReranker()))

    assert [doc.page_content for doc in selected] == ["chunk-1", "chunk-2", "chunk-3", "chunk-4"]


def test_checkpointer_remembers_one_session_and_isolates_another():
    model = FakeMessagesListChatModel(
        responses=[
            AIMessage(content="A1"),
            AIMessage(content="A2"),
            AIMessage(content="B1"),
        ]
    )
    agent = create_agent(model, [], checkpointer=InMemorySaver())

    agent.invoke({"messages": [HumanMessage(content="A 的第一问")]}, config=_session_config("session-a"))
    result_a = agent.invoke({"messages": [HumanMessage(content="A 的追问")]}, config=_session_config("session-a"))
    result_b = agent.invoke({"messages": [HumanMessage(content="B 的第一问")]}, config=_session_config("session-b"))

    a_human_messages = [m.content for m in result_a["messages"] if isinstance(m, HumanMessage)]
    b_human_messages = [m.content for m in result_b["messages"] if isinstance(m, HumanMessage)]

    assert a_human_messages == ["A 的第一问", "A 的追问"]
    assert b_human_messages == ["B 的第一问"]


def test_clear_directory_keeps_mount_point(tmp_path):
    nested = tmp_path / "vectors"
    nested.mkdir()
    (nested / "chroma.sqlite3").write_text("test", encoding="utf-8")
    (nested / "segments").mkdir()
    (nested / "segments" / "data.bin").write_bytes(b"test")

    clear_directory(nested)

    assert nested.exists()
    assert list(nested.iterdir()) == []


def test_model_error_messages_are_user_friendly():
    model_error = RuntimeError("model_not_found: model is not activated")
    key_error = RuntimeError("invalid_api_key: API key not valid")

    assert "尚未开通" in _friendly_model_error(model_error)
    assert "DASHSCOPE_API_KEY" in _friendly_model_error(key_error)
