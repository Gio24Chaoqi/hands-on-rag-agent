import asyncio

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from api import (
    MAX_QUESTION_CHARS,
    ChatRequest,
    _friendly_model_error,
    _rerank,
    _select_ranked_docs,
    _session_config,
)
from build_vector_store import clear_directory
from conversation_store import ConversationStore, make_conversation_title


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


def test_sqlite_checkpointer_survives_reopen_isolates_and_deletes(tmp_path):
    async def scenario():
        db_path = tmp_path / "checkpoints.sqlite3"

        # 第一个进程生命周期：写入 session-a 的第一轮。
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            await saver.setup()
            first_agent = create_agent(
                FakeMessagesListChatModel(responses=[AIMessage(content="A1")]),
                [],
                checkpointer=saver,
            )
            await first_agent.ainvoke(
                {"messages": [HumanMessage(content="A 的第一问")]},
                config=_session_config("session-a"),
            )

        # 模拟服务重启：关闭连接后重新打开同一个 SQLite 文件。
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            await saver.setup()
            restarted_agent = create_agent(
                FakeMessagesListChatModel(
                    responses=[AIMessage(content="A2"), AIMessage(content="B1")]
                ),
                [],
                checkpointer=saver,
            )
            result_a = await restarted_agent.ainvoke(
                {"messages": [HumanMessage(content="A 的追问")]},
                config=_session_config("session-a"),
            )
            result_b = await restarted_agent.ainvoke(
                {"messages": [HumanMessage(content="B 的第一问")]},
                config=_session_config("session-b"),
            )

            a_human_messages = [
                m.content for m in result_a["messages"] if isinstance(m, HumanMessage)
            ]
            b_human_messages = [
                m.content for m in result_b["messages"] if isinstance(m, HumanMessage)
            ]

            assert a_human_messages == ["A 的第一问", "A 的追问"]
            assert b_human_messages == ["B 的第一问"]

            await saver.adelete_thread("session-a")
            assert await saver.aget_tuple(_session_config("session-a")) is None

    asyncio.run(scenario())


def test_summary_replaces_old_history_and_persists_to_sqlite(tmp_path):
    def count_characters(messages):
        return sum(
            len(message.content) if isinstance(message.content, str) else 0
            for message in messages
        )

    async def scenario():
        db_path = tmp_path / "summary.sqlite3"
        summary_model = FakeMessagesListChatModel(
            responses=[AIMessage(content="摘要：用户的代号是蓝鲸。")]
        )
        answer_model = FakeMessagesListChatModel(
            responses=[AIMessage(content="第一轮完成"), AIMessage(content="第二轮完成")]
        )
        middleware = SummarizationMiddleware(
            model=summary_model,
            trigger=("tokens", 40),
            keep=("tokens", 20),
            token_counter=count_characters,
            trim_tokens_to_summarize=200,
        )

        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            await saver.setup()
            agent = create_agent(
                answer_model,
                [],
                middleware=[middleware],
                checkpointer=saver,
            )
            await agent.ainvoke(
                {"messages": [HumanMessage(content="我的代号是蓝鲸，请务必记住。" * 3)]},
                config=_session_config("summary-session"),
            )
            result = await agent.ainvoke(
                {"messages": [HumanMessage(content="这是第二轮的新问题，请继续保持最近上下文。" * 3)]},
                config=_session_config("summary-session"),
            )

            summary_messages = [
                message
                for message in result["messages"]
                if message.additional_kwargs.get("lc_source") == "summarization"
            ]
            assert len(summary_messages) == 1
            assert "用户的代号是蓝鲸" in summary_messages[0].content
            assert "我的代号是蓝鲸" not in "\n".join(
                message.content
                for message in result["messages"]
                if isinstance(message.content, str) and message not in summary_messages
            )

        # 模拟重启后直接读取最新 checkpoint，摘要消息仍然存在。
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            checkpoint = await saver.aget_tuple(_session_config("summary-session"))
            assert checkpoint is not None
            persisted_messages = checkpoint.checkpoint["channel_values"]["messages"]
            assert any(
                message.additional_kwargs.get("lc_source") == "summarization"
                for message in persisted_messages
            )

    asyncio.run(scenario())


def test_question_length_is_limited():
    ChatRequest(question="正常问题")
    with pytest.raises(ValueError):
        ChatRequest(question="x" * (MAX_QUESTION_CHARS + 1))


def test_conversation_store_lists_loads_renames_and_deletes(tmp_path):
    async def scenario():
        store = ConversationStore(tmp_path / "conversations.sqlite3")
        await store.open()
        try:
            await store.append_exchange(
                "session-a",
                "请详细解释 REST 架构风格以及它的约束条件，这个标题会比较长",
                "REST 是一种架构风格。",
                True,
                ["REST.pdf 第1页"],
            )
            await store.append_exchange(
                "session-b",
                "你好",
                "你好！",
                False,
                [],
            )
            await store.append_exchange(
                "session-a",
                "它有哪些约束？",
                "包括无状态、统一接口等。",
                True,
                ["REST.pdf 第2页"],
            )

            conversations = await store.list_conversations()
            assert [item["session_id"] for item in conversations] == [
                "session-a",
                "session-b",
            ]
            assert conversations[0]["message_count"] == 4
            assert conversations[0]["title"].startswith("请详细解释 REST")

            detail = await store.get_conversation("session-a")
            assert detail is not None
            assert [message["role"] for message in detail["messages"]] == [
                "user",
                "assistant",
                "user",
                "assistant",
            ]
            assert detail["messages"][-1]["sources"] == ["REST.pdf 第2页"]

            assert await store.rename_conversation("session-a", "  REST 复习  ")
            renamed = await store.get_conversation("session-a")
            assert renamed["title"] == "REST 复习"

            assert await store.delete_conversation("session-a")
            assert await store.get_conversation("session-a") is None
            assert [item["session_id"] for item in await store.list_conversations()] == [
                "session-b"
            ]
        finally:
            await store.close()

        # 关闭并重开连接后，未删除的会话仍然存在。
        reopened = ConversationStore(tmp_path / "conversations.sqlite3")
        await reopened.open()
        try:
            assert (await reopened.get_conversation("session-b"))["title"] == "你好"
        finally:
            await reopened.close()

    asyncio.run(scenario())


def test_conversation_title_is_compact():
    assert make_conversation_title("  第一行\n  第二行  ") == "第一行 第二行"
    assert make_conversation_title("很长的标题" * 10).endswith("…")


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
