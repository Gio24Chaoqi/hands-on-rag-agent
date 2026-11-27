import asyncio
import json

import aiosqlite
import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver

import api
from conversation_store import ConversationStore


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    async def _astream(self, messages, **kwargs):
        response = self.responses[self.i]
        self.i = (self.i + 1) % len(self.responses)
        if response.content:
            yield ChatGenerationChunk(message=AIMessageChunk(content=response.content))
        if response.tool_calls:
            chunks = [
                {"name": call["name"], "args": json.dumps(call["args"]), "id": call["id"], "index": index}
                for index, call in enumerate(response.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks))


class Retriever:
    async def ainvoke(self, query):
        if query == "分布式事务之外的未知资料":
            return []
        if query == "用户认证":
            return [Document(
                page_content="用户认证用于确认调用方身份。",
                metadata={"source": "REST_Security.pdf", "page": 10},
            )]
        text = "数据仓库收录结构化数据，数据湖可保留原始数据。"
        if query == "错项：数据湖只能存结构化数据":
            text = "数据湖支持非结构化数据，例如原始图像。"
        return [Document(page_content=text, metadata={"source": r"docs\架构.pdf", "page": 2})]


class Reranker:
    async def arank_ids(self, **kwargs):
        return [1]


def call(tool_name, **args):
    return AIMessage(content="", tool_calls=[{"name": tool_name, "args": args, "id": tool_name}])


QUOTE = "数据仓库收录结构化数据，数据湖可保留原始数据。"
SECOND_QUOTE = "数据湖支持非结构化数据，例如原始图像。"
PRIVATE_RATIONALE = "后台判题解释：数据湖可保存原始数据。"
ASK = "我总分不清数据湖和数据仓库。按课件讲一下，再出两道题。"


def citation(quote=QUOTE, index=1):
    return {"id": index, "quote": quote}


def question(prompt, evidence=None):
    return {
        "prompt": prompt,
        "options": ["数据湖", "数据仓库", "两者都只能存结构化数据", "两者都不能存原始数据"],
        "correct": "A",
        "rationale": PRIVATE_RATIONALE,
        "concept": "数据湖的存储范围",
        "citations": evidence or [citation()],
    }


def lesson():
    return [
        call("load_skill", name="course-explain"),
        call("search_course_notes", query="数据湖 数据仓库"),
        call(
            "publish_course_result", topic="数据湖和数据仓库", explanation=QUOTE,
            citations=[citation()], questions=[
                question("哪个更适合保留原始数据？"),
                question("哪个适用于保留不同来源的原始格式？"),
            ], missing_material="",
        ),
        AIMessage(content="不应公开的原始模型回复：" + PRIVATE_RATIONALE),
    ]


def review():
    return [
        call("load_skill", name="quiz-review"),
        call("search_course_notes", query="错项：数据湖只能存结构化数据"),
        call(
            "publish_course_result", topic="", explanation="容易把仓库的结构化数据要求套到数据湖上。",
            citations=[citation(), citation(SECOND_QUOTE, 2)],
            questions=[question("原始图像可以放在哪类系统中？", [citation(SECOND_QUOTE, 2)])],
            missing_material="",
        ),
        AIMessage(content="后台结果已提交。"),
    ]


def install(monkeypatch, store, replies):
    model = ScriptedModel(responses=replies)
    monkeypatch.setattr(api, "create_chat_model", lambda **kwargs: model)
    checkpointer = InMemorySaver()
    agent = api._build_agent(Retriever(), Reranker(), checkpointer)
    monkeypatch.setattr(api, "_app_state", {"agent": agent, "conversation_store": store})
    return agent


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_text_stream_reaches_client_before_model_finishes(tmp_path, monkeypatch):
    async def scenario():
        store = ConversationStore(tmp_path / "courses.sqlite3")
        await store.open()
        finish = asyncio.Event()

        class GatedModel(ScriptedModel):
            async def _astream(self, messages, **kwargs):
                yield ChatGenerationChunk(message=AIMessageChunk(content="这是第一段。"))
                await finish.wait()
                yield ChatGenerationChunk(message=AIMessageChunk(content="这是第二段。"))

        model = GatedModel(responses=[])
        monkeypatch.setattr(api, "create_chat_model", lambda **kwargs: model)
        agent = api._build_agent(Retriever(), Reranker(), InMemorySaver())
        monkeypatch.setattr(api, "_app_state", {"agent": agent, "conversation_store": store})
        stream = api._sse_generator(api.ChatRequest(question="你好"), "live")
        try:
            first = await asyncio.wait_for(anext(stream), timeout=5)
            assert json.loads(first[6:]) == {"type": "token", "content": "这是第一段。"}
            assert await store.get_conversation("live") is None
            finish.set()
            remaining = [json.loads(event[6:]) async for event in stream]
            assert remaining == [
                {"type": "token", "content": "这是第二段。"},
                {"type": "done", "session_id": "live"},
            ]
            session = await store.get_conversation("live")
            assert session["messages"][-1]["content"] == "这是第一段。这是第二段。"
        finally:
            await stream.aclose()
            await store.close()

    asyncio.run(scenario())


def test_stream_reconciles_tool_preamble_with_saved_answer(tmp_path, monkeypatch):
    async def scenario():
        store = ConversationStore(tmp_path / "courses.sqlite3")
        await store.open()
        search = call("search_course_notes", query="用户认证")
        search.content = "我查一下课件。"
        install(monkeypatch, store, [search, AIMessage(content="认证用于确认身份。")])
        try:
            stream = api._sse_generator(api.ChatRequest(question="什么是用户认证"), "live")
            output = [json.loads(event[6:]) async for event in stream]
            tokens = [event for event in output if event["type"] == "token"]
            assert tokens[0]["content"] == "我查一下课件。"
            assert tokens[-1] == {"type": "token", "content": "认证用于确认身份。", "replace": True}
        finally:
            await store.close()

    asyncio.run(scenario())


def test_same_question_correct_and_wrong_reload_and_audit(tmp_path, monkeypatch):
    async def scenario():
        path = tmp_path / "courses.sqlite3"
        store = ConversationStore(path)
        await store.open()
        agent = install(monkeypatch, store, lesson() + lesson() + review())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                right = await client.post("/chat", json={"question": ASK, "session_id": "right"})
                assert right.status_code == 200, right.text
                left = await client.post("/chat/stream", json={"question": ASK, "session_id": "wrong"})
                first = right.json()["study"]["question"]
                wrong_first = next(event["question"] for event in events(left) if event["type"] == "study")
                assert first["prompt"] == wrong_first["prompt"]
                assert first["sources"] == ["架构.pdf 第3页"]
                assert "correct" not in first
                assert PRIVATE_RATIONALE not in right.text + left.text
                messages = (await agent.aget_state(api._session_config("right"))).values["messages"]
                assert not any(isinstance(message, ToolMessage) for message in messages)
                assert PRIVATE_RATIONALE not in str(messages)

                await store.close()
                await store.open()
                restored = await client.get("/sessions/wrong")
                assert restored.json()["messages"][-1]["study"]["question"] == wrong_first
                assert PRIVATE_RATIONALE not in restored.text

                def submission(session_id, question, option):
                    return {"session_id": session_id, "quiz_answer": {"question_id": question["id"], "option": option}}

                payload = submission("right", first, "A")
                result, replay = await asyncio.gather(
                    client.post("/chat", json=payload), client.post("/chat", json=payload),
                )
                accepted, stale = sorted((result, replay), key=lambda item: item.status_code)
                assert stale.status_code == 409
                correct = accepted.json()["study"]
                assert correct["grade"]["is_correct"]
                assert correct["question"]["number"] == 2
                assert not correct["question"]["remedial"]
                assert PRIVATE_RATIONALE in accepted.json()["answer"]

                wrong = await client.post("/chat/stream", json=submission("wrong", wrong_first, "B"))
                wrong_events = events(wrong)
                reviewed = next(event for event in wrong_events if event["type"] == "study")
                assert any("正在复习错题" in event.get("progress", "") for event in wrong_events)
                assert not reviewed["grade"]["is_correct"]
                assert reviewed["grade"]["correct"] == "A"
                assert reviewed["question"]["remedial"]
                assert "把仓库的结构化数据要求套到数据湖上" in wrong.text
                next_turn = await client.post("/chat", json=submission("wrong", reviewed["question"], "A"))
                assert next_turn.json()["study"]["question"]["prompt"] == correct["question"]["prompt"]

            async with aiosqlite.connect(path) as conn:
                async with conn.execute("SELECT audit_json FROM course_events ORDER BY message_id") as cursor:
                    audit = [json.loads(row[0]) for row in await cursor.fetchall()]
            assert [item["skills"] for item in audit] == [
                ["course-explain"], ["course-explain"], [], ["quiz-review"], [],
            ]
            assert audit[2]["next_action"] == "next_question"
            assert audit[3]["next_action"] == "targeted_practice"
            assert audit[3]["grade"]["question_id"] == wrong_first["id"]
            assert audit[3]["searches"] == [
                {"query": "错项：数据湖只能存结构化数据", "sources": ["架构.pdf 第3页"]},
            ]
        finally:
            await store.close()

    asyncio.run(scenario())


def test_missing_evidence_ordinary_qa_and_unearned_review(tmp_path, monkeypatch):
    async def scenario():
        store = ConversationStore(tmp_path / "courses.sqlite3")
        await store.open()
        install(monkeypatch, store, [
            call("load_skill", name="course-explain"),
            call("search_course_notes", query="分布式事务之外的未知资料"),
            call(
                "publish_course_result", topic="未知资料", explanation="伪造讲解",
                citations=[citation(index=99)], questions=[question("伪造试题")], missing_material="",
            ),
            call(
                "publish_course_result", topic="未知资料", explanation="", citations=[], questions=[],
                missing_material="课件缺少这一主题的定义和示例。",
            ),
            AIMessage(content="伪造试题及页码 99"),
            call("load_skill", name="quiz-review"),
            call("load_skill", name="../course-notes-search"),
            call("search_course_notes", query="数据湖"),
            AIMessage(content="数据湖可保留原始数据。"),
        ])
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                missing = await client.post("/chat/stream", json={"question": "按课件讲未知资料再出题"})
                stream = events(missing)
                assert stream[-1]["type"] == "done"
                assert next(event for event in stream if event["type"] == "study")["question"] is None
                assert "课件缺少这一主题的定义和示例" in missing.text
                assert "伪造" not in missing.text
                assert not any(event["type"] == "sources" for event in stream)
                normal = await client.post("/chat", json={"question": "数据湖是什么？"})
                assert normal.json()["study"] is None
                assert normal.json()["used_rag"]
                assert normal.json()["sources"] == ["架构.pdf 第3页"]
                assert normal.json()["answer"] == "数据湖可保留原始数据。"
        finally:
            await store.close()

    asyncio.run(scenario())


def test_quiz_asks_for_topic_and_accepts_topic_after_reopen(tmp_path, monkeypatch):
    async def scenario():
        store = ConversationStore(tmp_path / "courses.sqlite3")
        await store.open()
        install(monkeypatch, store, [AIMessage(content="这条消息不应出现")])
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                request = {"question": "你能出题吗？", "session_id": "quiz-topic"}
                response = await client.post("/chat/stream", json=request)
                stream = events(response)
                assert [event["type"] for event in stream] == ["token", "study", "done"]
                assert stream[0]["content"] == "可以按课件出单选题。你想练哪个知识点？"
                assert stream[1]["progress"] == "等待指定知识点"
                assert stream[1]["question"] is None

                await store.close()
                await store.open()
                restored = await client.get("/sessions/quiz-topic")
                assert restored.json()["messages"][-1]["study"]["progress"] == "等待指定知识点"
                agent = install(monkeypatch, store, [
                    call("load_skill", name="course-explain"),
                    call("search_course_notes", query="数据湖"),
                    call(
                        "publish_course_result", topic="数据湖", explanation="", citations=[],
                        questions=[question("哪个更适合保留原始数据？")], missing_material="",
                    ),
                    AIMessage(content="后台已提交"),
                ])
                response = await client.post("/chat", json={**request, "question": "数据湖"})
                data = response.json()
                assert response.status_code == 200, data
                assert data["answer"] == "请选择一个答案。"
                assert data["study"]["question"]["number"] == 1
                assert data["study"]["question"]["sources"] == ["架构.pdf 第3页"]
                checkpoint = await agent.aget_state(api._session_config("quiz-topic"))
                assert "先前请求：你能出题吗？" in checkpoint.values["messages"][0].content
                _, state = await store.get_study("quiz-topic")
                assert state["pending_quiz_request"] is None
        finally:
            await store.close()

    asyncio.run(scenario())


def test_agent_can_clarify_indirect_quiz_request(tmp_path, monkeypatch):
    async def scenario():
        store = ConversationStore(tmp_path / "courses.sqlite3")
        await store.open()
        install(monkeypatch, store, [
            call("ask_quiz_topic"),
            call("search_course_notes", query="课程概览"),
            AIMessage(content="无关回复"),
        ])
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                response = await client.post("/chat", json={"question": "想看看有没有可以做的练习"})
                data = response.json()
                assert data["study"]["progress"] == "等待指定知识点"
                assert not data["used_rag"]
                assert data["study"]["question"] is None
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("retry_after_clarification", [False, True])
def test_quiz_inherits_previous_course_topic_in_same_session(tmp_path, monkeypatch, retry_after_clarification):
    async def scenario():
        store = ConversationStore(tmp_path / "courses.sqlite3")
        await store.open()
        install(monkeypatch, store, [
            call("search_course_notes", query="用户认证"),
            AIMessage(content="用户认证用于确认调用方身份。"),
        ])
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                session_id = "auth"
                prior = await client.post("/chat", json={"session_id": session_id, "question": "什么是用户认证"})
                assert prior.json()["sources"] == ["REST_Security.pdf 第11页"]
                prompt = "帮我出一道练习题吧"
                if retry_after_clarification:
                    await store.append_exchange(
                        session_id, prompt, "你想练哪个知识点？", False, [],
                        study_state={"pending_quiz_request": prompt},
                        study_update={"progress": "等待指定知识点"},
                        study_audit={"next_action": "await_quiz_topic"},
                    )

                # 重新构建 Agent，确认页面会话的 SQLite 记录也能提供上文。
                auth_question = {
                    "prompt": "用户认证的首要目的是什么？",
                    "options": ["确认调用方身份", "决定权限范围", "压缩响应", "缓存查询结果"],
                    "correct": "A",
                    "rationale": "用户认证用于确认调用方身份。",
                    "concept": "用户认证",
                    "citations": [citation("用户认证用于确认调用方身份。")],
                }
                agent = install(monkeypatch, store, [
                    call("load_skill", name="course-explain"),
                    call("search_course_notes", query="用户认证"),
                    call(
                        "publish_course_result", topic="用户认证", explanation="", citations=[],
                        questions=[auth_question], missing_material="",
                    ),
                    AIMessage(content="后台已提交"),
                ])
                other = await client.post("/chat", json={"question": prompt, "session_id": "unrelated"})
                assert other.json()["study"]["progress"] == "等待指定知识点"

                quiz = await client.post("/chat/stream", json={"question": prompt, "session_id": session_id})
                stream = events(quiz)
                update = next(event for event in stream if event["type"] == "study")
                assert update["question"]["prompt"] == auth_question["prompt"]
                assert update["question"]["sources"] == ["REST_Security.pdf 第11页"]
                assert "等待指定知识点" not in quiz.text
                initial_message = (await agent.aget_state(api._session_config(session_id))).values["messages"][0]
                assert "什么是用户认证" in initial_message.content
        finally:
            await store.close()

    asyncio.run(scenario())
