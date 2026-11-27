"""页面会话列表与完整聊天记录的 SQLite 存储层。

LangGraph checkpoint 会为了控制模型上下文而摘要、替换旧消息；页面聊天记录必须
独立保存，才能在打开历史会话时仍展示完整的用户/助手气泡。
"""

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite


class StudyConflict(Exception):
    """另一个请求已经更新了本会话的练习。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def make_conversation_title(question: str, max_length: int = 32) -> str:
    """用第一问生成简短标题，不额外消耗一次模型调用。"""
    compact = re.sub(r"\s+", " ", question).strip()
    if not compact:
        return "新对话"
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 1].rstrip() + "…"


class ConversationStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.execute("PRAGMA foreign_keys=ON")
        await self._conn.execute("PRAGMA busy_timeout=5000")
        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                used_rag INTEGER NOT NULL DEFAULT 0,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES conversations(session_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_conversation_messages_session
                ON conversation_messages(session_id, id);
            CREATE INDEX IF NOT EXISTS idx_conversations_updated
                ON conversations(updated_at DESC);

            CREATE TABLE IF NOT EXISTS course_states (
                session_id TEXT PRIMARY KEY REFERENCES conversations(session_id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                state_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS course_events (
                message_id INTEGER PRIMARY KEY REFERENCES conversation_messages(id) ON DELETE CASCADE,
                public_json TEXT NOT NULL,
                audit_json TEXT NOT NULL
            );
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("ConversationStore 尚未打开。")
        return self._conn

    async def append_exchange(
        self,
        session_id: str,
        question: str,
        answer: str,
        used_rag: bool,
        sources: list[str],
        *,
        study_state: dict | None = None,
        study_version: int = 0,
        study_update: dict | None = None,
        study_audit: dict | None = None,
    ) -> None:
        conn = self._connection()
        now = _now()
        async with self._lock:
            try:
                await conn.execute("BEGIN IMMEDIATE")
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO conversations
                        (session_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (session_id, make_conversation_title(question), now, now),
                )
                await conn.execute(
                    """
                    INSERT INTO conversation_messages
                        (session_id, role, content, used_rag, sources_json, created_at)
                    VALUES (?, 'user', ?, 0, '[]', ?)
                    """,
                    (session_id, question, now),
                )
                assistant = await conn.execute(
                    """
                    INSERT INTO conversation_messages
                        (session_id, role, content, used_rag, sources_json, created_at)
                    VALUES (?, 'assistant', ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        answer,
                        int(used_rag),
                        json.dumps(sources, ensure_ascii=False),
                        now,
                    ),
                )
                if study_state is not None:
                    state_json = json.dumps(study_state, ensure_ascii=False)
                    if study_version:
                        cursor = await conn.execute(
                            """
                            UPDATE course_states SET version = ?, state_json = ?
                            WHERE session_id = ? AND version = ?
                            """,
                            (study_version + 1, state_json, session_id, study_version),
                        )
                    else:
                        cursor = await conn.execute(
                            "INSERT OR IGNORE INTO course_states VALUES (?, 1, ?)",
                            (session_id, state_json),
                        )
                    if cursor.rowcount != 1:
                        raise StudyConflict
                    await conn.execute(
                        "INSERT INTO course_events VALUES (?, ?, ?)",
                        (assistant.lastrowid, json.dumps(study_update, ensure_ascii=False),
                         json.dumps(study_audit, ensure_ascii=False)),
                    )
                await conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    async def get_study(self, session_id: str) -> tuple[int, dict]:
        async with self._lock:
            async with self._connection().execute(
                "SELECT version, state_json FROM course_states WHERE session_id = ?", (session_id,),
            ) as cursor:
                row = await cursor.fetchone()
        return (row["version"], json.loads(row["state_json"])) if row else (0, {})

    async def latest_grounded_question(self, session_id: str) -> str | None:
        """只从同一会话最近的课件问答继承出题主题。"""
        async with self._lock:
            async with self._connection().execute(
                """
                SELECT m.role, m.content, m.used_rag, m.sources_json, e.audit_json
                FROM conversation_messages AS m
                LEFT JOIN course_events AS e ON e.message_id = m.id
                WHERE m.session_id = ?
                ORDER BY m.id DESC LIMIT 4
                """,
                (session_id,),
            ) as cursor:
                rows = await cursor.fetchall()
        if len(rows) < 2:
            return None
        reply, request = rows[:2]
        # 允许重试一次此前被追问主题的请求，沿用追问之前紧邻的课件问答。
        if len(rows) == 4 and reply["audit_json"]:
            audit = json.loads(reply["audit_json"])
            if audit.get("next_action") == "await_quiz_topic":
                reply, request = rows[2:]
        if (
            reply["role"] == "assistant" and request["role"] == "user"
            and reply["used_rag"] and json.loads(reply["sources_json"])
        ):
            return request["content"]
        return None

    async def list_conversations(self) -> list[dict]:
        conn = self._connection()
        async with conn.execute(
            """
            SELECT c.session_id, c.title, c.created_at, c.updated_at,
                   COUNT(m.id) AS message_count
            FROM conversations AS c
            LEFT JOIN conversation_messages AS m ON m.session_id = c.session_id
            GROUP BY c.session_id
            ORDER BY c.updated_at DESC, c.created_at DESC
            """
        ) as cursor:
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_conversation(self, session_id: str) -> dict | None:
        conn = self._connection()
        async with conn.execute(
            """
            SELECT session_id, title, created_at, updated_at
            FROM conversations WHERE session_id = ?
            """,
            (session_id,),
        ) as cursor:
            conversation = await cursor.fetchone()
        if conversation is None:
            return None

        async with conn.execute(
            """
            SELECT m.id, m.role, m.content, m.used_rag, m.sources_json, m.created_at,
                   e.public_json
            FROM conversation_messages AS m
            LEFT JOIN course_events AS e ON e.message_id = m.id
            WHERE m.session_id = ?
            ORDER BY m.id
            """,
            (session_id,),
        ) as cursor:
            rows = await cursor.fetchall()

        messages = []
        for row in rows:
            item = dict(row)
            try:
                item["sources"] = json.loads(item.pop("sources_json"))
            except (json.JSONDecodeError, TypeError):
                item.pop("sources_json", None)
                item["sources"] = []
            item["used_rag"] = bool(item["used_rag"])
            public_json = item.pop("public_json")
            if public_json is not None:
                item["study"] = json.loads(public_json)
            messages.append(item)

        result = dict(conversation)
        result["messages"] = messages
        return result

    async def rename_conversation(self, session_id: str, title: str) -> bool:
        title = re.sub(r"\s+", " ", title).strip()
        if not title:
            raise ValueError("会话标题不能为空。")

        conn = self._connection()
        async with self._lock:
            cursor = await conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE session_id = ?",
                (title, _now(), session_id),
            )
            await conn.commit()
        return cursor.rowcount > 0

    async def delete_conversation(self, session_id: str) -> bool:
        conn = self._connection()
        async with self._lock:
            cursor = await conn.execute(
                "DELETE FROM conversations WHERE session_id = ?",
                (session_id,),
            )
            await conn.commit()
        return cursor.rowcount > 0
