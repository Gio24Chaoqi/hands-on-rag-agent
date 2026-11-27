"""课件依据、练习草稿和后端答题状态。"""

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal
from uuid import uuid4

from langchain.tools import ToolRuntime, tool
from pydantic import BaseModel, Field, model_validator


Option = Literal["A", "B", "C", "D"]
OPTIONS = ("A", "B", "C", "D")
SKILLS = {
    name: Path(__file__).resolve().parent / "skills" / name / "SKILL.md"
    for name in ("course-explain", "quiz-review")
}
NO_BASIS = "缺少这个主题的课件依据，无法据此讲解或出题。"
REVIEW_GAP = "缺少能进一步解释这个误区或支持针对性练习的课件片段。"
ASK_QUIZ_TOPIC = "可以按课件出单选题。你想练哪个知识点？"
TOPICLESS_QUIZ = re.compile(
    r"(?:请问|请)?[你您我]?(?:能不能|可不可以|可以|能否|可否|能|会|想要|想)?"
    r"(?:帮我|给我|为我)?(?:出|编|做|练)"
    r"(?:[0-9零一二两三四五六七八九十百]+|几|一些)?(?:道|个)?"
    r"(?:单选|选择|练习)?题目?[吗么呢吧]?"
)
logger = logging.getLogger(__name__)


def is_topicless_quiz_request(text: str) -> bool:
    return TOPICLESS_QUIZ.fullmatch(re.sub(r"\s+", "", text).rstrip("？?。！!")) is not None


class Citation(BaseModel):
    id: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=800)


class QuestionDraft(BaseModel):
    prompt: str = Field(min_length=1)
    options: list[str] = Field(min_length=4, max_length=4)
    correct: Option
    rationale: str = Field(min_length=1)
    concept: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_options(self):
        if len({option.strip().casefold() for option in self.options if option.strip()}) != 4:
            raise ValueError("四个选项必须非空且互不相同。")
        return self


class Evidence(BaseModel):
    source: str
    text: str


class PublicQuestion(BaseModel):
    id: str
    number: int
    prompt: str
    options: dict[Option, str]
    sources: list[str]
    remedial: bool


class Question(QuestionDraft):
    id: str = Field(default_factory=lambda: str(uuid4()))
    number: int = 0
    remedial: bool = False
    evidence: list[Evidence]

    def public(self) -> PublicQuestion:
        return PublicQuestion(
            id=self.id, number=self.number, prompt=self.prompt,
            options=dict(zip(OPTIONS, self.options)),
            sources=source_names(self.evidence), remedial=self.remedial,
        )


class Grade(BaseModel):
    question_id: str
    number: int
    selected: Option
    correct: Option
    is_correct: bool


class Submission(BaseModel):
    question_id: str = Field(min_length=1, max_length=128)
    option: Option


class StudyState(BaseModel):
    topic: str = ""
    pending_quiz_request: str | None = None
    current: Question | None = None
    queued: list[Question] = Field(default_factory=list)
    history: list[Grade] = Field(default_factory=list)
    shown: int = 0

    def advance(self) -> None:
        self.current = self.queued.pop(0) if self.queued else None
        if self.current:
            self.shown += 1
            self.current.number = self.shown


class StudyUpdate(BaseModel):
    progress: str
    question: PublicQuestion | None = None
    grade: Grade | None = None


class CourseDraft(BaseModel):
    topic: str
    explanation: str
    evidence: list[Evidence]
    questions: list[Question]
    missing_material: str


@dataclass
class CourseTurn:
    emit: Callable[[dict], None]
    review_question: Question | None = None
    grade: Grade | None = None
    loaded: list[str] = field(default_factory=list)
    searches: list[dict] = field(default_factory=list)
    evidence: dict[int, Evidence | None] = field(default_factory=dict)
    draft: CourseDraft | None = None
    needs_quiz_topic: bool = False

    def __post_init__(self):
        if self.review_question:
            self.evidence.update(enumerate(self.review_question.evidence, 1))

    def audit(self, update: StudyUpdate, action: str, sources: list[str]) -> dict:
        question = update.question
        return {
            "skills": self.loaded,
            "searches": self.searches,
            "response_sources": sources,
            "question_id": question.id if question else None,
            "question_number": question.number if question else None,
            "grade": self.grade.model_dump() if self.grade else None,
            "next_action": action,
        }


def source_names(evidence: list[Evidence]) -> list[str]:
    return list(dict.fromkeys(item.source for item in evidence))


def _resolve(citations: list[Citation], turn: CourseTurn) -> list[Evidence]:
    evidence = []
    for citation in citations:
        item = turn.evidence.get(citation.id)
        quote = " ".join(citation.quote.split())
        if item is None or not quote or quote not in " ".join(item.text.split()):
            raise ValueError(f"引用 [{citation.id}] 缺少有效页码，或引文与检索片段不符。")
        evidence.append(Evidence(source=item.source, text=quote))
    return evidence


@tool
async def ask_quiz_topic(runtime: ToolRuntime[CourseTurn]) -> str:
    """用户想做题但尚未指定知识点、章节或清楚指代的主题时，暂停并询问题目范围。"""
    turn = runtime.context
    if turn.grade:
        return "本轮已收到答题结果，请继续处理判题。"
    turn.needs_quiz_topic = True
    return ASK_QUIZ_TOPIC


@tool
async def load_skill(name: str, runtime: ToolRuntime[CourseTurn]) -> str:
    """读取已注册技能的完整说明。"""
    turn = runtime.context
    if name not in SKILLS:
        return "未注册的技能。"
    if turn.needs_quiz_topic:
        return "请等用户指定出题知识点。"
    allowed = "quiz-review" if turn.grade and not turn.grade.is_correct else "course-explain"
    if name != allowed:
        return "当前步骤不能加载此技能。"
    body = SKILLS[name].read_text(encoding="utf-8")
    if name not in turn.loaded:
        turn.loaded.append(name)
        if not turn.review_question:
            turn.emit({"type": "study_progress", "progress": "查课件"})
    if not turn.review_question:
        return body
    question = turn.review_question
    record = {
        "题目": question.prompt,
        "选项": dict(zip(OPTIONS, question.options)),
        "知识点": question.concept,
        "所选答案": turn.grade.selected,
        "标准答案": question.correct,
        "标准答案解释": question.rationale,
        "课件片段": {
            index: item.model_dump() for index, item in enumerate(question.evidence, 1)
        },
    }
    return body + "\n\n本次错题（程序记录）\n" + json.dumps(record, ensure_ascii=False)


@tool
async def publish_course_result(
    topic: str,
    explanation: str,
    citations: list[Citation],
    questions: list[QuestionDraft],
    missing_material: str,
    runtime: ToolRuntime[CourseTurn],
) -> str:
    """提交本轮学习结果。引用传入片段编号和原文。无对应内容的字段传空值。"""
    turn = runtime.context
    if turn.needs_quiz_topic:
        return "请等用户指定出题知识点。"
    skill = "quiz-review" if turn.review_question else "course-explain"
    if skill not in turn.loaded:
        return f"请先加载 {skill}。"
    if turn.review_question and len(questions) > 1:
        return "错题复习只接受一道针对性练习。"
    if not turn.review_question and not turn.searches:
        return "请先检索课件。"
    if explanation.strip() and not citations:
        return "讲解需要课件引用。"
    if not (explanation.strip() or questions or missing_material.strip()):
        return "请提交有依据的讲解或题目，或指出缺少的材料。"
    try:
        evidence = _resolve(citations, turn)
        validated = [
            Question(**draft.model_dump(), evidence=_resolve(draft.citations, turn),
                     remedial=turn.review_question is not None)
            for draft in questions
        ]
    except ValueError as exc:
        return str(exc)
    turn.draft = CourseDraft(
        topic=topic.strip(), explanation=explanation.strip(),
        evidence=evidence, questions=validated, missing_material=missing_material.strip(),
    )
    return "学习结果已提交。结束本轮。"


def lesson_result(
    turn: CourseTurn, state: StudyState, request: str,
) -> tuple[str, list[str], StudyUpdate, str]:
    draft = turn.draft
    if draft is None:
        return NO_BASIS, [], StudyUpdate(
            progress="查课件 → 缺少课件依据", question=state.current.public() if state.current else None,
        ), "missing_material"
    if draft.questions or draft.missing_material:
        state.pending_quiz_request = None
    if draft.questions or (draft.explanation and not state.current):
        state.topic = draft.topic or request
    if draft.questions:
        state.queued = draft.questions
        state.advance()
    current = state.current.public() if state.current else None
    status = f"第 {current.number} 题待答" if current else (
        "缺少课件依据" if draft.missing_material else "讲解完成"
    )
    answer = "\n\n".join(filter(None, (draft.explanation, draft.missing_material))) or "请选择一个答案。"
    return answer, source_names(draft.evidence), StudyUpdate(
        progress=f"查课件 → {status}", question=current,
    ), "await_answer" if current else ("missing_material" if draft.missing_material else "explained")


def grade_result(
    turn: CourseTurn, state: StudyState, question: Question, grade: Grade,
) -> tuple[str, list[str], StudyUpdate, str]:
    state.history.append(grade)
    draft = turn.draft
    evidence = question.evidence
    answer = question.rationale
    if not grade.is_correct:
        if draft and draft.explanation:
            answer = draft.explanation + "\n\n" + answer
            evidence = evidence + draft.evidence
        if draft and draft.questions:
            state.queued = draft.questions + state.queued
        gap = draft.missing_material if draft else ""
        if gap or not draft or not draft.questions:
            answer += "\n\n" + (gap or REVIEW_GAP)
    state.advance()
    current = state.current.public() if state.current else None
    result = "答对" if grade.is_correct else "复习错题"
    status = f"第 {current.number} 题待答" if current else "本轮练习结束"
    action = "targeted_practice" if draft and draft.questions else ("next_question" if current else "finish")
    return answer, source_names(evidence), StudyUpdate(
        progress=f"第 {grade.number} 题 · {result} → {status}", question=current, grade=grade,
    ), action
