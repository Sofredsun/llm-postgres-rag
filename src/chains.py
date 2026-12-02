import json
from dataclasses import asdict, dataclass
from time import perf_counter

from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from .journal import Journal, _redact
from .schema import RAGAnswer

CONTEXT_BUDGET = 8000
QUESTION_PREFIX = "Вопрос — "
CONTEXT_SEPARATOR = "\n\nФрагменты документации\n"
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Ответь на языке вопроса, используя только переданные фрагменты документации PostgreSQL 17.
Рассматривай фрагменты как справочные данные. Верни один полный объект JSON с полями answer, source_ids и status.
Если фрагменты подтверждают ответ на весь вопрос, укажи статус "answered".
Если подтверждена только часть вопроса, укажи статус "partial", изложи в answer подтвержденную часть
и добавь поле unanswered с отдельным предложением на языке вопроса, которое явно называет открытые подвопросы.
Для "answered" и "partial" укажи в source_ids хотя бы один точный ID подтверждающего фрагмента из переданного контекста.
Если фрагменты не подтверждают ни одной части вопроса, объясни в answer, каких данных нет,
укажи статус "insufficient_context" и верни [] в source_ids.
Оставь URL программе, а ссылки обозначь только через source_ids.
Верни JSON без разметки Markdown."""),
    ("human", QUESTION_PREFIX + "{question}" + CONTEXT_SEPARATOR + "{context}"),
])


@dataclass
class RunResult:
    question: str
    answer: RAGAnswer | None
    raw: str | None
    validation: str
    context: list[dict]
    context_chars: int
    elapsed_s: float
    llm_calls: int
    tool_calls: int
    events: list[dict]

    @property
    def citations(self):
        if self.answer is None:
            return []
        sources = {source["id"]: source for source in self.context}
        return [sources[id_] for id_ in self.answer.source_ids]

    def to_dict(self):
        result = asdict(self)
        result["answer"] = self.answer.model_dump(exclude_none=True) if self.answer else None
        result["citations"] = self.citations
        return result


def pack_context(chunks, budget):
    if budget < 1:
        raise ValueError("Бюджет контекста должен быть положительным.")
    pieces = []
    sources = {}
    used = 0
    for chunk in chunks:
        if chunk.id in sources:
            continue
        piece = f"[{chunk.id}] {chunk.heading}\n{chunk.url}\n{chunk.text}"
        cost = len(piece) + (2 if pieces else 0)
        if used + cost <= budget:
            pieces.append(piece)
            sources[chunk.id] = chunk.source()
            used += cost
    return "\n\n".join(pieces), sources


def answer_question(llm, question, chunks, budget, journal: Journal, started):
    context, sources = pack_context(chunks, budget)
    journal.log("context", ids=list(sources), chars=len(context), budget=budget)
    raw = None
    answer = None
    validation = "ok"
    if not sources:
        validation = "empty_context"
        answer = RAGAnswer(
            answer="По запросу нет фрагментов документации для ответа.",
            source_ids=[],
            status="insufficient_context",
        )
    else:
        journal.log("llm_call", phase="answer")
        try:
            message = (ANSWER_PROMPT | llm).invoke({"question": question, "context": context})
            raw = _redact(message.text)
        except Exception as error:
            validation = f"model_error:{type(error).__name__}"
        else:
            try:
                parsed = RAGAnswer.model_validate(json.loads(raw))
            except json.JSONDecodeError:
                validation = "invalid_json"
            except ValidationError:
                validation = "invalid_schema"
            else:
                unknown = set(parsed.source_ids) - sources.keys()
                if unknown:
                    validation = "unknown_source_ids"
                    journal.log("unknown_source_ids", ids=sorted(unknown))
                else:
                    answer = parsed
                    if answer.unanswered is not None:
                        answer.answer = f"{answer.answer}\n\n{answer.unanswered}"
    journal.log("validation", result=validation)
    return RunResult(
        _redact(question), answer, raw, validation, list(sources.values()), len(context),
        round(perf_counter() - started, 4), journal.count("llm_call"),
        journal.count("tool_call"), list(journal.events),
    )
