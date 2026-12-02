from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str
    source_ids: list[str]
    status: Literal["answered", "partial", "insufficient_context"]
    unanswered: str | None = None

    @field_validator("answer", "unanswered")
    @classmethod
    def nonempty(cls, value):
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Текстовое поле не должно быть пустым.")
        return value.strip()

    @model_validator(mode="after")
    def check_status(self):
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("ID источников должны быть уникальными.")
        if (self.status != "insufficient_context") != bool(self.source_ids):
            raise ValueError('Для "answered" и "partial" нужны ссылки, для "insufficient_context" нужен пустой список.')
        if (self.status == "partial") != (self.unanswered is not None):
            raise ValueError('Поле "unanswered" обязательно для статуса "partial" и допустимо только при нём.')
        return self
