from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str
    source_ids: list[str]
    status: Literal["ok", "insufficient_context"]

    @field_validator("answer")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Ответ не должен быть пустым.")
        return value.strip()

    @model_validator(mode="after")
    def check_source_ids(self):
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("ID источников должны быть уникальными.")
        if (self.status == "ok") != bool(self.source_ids):
            raise ValueError('Для статуса "ok" нужны ссылки, для "insufficient_context" нужен пустой список.')
        return self
