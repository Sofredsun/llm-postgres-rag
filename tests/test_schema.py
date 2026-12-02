import pytest
from pydantic import ValidationError

from src.schema import RAGAnswer


@pytest.mark.parametrize("payload", [
    {"status": "partial", "source_ids": ["id"]},
    {"status": "partial", "source_ids": ["id"], "unanswered": "  "},
    {"status": "partial", "source_ids": [], "unanswered": "Остался второй вопрос."},
    {"status": "answered", "source_ids": ["id"], "unanswered": "Остался второй вопрос."},
    {"status": "ok", "source_ids": ["id"]},
])
def test_answer_schema_rejects_inconsistent_status(payload):
    with pytest.raises(ValidationError):
        RAGAnswer.model_validate({"answer": "Ответ на первую часть.", **payload})
