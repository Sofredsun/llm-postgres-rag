from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field

logger = logging.getLogger("postgres_rag")
STEP_LABELS = {
    "request": "Запрос",
    "retrieval": "Векторный поиск и BM25",
    "context": "Итоговый контекст",
    "llm_call": "Вызов модели",
    "planner_error": "Ошибка планирования",
    "invalid_tool_call": "Некорректный вызов инструмента",
    "tool_call": "Вызов инструмента",
    "tool_result": "Результат инструмента",
    "tool_skipped": "Пропущенный вызов инструмента",
    "agent_stop": "Остановка агента",
    "unknown_source_ids": "Неизвестные ID источников",
    "validation": "Проверка ответа",
}


def _redact(text: str) -> str:
    """Не допускает попадания токена в журнал, даже если он оказался в тексте."""
    key = os.getenv("LITELLM_API_KEY", "")
    if key and len(key) > 4 and key in text:
        text = text.replace(key, "***")
    return text


@dataclass
class Journal:
    echo: bool = True
    events: list[dict] = field(default_factory=list)
    _t0: float = field(default_factory=time.perf_counter)

    def log(self, step: str, **data) -> None:
        event = {
            "t": round(time.perf_counter() - self._t0, 3),
            "step": step,
            **json.loads(_redact(json.dumps(data, ensure_ascii=False))),
        }
        self.events.append(event)
        line = self.format_event(event)
        logger.info(line)
        if self.echo:
            print(line)

    @staticmethod
    def format_event(event: dict) -> str:
        details = " ".join(
            f"{k}={v if isinstance(v, (int, float)) else json.dumps(v, ensure_ascii=False)}"
            for k, v in event.items()
            if k not in ("t", "step")
        )
        label = STEP_LABELS.get(event["step"], event["step"])
        return _redact(f"[{event['t']:7.3f} с] {label} {details}".rstrip())

    def steps(self) -> list[str]:
        return [e["step"] for e in self.events]

    def count(self, step: str) -> int:
        return sum(1 for e in self.events if e["step"] == step)

    def text(self) -> str:
        return "\n".join(self.format_event(e) for e in self.events)

    def clear(self) -> None:
        self.events.clear()
        self._t0 = time.perf_counter()
