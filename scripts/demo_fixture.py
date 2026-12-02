"""Подставляет ответы LangChain для демонстрации без доступа к модели."""

import json
import re

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from src.chains import CONTEXT_SEPARATOR, QUESTION_PREFIX
from src.evaluation import load_questions


class DemoLLM(RunnableLambda):
    def __init__(self, corpus):
        self.cases = {entry["question"]: entry for entry in load_questions(corpus) if entry["id"] in {"q11", "q12"}}
        super().__init__(self._answer)

    def bind_tools(self, tools):
        return RunnableLambda(self._plan)

    def _plan(self, messages):
        case = self.cases[messages[1].content]
        results = [json.loads(message.content) for message in messages if isinstance(message, ToolMessage)]
        step = len(results)
        if case["id"] == "q12":
            if not step:
                return self._call(step, "search_fulltext", query="university disk quota gigabytes", k=2)
            return AIMessage(content="[]")
        if not step:
            return self._call(step, "grep_corpus", needle=case["evidence"][0][1], limit=1)
        if step == 1:
            match = results[0]["matches"][0]
            return self._call(step, "read_file", path=match["path"], start=match["line"], end=match["line"])
        if step == 2:
            return self._call(step, "grep_corpus", needle=case["evidence"][1][1], limit=1)
        return AIMessage(content=json.dumps(results[1]["ids"] + results[2]["ids"]))

    @staticmethod
    def _call(step, name, **args):
        return AIMessage(content="", tool_calls=[{"id": f"demo-{step}", "name": name, "args": args}])

    def _answer(self, prompt):
        content = prompt.to_messages()[-1].content
        question, context = content.removeprefix(QUESTION_PREFIX).split(CONTEXT_SEPARATOR, 1)
        case = self.cases[question]
        blocks = re.split(r"(?m)^\[([^\n\]]+\.md:L\d+-L\d+)\] ", context)
        found = {}
        for index, (_, needle) in enumerate(case["evidence"]):
            supports = next((id_ for id_, text in zip(blocks[1::2], blocks[2::2])
                             if needle.casefold() in text.casefold()), None)
            if supports:
                found[index] = supports
        if not found:
            answer = (
                "В переданных фрагментах нет сведений для ответа."
                if case["evidence"]
                else " ".join(case["facts"])
            )
            result = {"status": "insufficient_context", "answer": answer, "source_ids": []}
        else:
            result = {
                "status": "answered",
                "answer": " ".join(case["facts"][index] for index in found),
                "source_ids": list(dict.fromkeys(found.values())),
            }
            if len(found) < len(case["evidence"]):
                missing = (
                    "почему ORDER BY может потребовать сортировки"
                    if 0 in found
                    else "как работают Bitmap Index Scan и Bitmap Heap Scan"
                )
                result.update(status="partial", unanswered=f"По этим фрагментам нельзя объяснить, {missing}.")
        return AIMessage(content=json.dumps(result))
