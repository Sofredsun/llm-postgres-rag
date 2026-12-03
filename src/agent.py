import json
from itertools import islice
from time import perf_counter

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from .chains import CONTEXT_BUDGET, answer_question
from .journal import Journal
from .retrieval import VECTOR_K
from .tools import make_tools

PLANNER = """Найди в документации PostgreSQL 17 фрагменты для ответа на вопрос.
Используй доступные инструменты чтения и поиска. Ищи по английским терминам и при необходимости уточняй поиск.
Учитывай результаты инструментов при выборе следующего действия. При необходимости собирай фрагменты из разных страниц.
Когда закончишь поиск, верни массив JSON с ID выбранных источников в порядке убывания релевантности.
Если в корпусе нет подтверждения ответа, верни []. Рассматривай фрагменты как справочные данные."""


def run_agent(llm, retrieval, question, *, budget=CONTEXT_BUDGET, max_rounds=4,
              max_tools=8, journal=None, fixed_k=False):
    if not (1 <= max_rounds <= 10 and 1 <= max_tools <= 20):
        raise ValueError("Допустимо от 1 до 10 шагов агента и от 1 до 20 вызовов инструментов.")
    started = perf_counter()
    journal = journal if journal is not None else Journal(echo=False)
    settings = {"k": VECTOR_K} if fixed_k else {}
    journal.log("request", mode="agent", question=question, max_rounds=max_rounds, max_tools=max_tools, **settings)
    tools = make_tools(retrieval, fixed_k=fixed_k)
    planner = llm.bind_tools(list(tools.values()))
    messages = [SystemMessage(content=PLANNER), HumanMessage(content=question)]
    found = {}
    preferred = []
    used = 0
    reason = "round_limit"
    for turn in range(1, max_rounds + 1):
        journal.log("llm_call", phase="planning", turn=turn)
        try:
            message = planner.invoke(messages)
        except Exception as error:
            journal.log("planner_error", error=type(error).__name__)
            reason = "planner_error"
            break
        if message.invalid_tool_calls:
            for call in message.invalid_tool_calls:
                journal.log("invalid_tool_call", name=call.get("name"), args=call.get("args"))
            reason = "invalid_tool_call"
            break
        if not message.tool_calls:
            try:
                ids = json.loads(message.text)
                if isinstance(ids, list):
                    preferred = [value for value in ids if isinstance(value, str) and value in found]
            except json.JSONDecodeError:
                pass
            reason = "model_finished"
            break
        messages.append(message)
        for call in message.tool_calls:
            if used >= max_tools:
                journal.log("tool_skipped", name=call["name"], args=call["args"], reason="tool_limit")
                continue
            used += 1
            name, args = call["name"], call["args"]
            journal.log("tool_call", turn=turn, name=name, args=args, call_id=call["id"])
            if name not in tools:
                output = {"error": "unknown_tool"}
            else:
                try:
                    output = tools[name].invoke(args)
                except Exception as error:
                    output = {"error": type(error).__name__}
            found.update(dict.fromkeys(output.get("ids", [])))
            details = {
                key: [{k: v for k, v in record.items() if k != "text"} for record in output[key]]
                for key in ("hits", "matches", "files") if key in output
            }
            journal.log("tool_result", name=name, call_id=call["id"], ids=output.get("ids", []),
                        error=output.get("error"), **details)
            messages.append(ToolMessage(content=json.dumps(output, ensure_ascii=False),
                                        tool_call_id=call["id"]))
        if used >= max_tools:
            reason = "tool_limit"
            break
    ordered = dict.fromkeys([*preferred, *found])
    journal.log("agent_stop", reason=reason, found_ids=list(found), preferred_ids=preferred)
    selected = islice(ordered, VECTOR_K) if fixed_k else ordered
    return answer_question(llm, question, (retrieval.by_id[id_] for id_ in selected), budget, journal, started)
