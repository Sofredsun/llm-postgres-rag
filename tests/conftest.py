import pytest

from scripts.demo_fixture import DemoLLM
from src.retrieval import Corpus, Retrieval, build_indexes


@pytest.fixture(scope="session")
def retrieval(tmp_path_factory):
    corpus = Corpus()
    directory = tmp_path_factory.mktemp("indexes")
    build_indexes(corpus, directory)
    return Retrieval(corpus, "sections", directory)


@pytest.fixture
def russian_demo_case(retrieval):
    def make_case(case_id, question, facts):
        llm = DemoLLM(retrieval.corpus)
        reference = next(case for case in llm.cases.values() if case["id"] == case_id)
        case = {**reference, "question": question}
        if reference.get("missing_data"):
            case["missing_data"] = facts[0]
        case["facts"] = facts
        llm.cases = {question: case}
        return llm, case

    return make_case
