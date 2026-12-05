# llm-postgres-rag

Базовый и агентский RAG. Ассистент отвечает по 13 страницам официальной документации PostgreSQL 17 об индексах и планах запросов. Базовый режим собирает контекст за один проход и обращается к модели один раз. Агент может уточнить запрос, переключиться между видами поиска и открыть конкретный файл. Оба режима выводят статус ответа и ссылки на использованные фрагменты.

## Материалы для сдачи

| Требование | Где смотреть |
| --- | --- |
| Исходный код и Jupyter Notebook | [Исходный код](src/) · [Ноутбук с сохраненными выводами](notebooks/demo.ipynb) |
| Сборка корпуса, построение индексов и запуск обоих режимов | [Инструкция по запуску](#запуск) |
| Список URL и зафиксированные зависимости | [Манифест корпуса с URL](corpus/manifest.json) · [requirements.txt](requirements.txt) |
| Контрольные вопросы, ожидаемые факты и источники | [Контрольные вопросы](report/questions.json). Для вопросов без ответа указано, каких данных не хватает. |
| Отчет | [Отчет в Markdown](report/report.md). Включает сравнение разбиений, таблицу результатов обоих режимов, два разбора с фрагментами журналов и настройки эксперимента. |
| Демонстрация на защите | [Ноутбук](notebooks/demo.ipynb). **q10** — один вопрос в двух режимах, **q07** — переход между инструментами поиска, **q08** — ответ при нехватке сведений. |

Выбран вариант **PostgreSQL**

**Дополнительные материалы:** [сравнение разбиений](report/retrieval_comparison.json) ·
[сводка прогона](report/runs/vector-20261204-153628-254934/summary.json) ·
[ручная проверка ответов](report/runs/vector-20261204-153628-254934/review.md).

Основной прогон от 4 декабря 2026 года сравнивает векторную базу с агентом. CLI и ноутбук используют одну реализацию базового режима с одним векторным поиском по исходному вопросу. Ноутбук по умолчанию читает сохраненный прогон. В CLI опция --hybrid включает базу E5 + BM25 для дополнительного сравнения.

## Структура

| Путь | Назначение |
| --- | --- |
| [src/config.py](src/config.py) | Чтение .env и клиент LiteLLM |
| [src/encoder.py](src/encoder.py), [src/retrieval.py](src/retrieval.py) | Энкодер E5, два разбиения, векторный поиск, BM25 и связь строк с ID |
| [src/baseline.py](src/baseline.py), [src/agent.py](src/agent.py) | Базовый RAG и цикл агентского поиска |
| [src/tools.py](src/tools.py) | Векторный поиск, BM25, grep по строкам и навигация |
| [src/chains.py](src/chains.py), [src/schema.py](src/schema.py) | Контекст, цепочка LangChain, схема Pydantic и проверка ссылок |
| [src/journal.py](src/journal.py), [src/evaluation.py](src/evaluation.py) | События выполнения, разбор эталонов и расчет метрик |
| [scripts/prepare_corpus.py](scripts/prepare_corpus.py), [scripts/build_indexes.py](scripts/build_indexes.py) | Подготовка Markdown, сборка индексов и сравнение разбиений |
| [scripts/run_evaluation.py](scripts/run_evaluation.py) | Запуск обоих режимов текущего CLI и запись артефактов |
| [corpus/html/](corpus/html/), [corpus/docs/](corpus/docs/), [corpus/manifest.json](corpus/manifest.json) | Исходные HTML, снимок Markdown, даты загрузки и URL |
| [tests/](tests/), [pytest.ini](pytest.ini) | Тесты корпуса, цепочек, инструментов и оценки |
| [notebooks/demo.ipynb](notebooks/demo.ipynb) | Демонстрация по заданию и запуск сравнения с векторной базой |
| [report/](report/), [report/runs/vector-20261204-153628-254934/](report/runs/vector-20261204-153628-254934/) | Вопросы, отчет, поисковые выдачи, настройки, 24 журнала и ручные оценки |

## Требования

Использовался Python 3.12.9. Прямые зависимости зафиксированы в requirements.txt. В рабочем окружении PyTorch имел версию 2.9.1+cu126, поиск выполняется на CPU. При первом запуске энкодера нужен доступ к Hugging Face или подготовленный кеш indexes/model-cache с весами около 1,1 ГБ. Для генерации нужен доступ к университетскому LiteLLM и персональный токен для qwen3.8-27b. Сервер PostgreSQL для работы с корпусом не требуется

## Установка

Команды рассчитаны на PowerShell и выполняются из корня репозитория.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

### Токен

Возьмите адрес API из .env.example или из настроек вашего сервера и заполните .env. Переменные, уже заданные в окружении, имеют приоритет.

```dotenv
LITELLM_BASE_URL=<адрес_OpenAI-совместимого_API_с_/v1>
LITELLM_API_KEY=<персональный_токен>
MODEL_NAME=qwen3.8-27b
```

<details>
<summary>Установка на Linux/macOS</summary>

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

В командах запуска используйте `.venv/bin/python`.

</details>

## Запуск

### Корпус и индексы

Для воспроизведения используйте готовый Markdown из corpus/docs/ от 30 ноября 2026 года или пересоберите его из приложенных HTML. Для эксперимента на актуальных страницах ветки 17 запустите вторую команду. Она записывает исходные ответы сервера в corpus/html/ и обновляет Markdown и манифест.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_corpus --html-dir corpus/html --date 2026-11-30
.\.venv\Scripts\python.exe -m scripts.prepare_corpus
```

```powershell
.\.venv\Scripts\python.exe -m scripts.build_indexes
```

Сборка сохраняет векторы E5 и статистики BM25 для обоих разбиений в indexes/vectors.npz. При запуске ассистент загружает готовые индексы. Если архив создан до добавления BM25, пересоберите его этой командой. Индексация выполняется локально. [Выдачи обоих разбиений](report/retrieval_comparison.json) · [Офлайн-выдача на 12 вопросах](report/offline_retrieval.json)

### Два режима на одном вопросе и контрольный прогон

Первая команда запускает векторный базовый и агентский режимы на q10 и использует LLM для дополнительной автоматической оценки вне замера ответа. Вторая запускает сравнение на всех 12 вопросах для ручной оценки. Третья включает гибридную базу на q10. Для всех команд нужны токен, доступ к LiteLLM и новый выходной каталог.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_evaluation --question q10 --output report/runs/check-q10
.\.venv\Scripts\python.exe -m scripts.run_evaluation --final --output report/runs/reproduction-vector
.\.venv\Scripts\python.exe -m scripts.run_evaluation --question q10 --hybrid --output report/runs/check-q10-hybrid
```

Журналы сохраняются по одному JSON на вопрос и режим, рядом с settings.json и summary.json. Режим --final фиксирует копию вопросов и прогревает энкодер перед замерами. На сохраненном корпусе используется разбиение sections, k=5 и общий предел в пять фрагментов и 8000 символов.

### Тесты

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Тесты не обращаются к LiteLLM. Для тестов индексации нужен кеш E5 или доступ к Hugging Face.

### Ноутбук

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name llm-postgres-rag --display-name "Python (llm-postgres-rag)"
.\.venv\Scripts\python.exe -m jupyterlab notebooks/demo.ipynb
```

Выберите ядро **Python (llm-postgres-rag)** и выполните ячейки сверху вниз через **Run → Run All Cells**. Сохраненные ответы читаются локально. Для живых поисковых инструментов нужен построенный индекс и кеш энкодера либо доступ к Hugging Face. Без токена можно воспроизвести весь основной показ. Если JupyterLab загружается из системного Python и сообщает, что не находит index.html в .venv, укажите каталог приложения через --app-dir. Пакетный запуск ниже сохраняет исполненную копию в indexes/.

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute notebooks/demo.ipynb --output-dir indexes --output demo-verified --ExecutePreprocessor.kernel_name=llm-postgres-rag --ExecutePreprocessor.timeout=600
```

Чтобы повторить сравнение по протоколу задания, установите RAG_LIVE_RUN=all. Режим q10 делает живой парный запуск только на q10. Оба сохраняют отдельные журналы. Это сравнение требует доступа к LiteLLM.

```powershell
$env:RAG_LIVE_RUN = 'all'
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute notebooks/demo.ipynb --output-dir indexes --output demo-vector --ExecutePreprocessor.kernel_name=llm-postgres-rag --ExecutePreprocessor.timeout=7200
Remove-Item Env:RAG_LIVE_RUN
```

Ячейка печатает каталог report/runs/vector-… с 24 журналами, копией вопросов и технической сводкой. Для итоговых оценок сверяйте факты с reference_passages, а подтверждение высказываний отдельно с текстом citations
