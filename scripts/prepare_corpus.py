"""Загружает документацию PostgreSQL 17 и преобразует ее в Markdown с сохранением ссылок."""

import argparse
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parents[1] / "corpus"
BASE = "https://www.postgresql.org/docs/17/"
SOURCE_TYPE = "postgresql_documentation"
PAGES = {"using-explain": "query-plans"} | dict.fromkeys(
    (
        "indexes-intro", "indexes-types", "indexes-multicolumn", "indexes-ordering",
        "indexes-bitmap-scans", "indexes-unique", "indexes-expressional", "indexes-partial",
        "indexes-index-only-scans", "indexes-opclass", "indexes-collations", "indexes-examine",
    ),
    "indexes",
)


def inline(node, url):
    if isinstance(node, NavigableString):
        return re.sub(r"\s+", " ", str(node))
    body = "".join(inline(child, url) for child in node.children)
    if node.name in {"code", "tt", "kbd"} and body:
        fence = "`" * (1 + max([len(part) for part in re.findall(r"`+", body)], default=0))
        padding = " " if body.startswith("`") or body.endswith("`") else ""
        return f"{fence}{padding}{body}{padding}{fence}"
    if node.name == "a" and node.get("href") and body and "id_link" not in node.get("class", []):
        return f"[{body}]({urljoin(url, node['href'])})"
    if node.name == "a" and "id_link" in node.get("class", []):
        return ""
    return body


def blocks(node: Tag, url: str):
    if re.fullmatch(r"h[1-6]", node.name):
        anchor = node.find_parent(id=True)
        if anchor:
            yield f'<a id="{anchor["id"]}"></a>'
        level = max(1, int(node.name[1]) - 1)
        yield "#" * level + " " + inline(node, url).strip()
    elif node.name == "pre":
        kind = "sql" if "programlisting" in node.get("class", []) else "text"
        yield f"```{kind}\n{node.get_text().strip(chr(10))}\n```"
    elif node.name in {"p", "dt", "caption"}:
        yield inline(node, url).strip()
    elif node.name in {"ol", "ul"}:
        for index, child in enumerate(node.find_all("li", recursive=False), 1):
            marker = f"{index}. " if node.name == "ol" else "- "
            for position, block in enumerate(child_blocks(child, url)):
                lines = block.splitlines()
                yield "\n".join(
                    [((marker if position == 0 else " " * len(marker)) + lines[0])]
                    + [" " * len(marker) + line for line in lines[1:]]
                )
    elif node.name == "table":
        for row in node.find_all("tr"):
            yield "- " + " · ".join(inline(cell, url).strip() for cell in row.find_all(["th", "td"], recursive=False))
    elif not {"toc", "navheader", "navfooter"}.intersection(node.get("class", [])):
        yield from child_blocks(node, url)


def child_blocks(node, url):
    for child in node.children:
        if isinstance(child, Tag):
            yield from (block for block in blocks(child, url) if block.strip())


def convert(html: bytes, url: str, downloaded: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    section = soup.select_one("#docContent > .sect1")
    if section is None:
        raise ValueError(f"На странице {url} не найден основной раздел документации.")
    header = f"---\nurl: {url}\ndownloaded: {downloaded}\n---"
    return "\n\n".join([header, *blocks(section, url)]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", nargs="*", metavar="СТРАНИЦА", help="Названия страниц без расширения .html.")
    parser.add_argument("--html-dir", type=Path, metavar="КАТАЛОГ", help="Каталог с ранее загруженными HTML-файлами.")
    parser.add_argument(
        "--date", default=date.today().isoformat(), type=date.fromisoformat, metavar="ГГГГ-ММ-ДД",
        help="Дата загрузки для манифеста. По умолчанию используется текущая дата.",
    )
    args = parser.parse_args()
    manifest = ROOT / "manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    for page in args.pages or PAGES:
        if page not in PAGES:
            parser.error(f"Страница {page!r} не входит в список источников корпуса.")
        url = f"{BASE}{page}.html"
        if args.html_dir:
            html = (args.html_dir / f"{page}.html").read_bytes()
        else:
            with urlopen(url, timeout=30) as response:
                html = response.read()
        path = f"{PAGES[page]}/{page}.md"
        output = ROOT / "docs" / path
        markdown = convert(html, url, str(args.date))
        if args.html_dir is None:
            raw = ROOT / "html" / f"{page}.html"
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(html)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8", newline="\n")
        records[path] = {"url": url, "downloaded": str(args.date), "source_type": SOURCE_TYPE}
        print(f"Сохранен Markdown-файл {path}")
    manifest.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
