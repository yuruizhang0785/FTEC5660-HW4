"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek
from rank_bm25 import BM25Okapi

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        raise ValueError("table_html must contain a <table> element")

    rows = [row for row in table.find_all("tr") if row.find_parent("table") is table]
    cell_texts: dict[tuple[int, int], str] = {}
    cell_sources: dict[tuple[int, int], Any] = {}
    max_column = 0

    for row_index, row in enumerate(rows):
        column = 0
        cells = row.find_all(("th", "td"), recursive=False)
        for cell in cells:
            while (row_index, column) in cell_sources:
                column += 1

            text = cell.get_text(" ", strip=True)
            try:
                colspan = max(1, int(cell.get("colspan", 1)))
            except (TypeError, ValueError):
                colspan = 1
            try:
                rowspan = max(1, int(cell.get("rowspan", 1)))
            except (TypeError, ValueError):
                rowspan = 1

            for row_offset in range(rowspan):
                for column_offset in range(colspan):
                    position = (row_index + row_offset, column + column_offset)
                    cell_texts[position] = text
                    cell_sources[position] = cell
                    max_column = max(max_column, column + column_offset + 1)
            column += colspan

    header_indices = {
        index for index, row in enumerate(rows) if row.find_parent("thead") is not None
    }
    if not header_indices:
        for index, row in enumerate(rows):
            cells = row.find_all(("th", "td"), recursive=False)
            has_column_header = any(
                cell.name == "th" and cell.get("scope") != "row" for cell in cells
            )
            header_cells = cells[1:] if cells and cells[0].name == "td" else cells
            if has_column_header and header_cells and all(
                cell.name == "th" and cell.get("scope") != "row"
                for cell in header_cells
            ):
                header_indices.add(index)
            else:
                break

    caption = table.find("caption", recursive=False)
    lines = []
    if caption is not None:
        caption_text = caption.get_text(" ", strip=True)
        if caption_text:
            lines.append(f"Caption: {caption_text}")

    for row_index in range(len(rows)):
        if row_index in header_indices:
            continue

        row = [cell_texts.get((row_index, column), "") for column in range(max_column)]
        sources = [cell_sources.get((row_index, column)) for column in range(max_column)]
        label_column = next((i for i, text in enumerate(row) if text), None)
        if label_column is None:
            continue
        row_label = row[label_column]
        label_source = sources[label_column]

        rendered_values = []
        for column in range(label_column + 1, max_column):
            value = row[column]
            if not value or sources[column] is label_source:
                continue

            headers = []
            for header_index in sorted(header_indices):
                header = cell_texts.get((header_index, column), "")
                if header and header not in headers:
                    headers.append(header)
            column_header = " ".join(headers) or f"Column {column + 1}"
            rendered_values.append(f"{row_label} | {column_header}: {value}")

        if not rendered_values:
            continue

        line = ""
        for rendered_value in rendered_values:
            candidate = f"{line} | {rendered_value}" if line else rendered_value
            if line and len(candidate) > MAX_LINE_CHARS:
                lines.append(line)
                line = rendered_value
            else:
                line = candidate
        if line:
            lines.append(line)

    return "\n".join(lines)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    body = soup.body
    header_parts = [title]
    if body is not None:
        header_parts.extend(
            heading.get_text(" ", strip=True)
            for heading in body.find_all(("h1", "h2"), limit=3)
        )
    header_text = " ".join(part for part in header_parts if part)

    if re.search(r"\bearnings?\b.*\bcall\b", header_text, re.IGNORECASE):
        doc_type = "earnings_call"
    elif re.search(r"\bresearch\b|\bresults?\s+review\b", header_text, re.IGNORECASE):
        doc_type = "research_report"
    elif re.search(r"\bannual\s+report\b", header_text, re.IGNORECASE):
        doc_type = "annual_report"
    else:
        raise ValueError(f"Cannot determine document type from header: {header_text!r}")

    year_match = re.search(
        r"\b(?:FY\s*|Full\s+Year\s+|Annual\s+Report\s+)(\d{4})\b",
        header_text,
        re.IGNORECASE,
    )
    if year_match is None:
        raise ValueError(f"Cannot determine fiscal year from header: {header_text!r}")

    heading = body.find("h1") if body is not None else None
    if heading is None:
        raise ValueError(f"Cannot determine company from document {file_name!r}")
    company = heading.get_text(" ", strip=True)
    if doc_type == "earnings_call":
        company = re.sub(r"\s+\([^)]*:\s*[^)]*\)\s*$", "", company)
    elif doc_type == "research_report":
        company = re.sub(r"\s+\([A-Z0-9.-]+\)\s*$", "", company)
    company = company.strip()
    if not company:
        raise ValueError(f"Cannot determine company from document {file_name!r}")

    metadata = {
        "source": file_name,
        "company": company,
        "fiscal_year": int(year_match.group(1)),
        "doc_type": doc_type,
    }

    for table in soup.find_all("table"):
        table.replace_with(table_to_text(str(table)))
    for element in soup.find_all(("nav", "script", "style", "noscript")):
        element.decompose()

    text = (body or soup).get_text(" ", strip=True)
    chunks: list[Document] = []

    def add_chunk(content: str) -> None:
        chunks.append(Document(page_content=content, metadata=metadata.copy()))

    words = text.split()
    current_words: list[str] = []
    current_length = 0

    for word in words:
        if len(word) > MAX_CHUNK_CHARS:
            if current_words:
                add_chunk(" ".join(current_words))
                current_words = []
                current_length = 0
            for start in range(0, len(word), MAX_CHUNK_CHARS):
                add_chunk(word[start : start + MAX_CHUNK_CHARS])
            continue

        added_length = len(word) + (1 if current_words else 0)
        if current_words and current_length + added_length > MAX_CHUNK_CHARS:
            add_chunk(" ".join(current_words))
            current_words = []
            current_length = 0
            added_length = len(word)
        current_words.append(word)
        current_length += added_length

    if current_words:
        add_chunk(" ".join(current_words))
    return chunks


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    ### YOUR CODE HERE
    return {}


_RETRIEVAL_STOP_WORDS = {
    "a", "about", "after", "all", "an", "and", "are", "as", "at", "be", "by",
    "did", "do", "for", "from", "had", "has", "have", "how", "in", "into", "is",
    "it", "its", "me", "much", "of", "on", "or", "the", "their", "them", "they",
    "this", "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "year", "fiscal", "fy", "december", "january",
    "march", "june", "september", "q4", "fourth", "quarter", "usd", "million",
    "millions", "percent", "company", "companies", "report", "annual", "end",
    "date", "more", "higher", "held", "hold", "s", "city",
    "value", "large", "management", "guide", "guidance", "research", "forecast",
    "announce", "announc", "doe",
}


def _retrieval_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())
    normalized = []
    for token in tokens:
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        else:
            if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]
            if len(token) > 5 and token.endswith("ing"):
                token = token[:-3]
            elif len(token) > 4 and token.endswith("ed"):
                token = token[:-2]
        if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            token = token[:-1]
        normalized.append(token)
    return normalized


def _question_companies(question: str, companies: dict[str, str]) -> list[str]:
    question_words = _retrieval_tokens(question)
    found = []
    for key in companies:
        company_words = _retrieval_tokens(key)
        if not company_words:
            continue
        width = len(company_words)
        if any(question_words[i : i + width] == company_words for i in range(len(question_words) - width + 1)):
            found.append(key)
    return found


def _topic_terms(question: str, company_names: list[str]) -> list[str]:
    excluded = set(_RETRIEVAL_STOP_WORDS)
    for name in company_names:
        excluded.update(_retrieval_tokens(name))
    if re.search(r"\bearnings?\s+call\b", question, re.IGNORECASE):
        excluded.update(("earn", "call"))
    for source_name in re.findall(
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+Equity Research\b", question
    ):
        excluded.update(_retrieval_tokens(source_name))
    excluded.update(re.findall(r"\b(?:fy)?20\d{2}\b", question, re.IGNORECASE))
    return [
        token for token in _retrieval_tokens(question)
        if token not in excluded and not token.isdigit()
        and not re.fullmatch(r"fy20\d{2}", token)
    ]


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    tokens = [_retrieval_tokens(chunk.page_content) for chunk in chunks]
    companies: dict[str, str] = {}
    for chunk in chunks:
        name = str((chunk.metadata or {}).get("company", "")).strip()
        key = company_key(name)
        if key and key not in companies:
            companies[key] = name

    return {
        "chunks": list(chunks),
        "tokens": tokens,
        "bm25": BM25Okapi(tokens) if tokens else None,
        "companies": companies,
    }


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    chunks = index["chunks"]
    if not chunks or index["bm25"] is None:
        return []

    company_keys = _question_companies(question, index["companies"])
    if not company_keys:
        return []

    year_match = re.search(r"\b(?:FY\s*)?(20\d{2})\b", question, re.IGNORECASE)
    requested_year = int(year_match.group(1)) if year_match else None
    topic_terms = _topic_terms(
        question, [index["companies"][key] for key in company_keys]
    )
    if not topic_terms:
        return []

    query_tokens = list(dict.fromkeys(topic_terms))
    scores = index["bm25"].get_scores(query_tokens)
    preferred_type = (
        "earnings_call" if re.search(r"\bearnings?\s+call\b", question, re.IGNORECASE)
        else "research_report"
        if re.search(r"\bresearch\b|\bresults?\s+review\b|\brating\b|\btarget\s+price\b|\bforecast\b",
                     question, re.IGNORECASE)
        else "annual_report"
    )

    per_company: dict[str, list[tuple[float, int, Document]]] = {}
    for company_key_value in company_keys:
        candidates = []
        for position, chunk in enumerate(chunks):
            metadata = chunk.metadata or {}
            if company_key(str(metadata.get("company", ""))) != company_key_value:
                continue
            year = as_year(metadata.get("fiscal_year"))
            if requested_year is not None and year not in (
                requested_year - 1, requested_year, requested_year + 1
            ):
                continue
            text_tokens = set(index["tokens"][position])
            matched_terms = set(query_tokens) & text_tokens
            # Require enough of the question's distinguishing terms to be present;
            # this prevents a merely related report from making an unsupported query answerable.
            required_matches = max(1, (3 * len(set(query_tokens)) + 3) // 4)
            if len(matched_terms) < required_matches:
                continue
            score = float(scores[position])
            if requested_year is not None:
                if year == requested_year:
                    score += 1.0
                elif year == requested_year - 1:
                    if metadata.get("doc_type") == "annual_report":
                        continue
                    if str(requested_year) not in chunk.page_content:
                        continue
                elif year == requested_year + 1 and str(requested_year) not in chunk.page_content:
                    continue
            if metadata.get("doc_type") == preferred_type:
                score += 0.25
            candidates.append((score, position, chunk))

        if not candidates:
            return []
        per_company[company_key_value] = sorted(
            candidates, key=lambda item: (-item[0], item[1])
        )

    # Reserve one best passage for every named company before filling the remaining
    # slots, so a comparison cannot be dominated by one company's similar passages.
    selected = [items[0] for items in per_company.values()]
    selected_positions = {item[1] for item in selected}
    remaining = sorted(
        (item for items in per_company.values() for item in items if item[1] not in selected_positions),
        key=lambda item: (-item[0], item[1]),
    )
    selected.extend(remaining[: max(0, MAX_RETRIEVED - len(selected))])
    selected.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in selected[:MAX_RETRIEVED]]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
