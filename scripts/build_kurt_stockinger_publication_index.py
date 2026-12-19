#!/usr/bin/env python3
"""Create a clean publication index from an OpenAlex author export."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/kurt_stockinger_writing_style_20261204/metadata/openalex_works.json"
OUT = ROOT / "outputs/kurt_stockinger_writing_style_20261204/metadata"


def text_author(author: dict) -> str:
    return author.get("author", {}).get("display_name", "")


def normalized_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def row(work: dict) -> dict:
    primary = work.get("primary_location") or {}
    source = primary.get("source") or {}
    best_oa = work.get("best_oa_location") or {}
    authors = [text_author(item) for item in work.get("authorships", [])]
    return {
        "year": work.get("publication_year"),
        "title": work.get("title"),
        "type": work.get("type"),
        "venue": source.get("display_name"),
        "authors": "; ".join(authors),
        "doi": work.get("doi"),
        "openalex_id": work.get("id"),
        "cited_by_count": work.get("cited_by_count"),
        "is_open_access": (work.get("open_access") or {}).get("is_oa"),
        "oa_status": (work.get("open_access") or {}).get("oa_status"),
        "pdf_url": best_oa.get("pdf_url"),
        "landing_page_url": best_oa.get("landing_page_url") or primary.get("landing_page_url"),
        "abstract_available": bool(work.get("abstract_inverted_index")),
        "normalized_title": normalized_title(work.get("title") or ""),
    }


def score(record: dict) -> tuple:
    """Prefer final articles, DOI records, and records with full-text links."""
    type_score = {
        "article": 5,
        "conference-paper": 4,
        "book-chapter": 3,
        "preprint": 2,
    }.get(record["type"], 1)
    return (
        type_score,
        bool(record["doi"] and "10.48550/arxiv" not in record["doi"].lower()),
        bool(record["pdf_url"]),
        record["cited_by_count"] or 0,
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    works = json.loads(SOURCE.read_text())["results"]
    rows = [row(work) for work in works]
    rows.sort(key=lambda item: (item["year"] or 0, item["title"] or ""), reverse=True)
    write_csv(OUT / "publication_index_all_records.csv", rows)

    selected: dict[str, dict] = {}
    for record in rows:
        key = record["normalized_title"]
        if key not in selected or score(record) > score(selected[key]):
            selected[key] = record
    deduplicated = sorted(
        selected.values(),
        key=lambda item: (item["year"] or 0, item["title"] or ""),
        reverse=True,
    )
    write_csv(OUT / "publication_index_deduplicated.csv", deduplicated)
    print(f"OpenAlex records: {len(rows)}; title-deduplicated works: {len(deduplicated)}")


if __name__ == "__main__":
    main()
