"""Section-aware Markdown chunker for the Tarangini Softworks employee handbook."""
from __future__ import annotations

import re
from dataclasses import dataclass

_CHAPTER_RE = re.compile(r"^##\s+(.+?)\s*$")
_SECTION_RE = re.compile(r"^###\s+((?:[A-Z]|\d+)\.\d+)\s+(.+?)\s*$")
_ABBR_LINE_RE = re.compile(r"^-\s+([A-Za-z0-9&]+)\s*:\s*(.+?)\s*$")
_TRAILING_REF_RE = re.compile(r"\s*\([^)]*\)\s*\.?\s*$")


@dataclass(frozen=True)
class SectionChunk:
    """A single numbered handbook section with its chapter metadata and full body."""

    section_id: str
    title: str
    section: str
    chapter: str
    body: str
    is_superseded: bool = False


@dataclass(frozen=True)
class ParsedHandbook:
    """Structured sections and Appendix B abbreviations parsed from handbook Markdown."""

    sections: tuple[SectionChunk, ...]
    abbreviations: dict[str, str]
    superseded_ids: frozenset[str]


def _parse_abbreviations(body: str) -> dict[str, str]:
    """Extract abbreviation -> expanded phrase pairs from Appendix B.1."""
    mapping: dict[str, str] = {}
    for line in body.splitlines():
        match = _ABBR_LINE_RE.match(line.strip())
        if not match:
            continue
        abbr = match.group(1).strip().lower()
        meaning = _TRAILING_REF_RE.sub("", match.group(2)).strip().rstrip(".")
        # Remove secondary explanation after a comma (e.g., "cost to company, the annual fixed salary")
        primary = meaning.split(",")[0].strip()
        if abbr and primary:
            mapping[abbr] = primary.lower()
            if "&" in abbr:
                mapping[abbr.replace("&", "")] = primary.lower()
    return mapping


def parse_handbook(text: str, *, include_superseded: bool = False) -> ParsedHandbook:
    """Parse handbook Markdown into section chunks, excluding Appendix A by default.

    Keeps tables, worked examples, and exceptions inside each section intact.
    """
    sections: list[SectionChunk] = []
    superseded_ids: set[str] = set()
    abbreviations: dict[str, str] = {}

    current_chapter = ""
    current_id: str | None = None
    current_title: str | None = None
    current_superseded = False
    body_lines: list[str] = []

    def flush_section() -> None:
        if current_id is None or current_title is None:
            return
        body = "\n".join(body_lines).strip()
        if current_id == "B.1":
            abbreviations.update(_parse_abbreviations(body))
        if current_superseded:
            superseded_ids.add(current_id)
            if not include_superseded:
                return
        sections.append(
            SectionChunk(
                section_id=current_id,
                title=current_title,
                section=f"{current_id} {current_title}",
                chapter=current_chapter,
                body=body,
                is_superseded=current_superseded,
            )
        )

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r")
        chap_match = _CHAPTER_RE.match(line)
        if chap_match:
            flush_section()
            current_id = None
            current_title = None
            body_lines = []
            current_chapter = chap_match.group(1).strip()
            current_superseded = current_chapter.lower().startswith("appendix a")
            continue

        sec_match = _SECTION_RE.match(line)
        if sec_match:
            flush_section()
            current_id = sec_match.group(1).strip()
            current_title = sec_match.group(2).strip()
            current_superseded = (
                current_chapter.lower().startswith("appendix a")
                or current_id.startswith("A.")
            )
            body_lines = []
            continue

        if current_id is not None:
            body_lines.append(line)

    flush_section()
    return ParsedHandbook(
        sections=tuple(sections),
        abbreviations=abbreviations,
        superseded_ids=frozenset(superseded_ids),
    )
