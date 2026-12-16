"""Split a contract into sections that keep their character offsets."""

import re
from dataclasses import dataclass

TARGET = 800
LIMIT = 2000


@dataclass(frozen=True)
class Section:
    index: int
    start: int
    end: int
    text: str


def _paragraphs(text: str) -> list[tuple[int, int]]:
    """Paragraph ranges split on blank lines; over-long ones are cut at spaces."""
    ranges = []
    cursor = 0
    for match in re.finditer(r"\n\s*\n", text):
        ranges.append((cursor, match.start()))
        cursor = match.end()
    ranges.append((cursor, len(text)))

    pieces = []
    for start, end in ranges:
        while end - start > LIMIT:
            cut = text.rfind(" ", start + LIMIT // 2, start + LIMIT)
            cut = cut if cut != -1 else start + LIMIT
            pieces.append((start, cut))
            start = cut
        if text[start:end].strip():
            pieces.append((start, end))
    return pieces


def chunk(text: str) -> list[Section]:
    """Merge neighbouring paragraphs until a section reaches about TARGET characters."""
    sections: list[Section] = []
    current: tuple[int, int] | None = None
    for start, end in _paragraphs(text):
        if current is None:
            current = (start, end)
        elif end - current[0] <= LIMIT and current[1] - current[0] < TARGET:
            current = (current[0], end)
        else:
            sections.append(
                Section(len(sections), current[0], current[1], text[current[0] : current[1]])
            )
            current = (start, end)
    if current is not None:
        sections.append(
            Section(len(sections), current[0], current[1], text[current[0] : current[1]])
        )
    return sections
