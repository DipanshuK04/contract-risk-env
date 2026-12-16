"""BM25 over sections, with no third-party dependencies."""

import math
import re
from collections import Counter
from collections.abc import Sequence

from clausegym.chunking import Section

K1 = 1.5
B = 0.75


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Index:
    def __init__(self, sections: Sequence[Section]) -> None:
        self.sections = list(sections)
        self.counts = [Counter(tokens(s.text)) for s in self.sections]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self.counts:
            document_frequency.update(counts.keys())
        n = len(self.sections)
        self.idf = {
            t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in document_frequency.items()
        }

    def search(self, query: str, top: int = 3) -> list[tuple[Section, float]]:
        terms = [t for t in tokens(query) if t in self.idf]
        scored = []
        for section, counts, length in zip(self.sections, self.counts, self.lengths, strict=True):
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    norm = tf + K1 * (1 - B + B * length / self.average)
                    score += self.idf[term] * tf * (K1 + 1) / norm
            if score > 0:
                scored.append((section, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0].index))
        return scored[:top]
