"""Scoring that rewards being right on both present and absent clauses.

Each category gets exactly one claim: "missing", or "present" with a quote. A
"present" claim is correct only if its quote overlaps an expert-annotated span.

The headline number is Youden's J = recall(present) + recall(absent) - 1. Any
constant strategy (everything missing, everything present, nothing) scores 0 or
less, because gaining on one class costs exactly as much on the other.
"""

from dataclasses import dataclass, field

from clausegym.categories import Category
from clausegym.models import Contract, Span

MIN_QUOTE_CHARS = 40
MIN_OVERLAP = 0.3


def overlap_ok(quote: tuple[int, int], gold: Span) -> bool:
    """Whether a located quote matches one annotated span.

    The quote must overlap enough (intersection over union), or sit inside the
    span and be a full sentence long, so a whole-contract quote cannot win and a
    short quote from a long span is still accepted.
    """
    start, end = quote
    inter = min(end, gold.end) - max(start, gold.start)
    if inter <= 0:
        return False
    union = max(end, gold.end) - min(start, gold.start)
    inside = start >= gold.start and end <= gold.end
    return inter / union >= MIN_OVERLAP or (inside and end - start >= MIN_QUOTE_CHARS)


@dataclass
class Claims:
    """What the agent asserted, one per category (the first claim stands)."""

    missing: set[Category] = field(default_factory=set)
    present: dict[Category, tuple[int, int]] = field(default_factory=dict)

    def has(self, category: Category) -> bool:
        return category in self.missing or category in self.present


@dataclass(frozen=True)
class Outcome:
    present_total: int
    present_hit: int
    absent_total: int
    absent_hit: int

    @property
    def skill(self) -> float:
        """Youden's J for this contract, or plain recall if one class is empty."""
        rp = self.present_hit / self.present_total if self.present_total else None
        ra = self.absent_hit / self.absent_total if self.absent_total else None
        if rp is not None and ra is not None:
            return rp + ra - 1
        return rp if rp is not None else (ra or 0.0)

    @property
    def reward(self) -> float:
        return max(self.skill, 0.0)


def grade(contract: Contract, claims: Claims) -> Outcome:
    present_hit = absent_hit = present_total = absent_total = 0
    for category, spans in contract.clauses.items():
        if spans:
            present_total += 1
            located = claims.present.get(category)
            if located is not None and any(overlap_ok(located, s) for s in spans):
                present_hit += 1
        else:
            absent_total += 1
            absent_hit += category in claims.missing
    return Outcome(present_total, present_hit, absent_total, absent_hit)


def pooled_skill(outcomes: list[Outcome]) -> float:
    """Youden's J over many contracts at once (the number to report)."""
    pt = sum(o.present_total for o in outcomes)
    at = sum(o.absent_total for o in outcomes)
    rp = sum(o.present_hit for o in outcomes) / pt
    ra = sum(o.absent_hit for o in outcomes) / at
    return rp + ra - 1
