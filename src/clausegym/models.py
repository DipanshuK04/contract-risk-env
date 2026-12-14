"""Typed records for contracts and their expert annotations."""

from pydantic import BaseModel, ConfigDict, model_validator

from clausegym.categories import Category


class Span(BaseModel):
    """A character range [start, end) in the contract text."""

    model_config = ConfigDict(frozen=True)

    start: int
    end: int
    text: str

    @model_validator(mode="after")
    def _check_bounds(self) -> "Span":
        if self.start < 0 or self.end - self.start != len(self.text):
            raise ValueError(f"span [{self.start}, {self.end}) does not match its text")
        return self


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True)

    contract_id: str
    text: str
    clauses: dict[Category, tuple[Span, ...]]
    """Every scored category is a key; an empty tuple means the clause is absent."""

    @model_validator(mode="after")
    def _check_spans(self) -> "Contract":
        for spans in self.clauses.values():
            for span in spans:
                if self.text[span.start : span.end] != span.text:
                    raise ValueError(f"{self.contract_id}: annotation offset mismatch")
        return self

    @property
    def missing(self) -> frozenset[Category]:
        return frozenset(c for c, spans in self.clauses.items() if not spans)
