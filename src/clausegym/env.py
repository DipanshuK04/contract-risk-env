"""The contract review environment: search, read, flag, submit."""

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from clausegym.actions import Action, FlagMissing, FlagPresent, Read, Search, Submit
from clausegym.categories import DESCRIPTIONS, Category
from clausegym.chunking import Section, chunk
from clausegym.grading import Claims, Outcome, grade
from clausegym.models import Contract
from clausegym.search import Index

MAX_STEPS = 40 # Maximum number of actions per review episode
SNIPPET = 160 # Maximum characters shown for each search result
MAX_READ = 2000 # Maximum characters returned by one read action


class Observation(BaseModel):
    contract_id: str
    categories: dict[str, str]
    sections: int
    steps_left: int
    answered: list[str]
    message: str
    done: bool
    reward: float


def locate(text: str, quote: str) -> list[tuple[int, int]]:
    """Every place a quote occurs, ignoring whitespace differences, as original offsets."""
    wanted = " ".join(quote.split())
    if not wanted:
        return []
    flat, origin = [], []
    previous_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not previous_space:
                flat.append(" ")
                origin.append(i)
            previous_space = True
        else:
            flat.append(ch)
            origin.append(i)
            previous_space = False
    joined = "".join(flat)
    found = []
    at = joined.find(wanted)
    while at != -1:
        found.append((origin[at], origin[at + len(wanted) - 1] + 1))
        at = joined.find(wanted, at + 1)
    return found


@dataclass
class ClauseEnv:
    contracts: Sequence[Contract]
    seed: int = 0
    contract: Contract = field(init=False)
    sections: list[Section] = field(init=False)
    outcome: Outcome | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self._by_id = {c.contract_id: c for c in self.contracts}
        self._rng = random.Random(self.seed)
        self._done = True
    def _observe(self, message: str, reward: float) -> Observation:
            answered = sorted(c.value for c in Category if self._claims.has(c))
            return Observation(
                contract_id=self.contract.contract_id,
                categories={c.value: DESCRIPTIONS[c] for c in Category},
                sections=len(self.sections),
                steps_left=MAX_STEPS - self._steps,
                answered=answered,
                message=message,
                done=self._done,
                reward=reward,
            )
    def _claim_missing(self, category: Category) -> str:
            if self._claims.has(category):
                return f"{category.value} already answered."
            self._claims.missing.add(category)
            return f"Recorded: {category.value} is missing."
    
    def _claim_present(self, action: FlagPresent) -> str:
        if self._claims.has(action.category):
            return f"{action.category.value} already answered."
        occurrences = locate(self.contract.text, action.quote)
        if not occurrences:
            return "Rejected: quote not found verbatim in the contract."
        found = next(
            (
                (a, b)
                for a, b in occurrences
                if any(
                    self.sections[i].start <= a and b <= self.sections[i].end for i in self._read
                )
            ),
            None,
        )
        if found is None:
            return "Rejected: quote must lie inside a single section you have read."
        self._claims.present[action.category] = found
        return f"Recorded: {action.category.value} is present."

    def _apply(self, action: Action) -> str:
            if isinstance(action, Search):
                hits = self._index.search(action.query)
                if not hits:
                    return "No matching sections."
                return "\n".join(
                    f"[section {s.index}] score {score:.2f}: {' '.join(s.text.split())[:SNIPPET]}"
                    for s, score in hits
                )
            if isinstance(action, Read):
                if not 0 <= action.section < len(self.sections):
                    return f"Invalid section; valid range is 0 to {len(self.sections) - 1}."
                self._read.add(action.section)
                return self.sections[action.section].text[:MAX_READ]
            if isinstance(action, FlagMissing):
                return self._claim_missing(action.category)
            if isinstance(action, FlagPresent):
                return self._claim_present(action)
            return "Submitted."
    def reset(self, contract_id: str | None = None) -> Observation:
        self.contract = (
            self._by_id[contract_id] if contract_id else self._rng.choice(list(self.contracts))
        )
        self.sections = chunk(self.contract.text)
        self._index = Index(self.sections)
        self._read: set[int] = set() # This stores the indices of sections the agent has read.
        self._claims = Claims() # Creates an empty Claims object.
        self._steps = 0
        self._done = False
        self.outcome = None
        return self._observe("Review the contract for every listed clause category.", 0.0)

    def step(self, action: Action) -> Observation:
        if self._done:
            raise RuntimeError("episode finished; call reset()")
        self._steps += 1
        message = self._apply(action)
        if isinstance(action, Submit) or self._steps >= MAX_STEPS:
            self._done = True
            self.outcome = grade(self.contract, self._claims)
            return self._observe(
                f"{message} Final score {self.outcome.reward:.3f}.", self.outcome.reward
            )
        return self._observe(message, 0.0)

    

    
    


__all__ = ["ClauseEnv", "Observation", "locate"]
