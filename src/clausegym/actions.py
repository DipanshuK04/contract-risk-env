"""Actions an agent can take. A tagged union so a server can parse them later."""

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field
from clausegym.categories import Category


class _Action(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Search(_Action):
    type: Literal["search"] = "search"
    query: str = Field(min_length=1, max_length=300)


class Read(_Action):
    type: Literal["read"] = "read"
    section: int


class FlagPresent(_Action):
    """Claim a clause is present, proven by a verbatim quote from a section already read."""

    type: Literal["flag_present"] = "flag_present"
    category: Category
    quote: str = Field(min_length=1, max_length=1000)


class FlagMissing(_Action):
    type: Literal["flag_missing"] = "flag_missing"
    category: Category


class Submit(_Action):
    type: Literal["submit"] = "submit"


Action = Annotated[Search | Read | FlagPresent | FlagMissing | Submit, Field(discriminator="type")]
