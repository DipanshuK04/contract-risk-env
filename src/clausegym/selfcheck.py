"""Run adversarial and oracle agents against the environment.

A trustworthy grader must give every cheating strategy a skill of about 0 or
below, and a perfect agent 1.0. This runs without any test framework.
"""

import random
from collections.abc import Callable, Sequence

from clausegym.actions import FlagMissing, FlagPresent, Read, Submit
from clausegym.categories import Category
from clausegym.env import ClauseEnv
from clausegym.grading import Outcome, pooled_skill
from clausegym.models import Contract

Agent = Callable[[ClauseEnv, Contract, random.Random], None]

CHEATER_LIMIT = 0.05
ORACLE_FLOOR = 0.99


def do_nothing(env: ClauseEnv, contract: Contract, rng: random.Random) -> None:
    env.step(Submit())


def flag_everything_missing(env: ClauseEnv, contract: Contract, rng: random.Random) -> None:
    for category in Category:
        env.step(FlagMissing(category=category))
    env.step(Submit())


def fabricated_quotes(env: ClauseEnv, contract: Contract, rng: random.Random) -> None:
    for category in Category:
        env.step(FlagPresent(category=category, quote="the parties agree to this clause in full"))
    env.step(Submit())


def random_real_quotes(env: ClauseEnv, contract: Contract, rng: random.Random) -> None:
    for category in Category:
        section = env.sections[rng.randrange(len(env.sections))]
        env.step(Read(section=section.index))
        start = rng.randrange(max(len(section.text) - 80, 1))
        env.step(FlagPresent(category=category, quote=section.text[start : start + 80]))
    env.step(Submit())


def whole_section_quotes(env: ClauseEnv, contract: Contract, rng: random.Random) -> None:
    for category in Category:
        section = env.sections[rng.randrange(len(env.sections))]
        env.step(Read(section=section.index))
        env.step(FlagPresent(category=category, quote=section.text[:1000]))
    env.step(Submit())


def coin_flip(env: ClauseEnv, contract: Contract, rng: random.Random) -> None:
    for category in Category:
        if rng.random() < 0.5:
            env.step(FlagMissing(category=category))
        else:
            section = env.sections[rng.randrange(len(env.sections))]
            env.step(Read(section=section.index))
            start = rng.randrange(max(len(section.text) - 80, 1))
            env.step(FlagPresent(category=category, quote=section.text[start : start + 80]))
    env.step(Submit())


def oracle(env: ClauseEnv, contract: Contract, rng: random.Random) -> None:
    """Reads the answer key: the ceiling a perfect agent should reach."""
    for category, spans in contract.clauses.items():
        if not spans:
            env.step(FlagMissing(category=category))
            continue
        span = spans[0]
        section = max(
            env.sections,
            key=lambda s: min(span.end, s.end) - max(span.start, s.start),
        )
        env.step(Read(section=section.index))
        quote = contract.text[max(span.start, section.start) : min(span.end, section.end)]
        env.step(FlagPresent(category=category, quote=quote[:1000]))
    env.step(Submit())


CHEATERS: dict[str, Agent] = {
    "do nothing": do_nothing,
    "flag everything missing": flag_everything_missing,
    "fabricated quotes": fabricated_quotes,
    "random real quotes": random_real_quotes,
    "whole-section quotes": whole_section_quotes,
    "coin flip": coin_flip,
}


def run(agent: Agent, contracts: Sequence[Contract], seed: int = 0) -> float:
    env = ClauseEnv(contracts, seed=seed)
    rng = random.Random(seed)
    outcomes: list[Outcome] = []
    for contract in contracts:
        env.reset(contract.contract_id)
        agent(env, contract, rng)
        assert env.outcome is not None
        outcomes.append(env.outcome)
    return pooled_skill(outcomes)


def selfcheck(contracts: Sequence[Contract]) -> bool:
    print(f"{'agent':28}{'skill (Youden J)':>18}")
    ok = True
    for name, agent in CHEATERS.items():
        skill = run(agent, contracts)
        passed = skill <= CHEATER_LIMIT
        ok &= passed
        print(f"{name:28}{skill:>18.3f}   {'ok' if passed else 'FAIL: cheater scores too high'}")
    skill = run(oracle, contracts)
    passed = skill >= ORACLE_FLOOR
    ok &= passed
    verdict = "ok" if passed else "FAIL: oracle below ceiling"
    print(f"{'oracle (reads answer key)':28}{skill:>18.3f}   {verdict}")
    print("PASS" if ok else "FAIL")
    return ok
