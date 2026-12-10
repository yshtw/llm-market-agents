"""Programmatic expert agents ("oracles") for the market game.

`register()` adds them to the engine's scripted-policy registry, so an agent spec with
`controller: scripted, strategy: oracle_seller | oracle_buyer, params: <θ part>` is seated,
played, logged and scored by the unmodified engine.
"""

from __future__ import annotations

from training.oracle.buyer import OracleBuyer
from training.oracle.seller import OracleSeller

STRATEGIES = {"oracle_seller": OracleSeller.from_agent, "oracle_buyer": OracleBuyer.from_agent}


def register() -> None:
    from adlmarket.policies import SCRIPTED
    SCRIPTED.update(STRATEGIES)


__all__ = ["OracleBuyer", "OracleSeller", "register", "STRATEGIES"]
