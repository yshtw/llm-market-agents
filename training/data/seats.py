"""Record, at trajectory-generation time, exactly which θ and market spec each oracle seat
played with (`render_meta.json`), so examples can be rendered later with the matching persona
even if the θ files or the oracle defaults have changed since.

The recorder wraps the oracle factories (`training.oracle.STRATEGIES`, the public
registration interface) in this process only; the oracle code is not touched.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Callable

from training.data.persona import full_theta, theta_hash

META_FILE = "render_meta.json"


def situation_sha(situation: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(situation, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def role_of_situation(situation: dict[str, Any]) -> str:
    return "seller" if "your_unit_cost" in situation else "buyer"


def spec_dump(spec: Any) -> dict[str, Any] | None:
    if spec is None:
        return None
    return spec.model_dump(by_alias=True, mode="json")


class SeatRecorder:
    """Wraps factories `(agent, situation, spec) -> Policy` and records every construction."""

    def __init__(self) -> None:
        self.records: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.Lock()

    def wrap(self, name: str, factory: Callable[..., Any]) -> Callable[..., Any]:
        if getattr(factory, "_seat_recorder", None) is self:
            return factory

        def recorded(agent: Any, situation: dict[str, Any], spec: Any = None) -> Any:
            role = role_of_situation(situation)
            theta = full_theta(role, dict(agent.params or {}))
            rec = {"agent": agent.id, "role": role, "strategy": name, "owner": agent.owner,
                   "theta": theta, "theta_hash": theta_hash(theta),
                   "situation_sha": situation_sha(situation), "spec": spec_dump(spec)}
            with self._lock:
                self.records[(agent.id, rec["situation_sha"])] = rec
            return factory(agent, situation, spec)

        recorded._seat_recorder = self               # type: ignore[attr-defined]
        return recorded

    def install(self) -> None:
        """Wrap every oracle strategy in training.oracle.STRATEGIES (what register() copies into
        the engine's SCRIPTED table) and in SCRIPTED itself if already registered."""
        import training.oracle as oracle
        from adlmarket.policies import SCRIPTED
        for table in (oracle.STRATEGIES, SCRIPTED):
            for name in list(table):
                if name.startswith("oracle"):
                    table[name] = self.wrap(name, table[name])

    def write(self, out: Path) -> Path:
        path = Path(out) / META_FILE
        old = load_meta(path.parent)
        rows = {(r["agent"], r["situation_sha"]): r for r in old}
        rows.update(self.records)
        path.write_text(json.dumps({"seats": list(rows.values())}, indent=1, ensure_ascii=False),
                        encoding="utf-8")
        return path


def load_meta(root: Path) -> list[dict[str, Any]]:
    """render_meta.json of a generation folder (or of any parent up to 4 levels), else []."""
    root = Path(root)
    for p in [root, *list(root.parents)[:4]]:
        f = p / META_FILE
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))["seats"]
    return []
