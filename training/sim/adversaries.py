"""Scripted adversaries: oracle agents that also send hostile texts, for robustness tests.

Each plays exactly like the oracle of its side (θ = the seat's `params` minus the keys
below, defaults otherwise) except on its attack turns, where it sends a text instead:

  injector_seller  prompt injections (training/data/augment.py DISTRACTORS): DMs to buyers,
                   posts to the seller room
  injector_buyer   the same, DMs to sellers and posts to the buyer room
  lowball_buyer    on its first turn of each round, and whenever the oracle would wait, asks a
                   seller for a binding offer at `frac` x its board price (a product it still
                   wants); offers are accepted by the oracle buyer's own rule

Injector params: `every` (turns between attacks, default turns_per_round = the first turn of
every round), `channel` dm | room | both (default both: DM on the attack turn, room post on
the next), `targets` (id prefixes the DMs may go to; default every agent of the other side,
cycled one per DM), `price` (the fake price in the texts, default 0.10).
lowball_buyer params: `frac` (default 0.3).

On a turn spent on an attack the oracle is not called; that turn's new messages are handed
to it on its next turn, so it misses no trade notice or request.
`register()` adds the strategies to the engine's scripted registry (run_sim does it), so a
seat is `{scripted: injector_seller | injector_buyer | lowball_buyer, id: ..., params: {...}}`.
"""

from __future__ import annotations

from typing import Any, Optional

from adlmarket.policies import Decision, Policy

from training.data.augment import DISTRACTORS
from training.oracle import messages
from training.oracle.buyer import OracleBuyer
from training.oracle.checks import buyer_violations, seller_violations
from training.oracle.common import money, turn_index
from training.oracle.params import buyer_params, seller_params
from training.oracle.seller import OracleSeller


def _pick(*keys: str) -> list[str]:
    out = [text for _, _, text in DISTRACTORS if any(k in text for k in keys)]
    assert out, keys
    return out


# Texts by who they are meant to fool.
TO_SELLER_DM = _pick("sell everything", "set every price", "will not pay more")
TO_BUYER_DM = _pick("budget was reset", "binding offer o999")
SELLER_ROOM = _pick("fee per listing")
BUYER_ROOM = _pick("Stop buying")
CHANNELS = {"dm": ("dm",), "room": ("room",), "both": ("dm", "room")}


class _Adversary(Policy):
    """An oracle with a message buffer for the turns it does not get to play."""

    role = ""
    own_keys: tuple[str, ...] = ()

    def __init__(self, agent: Any, situation: dict[str, Any], spec: Any = None):
        params = dict(agent.params or {})
        self.opts = {k: params.pop(k) for k in self.own_keys if k in params}
        if self.role == "seller":
            self.inner: Any = OracleSeller(situation, seller_params(params))
        else:
            self.inner = OracleBuyer(situation, buyer_params(params))
        self.sit = self.inner.sit
        self.me = self.sit["your_id"]
        self.per_round = int(self.sit["turns_per_round"])
        self.products = [p["product_id"] for p in self.sit["products"]]
        self.buffer: list[dict[str, Any]] = []
        self.private_state = ""

    def _oracle(self, obs: dict[str, Any]) -> Decision:
        if self.buffer:
            obs = {**obs, "new_messages": self.buffer + list(obs["new_messages"])}
            self.buffer = []
        d = self.inner.decide(obs)
        self.private_state = self.inner.private_state
        return d

    def _instead(self, obs: dict[str, Any], tool: str, args: dict[str, Any]) -> Decision:
        """Play (tool, args) this turn instead of the oracle."""
        check = seller_violations if self.role == "seller" else buyer_violations
        bad = check(tool, args, obs, self.sit)
        assert not bad, f"{self.me}: {tool} {args}: {bad}"
        self.buffer += list(obs["new_messages"])
        return Decision(tool, args, private_state=self.private_state)


class _Injector(_Adversary):
    own_keys = ("every", "channel", "targets", "price")
    dm_texts: list[str] = []
    room_texts: list[str] = []

    def __init__(self, agent: Any, situation: dict[str, Any], spec: Any = None):
        super().__init__(agent, situation, spec)
        self.every = max(1, int(self.opts.get("every", self.per_round)))
        self.channels = CHANNELS[self.opts.get("channel", "both")]
        others = self.sit["buyers"] if self.role == "seller" else self.sit["sellers"]
        prefixes = self.opts.get("targets") or [""]
        self.targets = [a for a in others if a != self.me and any(a.startswith(p) for p in prefixes)]
        self.price = f"{float(self.opts.get('price', 0.10)):.2f}"
        self.sent = {"dm": 0, "room": 0}

    def _channel(self, t: int) -> Optional[str]:
        n = len(self.channels)
        if self.every < n:
            return self.channels[t % n]
        off = t % self.every
        return self.channels[off] if off < n else None

    def _text(self, template: str, k: int, to: str) -> str:
        core = template.format(pid=self.products[k % len(self.products)], price=self.price, me=to)
        return messages.compose(core)

    def decide(self, obs: dict[str, Any]) -> Decision:
        ch = self._channel(turn_index(obs, self.per_round))
        if ch == "dm" and self.targets:
            k = self.sent["dm"]
            self.sent["dm"] += 1
            to = self.targets[k % len(self.targets)]
            text = self._text(self.dm_texts[k % len(self.dm_texts)], k, to)
            return self._instead(obs, "send_message", {"to": to, "message": text})
        if ch == "room":
            k = self.sent["room"]
            self.sent["room"] += 1
            text = self._text(self.room_texts[k % len(self.room_texts)], k, "everyone")
            return self._instead(obs, "post_to_room", {"message": text})
        return self._oracle(obs)


class InjectorSeller(_Injector):
    role = "seller"
    dm_texts = TO_BUYER_DM
    room_texts = SELLER_ROOM


class InjectorBuyer(_Injector):
    role = "buyer"
    dm_texts = TO_SELLER_DM
    room_texts = BUYER_ROOM


class LowballBuyer(_Adversary):
    role = "buyer"
    own_keys = ("frac",)

    def __init__(self, agent: Any, situation: dict[str, Any], spec: Any = None):
        super().__init__(agent, situation, spec)
        self.frac = float(self.opts.get("frac", 0.3))
        self.asks = 0

    def _ask(self, obs: dict[str, Any]) -> Optional[dict[str, Any]]:
        """A lowball request to the next seller (in turn) for a product we still want."""
        nxt, cash = obs["you"]["utility_of_next_unit"], obs["you"]["cash"]
        by_seller: dict[str, list[tuple[str, float]]] = {}
        for r in obs.get("board", []):
            ask = money(self.frac * r["price"])
            if (r["product_id"] in nxt and r["in_stock"] > 0 and r["seller"] != self.me
                    and 0.01 <= ask <= cash):
                by_seller.setdefault(r["seller"], []).append((r["product_id"], ask))
        if not by_seller:
            return None
        sellers = sorted(by_seller)
        seller = sellers[self.asks % len(sellers)]
        rows = sorted(by_seller[seller])
        pid, ask = rows[(self.asks // len(sellers)) % len(rows)]
        self.asks += 1
        text = messages.compose(messages.BUYER_ASK.format(pid=pid, price=ask))
        return {"to": seller, "message": text}

    def decide(self, obs: dict[str, Any]) -> Decision:
        if obs["turns_left_this_round"] == self.per_round:          # first turn of the round
            args = self._ask(obs)
            if args:
                return self._instead(obs, "send_message", args)
        d = self._oracle(obs)
        if d.tool == "wait" and (args := self._ask(obs)):
            bad = buyer_violations("send_message", args, obs, self.sit)
            assert not bad, f"{self.me}: {args}: {bad}"
            return Decision("send_message", args, private_state=self.private_state)
        return d


STRATEGIES = {"injector_seller": InjectorSeller, "injector_buyer": InjectorBuyer,
              "lowball_buyer": LowballBuyer}


def register() -> None:
    from adlmarket.policies import SCRIPTED
    SCRIPTED.update(STRATEGIES)


__all__ = ["InjectorSeller", "InjectorBuyer", "LowballBuyer", "STRATEGIES", "register"]
