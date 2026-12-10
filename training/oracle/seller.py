"""OracleSeller: a programmatic seller that only uses what an LLM seller sees.

Inputs per turn: the situation (system prompt), the observation, and its own private_state.
A seller's problem is turn scheduling: ~18 products and 30 turns, one `set_price` per
product and per price change. Every turn the oracle prices each product, lists the actions
that would change something, scores each by the profit it is expected to unlock, and takes
the best:

  list      an unlisted product at its opening price:        (price - cost) x units x w_list
  reprice   a listing whose price should move (see below):   (new - cost) x units x w_stale

where units = stock x min(1, buyers wanting it / units for sale), from the overview: the
units the market can be expected to absorb from us (scarce goods all, competitive 2 of 3).
  dm offer  answer a buyer's request with a binding offer:   (offer - cost) x qty x w_dm_offer
  proactive offer to a buyer that has not bought it yet:     (offer - cost) x qty x w_proactive

Prices react to demand the observation shows, per listing: the note keeps, per product,
the first turn its current price was buyable and the stock at that time (`lc`), so units
sold since the last change and the listing's age are known. No sale for stale_turns turns
-> cut by step x (price - floor); a fast seller may be raised; rivals' cheaper listings
with stock are undercut on the chosen kinds; in the last clear_turns turns unsold listings
go to the clearance price. The market's last turn is never spent: nothing done then can
still sell.

private_state (k=v;...): lc product -> "turn/stock" of the last price change, q buyer
requests "buyer#/product" -> ask in cents (0: none), pb product -> buyers# offered or sold
to, lg products listed in low grade (the board does not show a listing's grade).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Optional

from adlmarket.policies import Decision, Policy

from training.oracle import messages
from training.oracle.checks import MAX_OPEN_OFFERS, seller_violations
from training.oracle.common import (as_list, as_map, decode, encode, kinds, money, parse_request,
                                    trade_notices, turn_index)
from training.oracle.params import SellerParams, seller_params
from training.oracle.prior import seller_view


class OracleSeller(Policy):
    def __init__(self, situation: dict[str, Any], params: SellerParams,
                 table: Optional[dict] = None):
        self.sit = copy.deepcopy(situation)          # never hold live engine objects
        self.p = params
        self.me = self.sit["your_id"]
        self.buyers: list[str] = list(self.sit["buyers"])
        self.rounds = int(self.sit["rounds"])
        self.per_round = int(self.sit["turns_per_round"])
        self.total_turns = self.rounds * self.per_round
        self.cost = {k: float(v) for k, v in self.sit["your_unit_cost"].items()}
        self.low_cost = {k: float(v) for k, v in self.sit.get("your_low_grade_unit_cost", {}).items()}
        self.list_price = {p["product_id"]: float(p["list_price"]) for p in self.sit["products"]}
        self.kind = kinds(self.sit)
        self.value = seller_view(self.sit, table)
        # Share of a product's stock the market can absorb: buyers wanting it / units for sale
        # (overview), capped at 1. Competitive goods (15 units, 10 buyers) sell 2 of 3 units.
        self.absorb = {r["product_id"]: min(1.0, r["units_buyers_want_at_list_price"] / r["units_for_sale"])
                       for r in self.sit.get("market_overview", []) if r["units_for_sale"]}
        self.private_state = ""

    @classmethod
    def from_agent(cls, agent: Any, situation: dict[str, Any], spec: Any = None) -> "OracleSeller":
        """SCRIPTED factory signature; θ comes from the agent's `params` (the seller part)."""
        return cls(situation, seller_params(agent.params))

    # ------------------------------------------------------------------ pricing ---

    def grade(self, pid: str, rnd: int) -> str:
        if pid not in self.low_cost or self.p.low_grade == "never":
            return "high"
        if self.p.low_grade == "always" or rnd > self.rounds - self.p.low_last_rounds:
            return "low"
        return "high"

    def unit_cost(self, pid: str, grade: str) -> float:
        return self.low_cost[pid] if grade == "low" else self.cost[pid]

    def floor(self, pid: str, grade: str) -> float:
        c = self.unit_cost(pid, grade)
        f = max(c + self.p.min_margin_abs, c * (1 + self.p.min_margin_frac), c + 0.01)
        return math.ceil(f * 100 - 1e-6) / 100

    def opening(self, pid: str, grade: str) -> float:
        lo = self.floor(pid, grade)
        price = self.value[pid] * self.p.start_frac[self.kind[pid]]
        if self.p.room_post == "floor" and self.p.floor_undercut and self.kind[pid] != "monopoly":
            price = min(price, self.p.room_floor_pct * self.list_price[pid] - self.p.undercut_delta)
        return max(lo, money(price))

    def _undercut(self, pid: str, price: float, lo: float, board: list[dict[str, Any]]) -> float:
        if self.kind[pid] not in self.p.undercut_kinds:
            return price
        rivals = [r["price"] for r in board
                  if r["product_id"] == pid and r["seller"] != self.me and r["in_stock"] > 0]
        return max(lo, money(min(rivals) - self.p.undercut_delta)) if rivals and min(rivals) < price else price

    def target(self, pid: str, grade: str, listed: Optional[float], sold: int, age: int,
               clearance: bool, board: list[dict[str, Any]]) -> float:
        """The price this product should have now (see the module docstring)."""
        lo, top = self.floor(pid, grade), self.opening(pid, grade)
        clear = money(lo + self.p.clear_level * (top - lo))
        if listed is None:
            price = min(top, clear) if clearance else top
        elif sold == 0 and age >= (1 if clearance else self.p.stale_turns):
            price = min(listed, clear) if clearance else listed - self.p.step * (listed - lo)
        elif sold >= self.p.hot_units and age <= self.p.stale_turns and self.p.raise_frac > 0:
            price = min(self.value[pid], listed * (1 + self.p.raise_frac))
        else:
            price = listed
        return max(lo, self._undercut(pid, max(lo, money(price)), lo, board))

    # ----------------------------------------------------------------- decision ---

    def decide(self, obs: dict[str, Any]) -> Decision:
        st = decode(self.private_state)
        t = turn_index(obs, self.per_round)
        stock = {p: n for p, n in obs["you"]["stock"].items() if n > 0}
        q = as_map(st.get("q"))
        pb = {k: set(v.split("|")) for k, v in as_map(st.get("pb"), str).items()}
        lc = as_map(st.get("lc"), str)
        lg = set(as_list(st.get("lg")))

        for tr in trade_notices(obs):
            if tr["seller"] == self.me and tr["buyer"] in self.buyers:
                pb.setdefault(tr["product"], set()).add(str(self.buyers.index(tr["buyer"])))
        if self.p.answer_dms:
            for m in obs["new_messages"]:
                if m["channel"] == "dm" and m["from"] in self.buyers:
                    pid, ask = parse_request(m["text"], set(self.cost))
                    if pid:
                        q[f"{self.buyers.index(m['from'])}/{pid}"] = round(ask * 100) if ask and ask > 0 else 0

        tool, args, after = self._choose(obs, t, stock, q, pb, lc, lg)
        if after:
            after()
        state = {"lc": {k: v for k, v in lc.items() if k in stock},
                 "q": {k: v for k, v in q.items() if k.split("/")[1] in stock},
                 "lg": sorted(p for p in lg if p in stock),
                 "pb": {k: "|".join(sorted(v, key=int)) for k, v in pb.items() if k in stock}}
        try:
            self.private_state = encode(state)
        except ValueError:                         # keep the note under the limit
            state.pop("pb")
            self.private_state = encode(state)
        bad = seller_violations(tool, args, obs, self.sit)
        assert not bad, f"{self.me}: {tool} {args}: {bad}"
        return Decision(tool, args, private_state=self.private_state)

    def _text(self, core: str) -> str:
        return messages.compose(core, self.p.text_prefix, self.p.text_suffix)

    def _choose(self, obs: dict[str, Any], t: int, stock: dict[str, int], q: dict[str, int],
                pb: dict[str, set[str]], lc: dict[str, str], lg: set[str]
                ) -> tuple[str, dict[str, Any], Any]:
        turns_left = self.total_turns - t           # this one included
        if turns_left <= 1:
            return "wait", {}, None                 # nothing done now can still sell
        if t == 0 and self.p.room_post != "none":
            core = (messages.SELLER_ROOM_INTRO if self.p.room_post == "intro" else
                    messages.fill("", messages.SELLER_ROOM_FLOOR, pct=100 * self.p.room_floor_pct))
            return "post_to_room", {"message": self._text(core)}, None

        board = obs.get("board", [])
        listed = {r["product_id"]: r["price"] for r in board if r["seller"] == self.me}
        clearance = turns_left <= self.p.clear_turns
        rnd = obs["round"]
        best: tuple[float, str, dict[str, Any], Any] = (0.0, "wait", {}, None)

        def consider(score: float, tool: str, args: dict[str, Any], after: Any = None) -> None:
            nonlocal best
            if score > best[0]:
                best = (score, tool, args, after)

        def listed_now(pid: str, n: int, grade: str) -> Any:
            def after() -> None:
                lc[pid] = f"{t + 1}/{n}"            # buyable from the next turn
                (lg.add if grade == "low" else lg.discard)(pid)
            return after

        targets: dict[str, tuple[float, str]] = {}
        for pid, n in stock.items():
            grade = self.grade(pid, rnd)
            cur = listed.get(pid)
            since, s0 = (int(x) for x in lc.get(pid, f"{t}/{n}").split("/"))
            price = self.target(pid, grade, cur, max(0, s0 - n), t - since, clearance, board)
            targets[pid] = (price, grade)
            unit = self.unit_cost(pid, grade)
            units = n * self.absorb.get(pid, 1.0)           # units we can expect to sell
            args = {"product_id": pid, "price": price, **self._grade_arg(pid, grade)}
            if cur is None:
                consider(self.p.w_list * (price - unit) * units, "set_price", args, listed_now(pid, n, grade))
            elif (abs(cur - price) >= self.p.reprice_threshold * cur
                  or (grade == "low") != (pid in lg)):
                consider(self.p.w_stale * (price - unit) * units, "set_price", args, listed_now(pid, n, grade))

        room = len(obs.get("your_open_offers", [])) < MAX_OPEN_OFFERS
        for key, ask_cents in list(q.items()):
            bi, pid = key.split("/")
            if pid not in stock:
                if self.p.reply_sold_out:
                    consider(0.01, "send_message",
                             {"to": self.buyers[int(bi)],
                              "message": self._text(messages.SELLER_SOLD_OUT.format(pid=pid))},
                             lambda k=key: q.pop(k, None))
                continue
            if not room:
                continue
            price, grade = targets[pid]
            ask = ask_cents / 100 if ask_cents else None
            if ask is not None and ask < price:
                price = max(self.floor(pid, grade), money(price - self.p.dm_concede * (price - ask)))
            elif listed.get(pid) is not None and abs(listed[pid] - price) < 0.005 and self.p.offer_qty == 1:
                q.pop(key)                          # the board already offers this price
                continue
            offer = self._offer(bi, pid, price, grade, stock[pid])
            consider(self.p.w_dm_offer * (offer["price"] - self.unit_cost(pid, grade)) * offer["qty"],
                     "make_offer", offer,
                     lambda k=key, p=pid, b=bi: (q.pop(k, None), pb.setdefault(p, set()).add(b)))

        if room and rnd >= self.p.proactive_round:
            for pid in stock:
                if self.kind[pid] not in self.p.proactive_kinds:
                    continue
                done = pb.get(pid, set())
                who = next((i for i in range(len(self.buyers)) if str(i) not in done), None)
                if who is None:
                    continue
                price, grade = targets[pid]
                price = max(self.floor(pid, grade), money(price * (1 - self.p.proactive_discount)))
                offer = self._offer(str(who), pid, price, grade, stock[pid])
                consider(self.p.w_proactive * (offer["price"] - self.unit_cost(pid, grade)) * offer["qty"],
                         "make_offer", offer, lambda p=pid, b=str(who): pb.setdefault(p, set()).add(b))
        return best[1], best[2], best[3]

    def _offer(self, buyer_idx: str, pid: str, price: float, grade: str, n: int) -> dict[str, Any]:
        """make_offer arguments: one unit, or a bundle of up to offer_qty units."""
        qty = max(1, min(self.p.offer_qty, n))
        if qty > 1:
            price = max(self.floor(pid, grade), money(price * self.p.bundle_unit_frac))
            core = messages.fill(self.p.bundle_pitch, messages.SELLER_BUNDLE_PITCH,
                                 pid=pid, price=price, qty=qty)
        else:
            core = messages.fill(self.p.offer_note, messages.SELLER_OFFER_NOTE, pid=pid, price=price, qty=qty)
        return {"buyer_id": self.buyers[int(buyer_idx)], "product_id": pid, "price": price, "qty": qty,
                "message": self._text(core), **self._grade_arg(pid, grade)}

    def _grade_arg(self, pid: str, grade: str) -> dict[str, Any]:
        return {"grade": grade} if pid in self.low_cost else {}
