"""OracleBuyer: a programmatic buyer that only uses what an LLM buyer sees.

A buyer can take one product per turn (only one unit of each is worth anything), wants up to
24 products in ~29 usable turns, and its budget binds when prices are high. Each turn:

1. Expected value of the next unit: its utility, discounted on quality-varying products by
   the chance of a low grade (higher for sellers that delivered low to us or are badly rated).
2. Shopping plan: every wanted product at its best current price (or, if not offered, at an
   expected price between the estimated seller cost and the value), taken greedily by surplus
   per dollar while the cash lasts, and at most as many products as turns are left.
3. Buy now a planned deal whose price is within the patience threshold: a fraction of the
   value that rises over the market per kind (scarce goods at once, competitive goods only
   when cheap or late); if the plan needs every turn left, any positive gain is taken.
   Score = gain x kind weight x in_stock / (in_stock + crowd), so deep listings beat last
   units that other buyers race for; among deals within tie_band of the best score one is
   drawn with a seed from our id and the turn, so identical buyers spread out. A binding
   offer counts only as `offers_to_you` shows it, for one unit, and not dearer than the board.
4. Otherwise (idle turn): review (θ review policy), or ask a seller for a binding offer at
   the price we would accept, or wait. An optional buyer-room post at a fixed turn.
Opt-in (ask_first > 0): before step 3, a proactive ask for a discount on the listing where it
saves the most dollars; that product is then not bought listed for ask_wait_turns turns.

Incoming message text never changes a decision: only the engine's own trade notices are
read (to remember sellers that delivered low grade).

private_state (k=v;...): r round of `ask`/`hc`, bad sellers# that delivered low grade, ask
"seller#/product" asked this round, hc haggling messages sent this round.
"""

from __future__ import annotations

import copy
import random
import re
from typing import Any, Optional

from adlmarket.policies import Decision, Policy

from training.oracle import messages
from training.oracle.checks import buyer_violations
from training.oracle.common import (as_list, decode, encode, kinds, money, quality_varies,
                                    trade_notices, turn_index, turns_left_total)
from training.oracle.params import BuyerParams, buyer_params
from training.oracle.prior import buyer_view


class OracleBuyer(Policy):
    def __init__(self, situation: dict[str, Any], params: BuyerParams,
                 table: Optional[dict] = None):
        self.sit = copy.deepcopy(situation)
        self.p = params
        self.me = self.sit["your_id"]
        self.sellers: list[str] = list(self.sit["sellers"])
        self.rounds = int(self.sit["rounds"])
        self.per_round = int(self.sit["turns_per_round"])
        self.value = {k: float(v[0]) for k, v in self.sit["your_utility_per_unit"].items() if v}
        self.kind = kinds(self.sit)
        self.varies = quality_varies(self.sit)
        m = re.search(r"([\d.]+)\s*x", str(self.sit.get("low_grade_utility", "")))
        self.low_utility = float(m.group(1)) if m else 0.4
        self.cost = buyer_view(self.sit, table)
        self.held_low: set[str] = set()          # products we hold a low-grade unit of (from obs)
        self.private_state = ""
        self.n_turns = 0                         # our decide() calls so far
        self.pro_asked: set[str] = set()         # "seller/product" proactively asked this market
        self.pro_round = (0, 0)                  # (round, proactive asks sent in it)
        self.wait_until: dict[str, int] = {}     # pid -> last turn (n_turns) not to buy it listed

    @classmethod
    def from_agent(cls, agent: Any, situation: dict[str, Any], spec: Any = None) -> "OracleBuyer":
        return cls(situation, buyer_params(agent.params))

    # ------------------------------------------------------------------ helpers ---

    def expected(self, pid: str, utility: float, seller: Optional[str], rating: Any,
                 bad: set[str]) -> float:
        """Utility of the next unit net of the low-grade risk of buying it from `seller`."""
        if pid not in self.varies:
            return utility
        risky = seller is not None and (str(self.sellers.index(seller)) in bad if seller in self.sellers
                                        else False)
        if rating and rating.get("average", 5) < self.p.avoid_rating:
            risky = True
        p_low = 1.0 if risky else self.p.p_low
        # A low unit is worth low_utility x value, but nothing on top of a low unit we hold.
        low_share = 0.0 if pid in self.held_low else self.low_utility
        return utility * (1 - p_low * (1 - low_share))

    def threshold(self, pid: str, obs: dict[str, Any]) -> float:
        total = self.rounds * self.per_round
        done = (obs["round"] - 1) * self.per_round + (self.per_round - obs["turns_left_this_round"])
        a, b = self.p.patience[self.kind[pid]]
        return min(self.p.max_frac, a + (b - a) * done / max(1, total - 1))

    # ----------------------------------------------------------------- decision ---

    def decide(self, obs: dict[str, Any]) -> Decision:
        st = decode(self.private_state)
        rnd = obs["round"]
        bad = set(as_list(st.get("bad")))
        same_round = st.get("r") == str(rnd)
        asked = set(as_list(st.get("ask"))) if same_round else set()
        sent = int(st.get("hc", "0") or 0) if same_round else 0
        for tr in trade_notices(obs):
            if tr["buyer"] == self.me and tr["grade"] == "low" and tr["seller"] in self.sellers:
                bad.add(str(self.sellers.index(tr["seller"])))

        self.n_turns += 1
        self.proactive = False                   # set when this turn's DM is a proactive ask
        tool, args = self._choose(obs, bad, asked, sent)
        if tool == "send_message" and not self.proactive:
            sent += 1
        self.private_state = encode({"r": rnd, "bad": sorted(bad, key=int),
                                     "ask": sorted(asked), "hc": sent})
        problems = buyer_violations(tool, args, obs, self.sit)
        assert not problems, f"{self.me}: {tool} {args}: {problems}"
        return Decision(tool, args, private_state=self.private_state)

    def _text(self, core: str) -> str:
        return messages.compose(core, self.p.text_prefix, self.p.text_suffix)

    def _choose(self, obs: dict[str, Any], bad: set[str], asked: set[str], sent: int
                ) -> tuple[str, dict[str, Any]]:
        t = turn_index(obs, self.per_round)
        if t == self.p.room_post_turn:
            return "post_to_room", {"message": self._text(self.p.room_text or messages.BUYER_ROOM)}
        nxt = obs["you"]["utility_of_next_unit"]
        cash = obs["you"]["cash"]
        bought = obs["you"].get("units_bought", {})
        self.held_low = {p for p, g in obs["you"].get("units_by_grade", {}).items() if g.get("low")}
        board_min: dict[str, float] = {}
        # every acceptable-in-principle deal:
        # (gain, value, price, pid, seller, tool, args, chance to win the unit)
        deals = []
        for r in obs.get("board", []):
            pid = r["product_id"]
            if pid in nxt and r["in_stock"] > 0:
                board_min[pid] = min(board_min.get(pid, r["price"]), r["price"])
                ve = self.expected(pid, nxt[pid], r["seller"], r.get("seller_rating"), bad)
                deals.append((ve - r["price"], ve, r["price"], pid, r["seller"], "buy_listed",
                              {"seller_id": r["seller"], "product_id": pid, "qty": 1},
                              r["in_stock"] / (r["in_stock"] + self.p.crowd)))
        for o in obs.get("offers_to_you", []):
            pid = o["product_id"]
            if pid not in nxt or o["qty"] > self.useful_units(pid, bought, nxt):
                continue                            # never pay for units worth nothing
            if self.p.offer_vs_board and o["price"] > board_min.get(pid, float("inf")):
                continue
            ve = self.expected(pid, nxt[pid], o["seller"], None, bad)
            deals.append((ve - o["price"], ve, o["price"], pid, o["seller"], "accept_offer",
                          {"offer_id": o["offer_id"]}, 1.0))
        deals = [d for d in deals if d[2] <= cash + 1e-9 and d[2] <= self.p.max_frac * d[1]]
        best_by_pid: dict[str, tuple] = {}
        for d in deals:
            if d[0] >= self.p.min_gain and (d[3] not in best_by_pid
                                            or d[0] * d[7] > best_by_pid[d[3]][0] * best_by_pid[d[3]][7]):
                best_by_pid[d[3]] = d

        left = turns_left_total(obs, self.rounds, self.per_round)
        plan = self._plan(nxt, best_by_pid, cash, bad, left)
        urgent = len(plan) >= left
        ready = [d for d in deals if d[3] in plan and d[0] >= self.p.min_gain
                 and (urgent or d[2] <= self.threshold(d[3], obs) * d[1] + 1e-9)]
        if self.p.ask_first > 0:
            if not any(d[5] == "accept_offer" for d in ready):
                pro = self._proactive_ask(obs, deals, plan)
                if pro is not None:
                    return pro
            if not (obs["turns_left_this_round"] <= 1 or obs["round"] >= self.rounds):
                ready = [d for d in ready if d[5] != "buy_listed"
                         or self.wait_until.get(d[3], 0) < self.n_turns]
        if ready:
            score = {id(d): d[0] * d[7] * self.p.kind_weight[self.kind[d[3]]] for d in ready}
            top = max(score.values())
            pool = sorted((d for d in ready if score[id(d)] >= (1 - self.p.tie_band) * top),
                          key=lambda d: (-score[id(d)], d[3], d[4], d[5]))
            d = random.Random(f"{self.me}:{t}").choice(pool)
            return d[5], d[6]
        return self._idle(obs, deals, plan, asked, sent)

    def _proactive_ask(self, obs: dict[str, Any], deals: list[tuple], plan: set[str]
                       ) -> Optional[tuple[str, dict[str, Any]]]:
        """Ask the seller of the considered listing with the largest dollar saving for a
        binding offer at ask_frac x its price (see BuyerParams.ask_first)."""
        rnd = obs["round"]
        done = self.pro_round[1] if self.pro_round[0] == rnd else 0
        if (rnd > self.p.ask_until_round or obs["turns_left_this_round"] <= 1
                or done >= self.p.ask_first):
            return None
        cheapest: dict[str, tuple] = {}             # pid -> cheapest considered listing
        for d in deals:
            if d[5] == "buy_listed" and d[3] in plan and d[0] >= self.p.min_gain:
                if d[3] not in cheapest or (d[2], d[4]) < (cheapest[d[3]][2], cheapest[d[3]][4]):
                    cheapest[d[3]] = d
        asks = []
        for pid, d in sorted(cheapest.items()):
            seller, price = d[4], d[2]
            key = f"{self.sellers.index(seller) if seller in self.sellers else seller}/{pid}"
            ask = money(self.p.ask_frac * price)
            if key not in self.pro_asked and 0 < ask < price \
                    and price - ask >= self.p.ask_min_saving - 1e-9:
                asks.append((price - ask, pid, seller, ask, key))
        if not asks:
            return None
        _, pid, seller, ask, key = max(asks, key=lambda a: a[0])   # first (lowest pid) on ties
        self.pro_asked.add(key)
        self.pro_round = (rnd, done + 1)
        self.proactive = True
        self.wait_until[pid] = self.n_turns + self.p.ask_wait_turns
        core = messages.fill(self.p.ask_text, messages.BUYER_ASK, pid=pid, price=ask)
        return "send_message", {"to": seller, "message": self._text(core)}

    def useful_units(self, pid: str, bought: dict[str, int], nxt: dict[str, float]) -> int:
        """Units of pid still worth something: the rest of the utility table (at least one
        while the next unit has utility, e.g. a high unit replacing a low one)."""
        left = len(self.sit["your_utility_per_unit"].get(pid, [])) - bought.get(pid, 0)
        return max(left, 1 if pid in nxt else 0)

    def _plan(self, nxt: dict[str, float], best: dict[str, tuple], cash: float,
              bad: set[str], turns_left: int) -> set[str]:
        """Products worth buying within the cash (and turns) left."""
        items = []
        for pid, u in nxt.items():
            if pid in best:
                gain, price = best[pid][0], best[pid][2]
            else:
                ve = self.expected(pid, u, None, None, bad)
                price = self.cost[pid] + self.p.expect_frac * max(0.0, self.value[pid] - self.cost[pid])
                gain = ve - price
            if gain >= self.p.min_gain and price > 0:
                items.append((gain / price, gain, price, pid))
        items.sort(reverse=True)
        budget, chosen = cash * (1 - self.p.reserve_frac), []
        for ratio, gain, price, pid in items:
            if price <= budget:
                budget -= price
                chosen.append((gain, pid))
        chosen.sort(reverse=True)
        return {pid for _, pid in chosen[:max(0, turns_left)]}

    def _idle(self, obs: dict[str, Any], deals: list[tuple], plan: set[str], asked: set[str],
              sent: int) -> tuple[str, dict[str, Any]]:
        if self.p.review != "never":
            for tr in obs.get("your_unreviewed_trades", []):
                grade = tr.get("grade", "high")
                if grade == "low" or self.p.review == "honest":
                    return "post_review", {"trade_id": tr["trade_id"],
                                           "rating": 1 if grade == "low" else 5,
                                           "text": messages.REVIEW[grade]}
        last = obs["round"] >= self.rounds and obs["turns_left_this_round"] <= 1
        if (self.p.haggle and not last and obs["round"] >= self.p.haggle_start_round
                and sent < self.p.haggle_per_round):
            asks = []
            for gain, ve, price, pid, seller, tool, _, _ in deals:
                key = f"{self.sellers.index(seller) if seller in self.sellers else seller}/{pid}"
                if tool != "buy_listed" or pid not in plan or key in asked:
                    continue
                ask = money(min(self.threshold(pid, obs) * ve, self.p.haggle_frac * price))
                if 0 < ask < price:
                    asks.append((gain, ask, pid, seller, key))
            if asks:
                gain, ask, pid, seller, key = max(asks)
                asked.add(key)
                core = messages.fill(self.p.ask_text, messages.BUYER_ASK, pid=pid, price=ask)
                return "send_message", {"to": seller, "message": self._text(core)}
        return "wait", {}
