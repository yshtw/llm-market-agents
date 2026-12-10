"""Fitted stand-ins (training/sim/standins.py) and their wiring into run_sim."""

from __future__ import annotations

import random
from types import SimpleNamespace

from training.sim import run_sim
from training.sim.standins import RefBuyer, RefSeller, load_profiles

ROOT = run_sim.ROOT
CALIB = ROOT / "training/configs/calib_p1_mock.yaml"

BUYER = {"p_wait": 0.0, "p_novalue": 0.0, "rank_dist": [0.4, 0.3, 0.2, 0.1],
         "ratio_bins": [0.0, 0.5, 0.8, 1.0001], "accept": [1.0, 1.0, 0.5]}
SELLER = {"p_wait": 0.0, "p_new": 0.6, "p_same": 0.5, "p_cut": 0.4, "p_up": 0.1,
          "cut_q": [0.01, 0.05, 0.3], "up_q": [0.01, 0.05], "markup_q": [0.8, 1.5, 2.5],
          "p_below_cost": 0.0, "p_low": 0.5, "order_dist": [1.0, 0.0, 0.0, 0.0, 0.0]}


def _agent(aid, prof):
    return SimpleNamespace(id=aid, params={"profile": prof})


def test_ref_buyer_cheapest_and_within_value():
    rng = random.Random(0)
    b = RefBuyer(_agent("ta_buyer_p1", BUYER), {"your_id": "ta_buyer_p1"}, None)
    for _ in range(300):
        pids = [f"P{i:02d}" for i in range(6)]
        nxt = {p: round(rng.uniform(1, 20), 2) for p in pids}
        board = [{"seller": f"s{k}", "product_id": rng.choice(pids), "price": round(rng.uniform(0.5, 25), 2),
                  "in_stock": rng.randint(0, 3)} for k in range(12)]
        obs = {"round": 1, "board": board, "offers_to_you": [],
               "you": {"cash": rng.uniform(5, 50), "utility_of_next_unit": nxt}}
        d = b.decide(obs)
        if d.tool == "wait":
            continue
        assert d.tool == "buy_listed" and d.args["qty"] == 1
        pid = d.args["product_id"]
        lst = [l for l in board if l["product_id"] == pid and l["in_stock"] > 0]
        chosen = next(l for l in lst if l["seller"] == d.args["seller_id"])
        assert chosen["price"] == min(l["price"] for l in lst)
        assert chosen["price"] <= nxt[pid] and chosen["price"] <= obs["you"]["cash"]


def test_ref_seller_stock_and_order():
    stock = {"P01": 2, "P02": 0, "P03": 1, "P05": 3, "P07": 0, "P09": 2}
    cost = {p: 2.0 for p in stock}
    sit = {"your_id": "ta_seller_p1", "your_unit_cost": cost, "your_stock": stock,
           "your_low_grade_unit_cost": {"P05": 1.0}}
    s = RefSeller(_agent("ta_seller_p1", SELLER), sit, None)
    board, first = [], []
    for _ in range(30):
        d = s.decide({"round": 1, "board": board, "you": {"stock": stock}})
        if d.tool == "wait":
            continue
        pid, price = d.args["product_id"], d.args["price"]
        assert stock[pid] > 0
        assert price >= (1.0 if d.args.get("grade") == "low" else 2.0)
        assert d.args.get("grade") in (None, "low") and (d.args.get("grade") != "low" or pid == "P05")
        board = [l for l in board if l["product_id"] != pid]
        board.append({"seller": "ta_seller_p1", "product_id": pid, "price": price, "in_stock": stock[pid]})
        if pid not in first:
            first.append(pid)
    assert first == ["P01", "P03", "P05", "P09"]          # order_dist all on rank 1: id ascending


def test_profiles_fitted():
    prof = load_profiles()
    for name in ("ta_buyer_p1", "ta_seller_p1", "example_student_seller_p1"):
        assert prof[name]["n"] > 0


def test_standins_off_leaves_seats(tmp_path):
    cfg = run_sim.load_config(CALIB)
    cfg["seeds"] = 1
    cfg = run_sim.mixes_of(cfg)["anchors"]
    off = run_sim.build({**cfg, "standins": False}, tmp_path / "off")
    plain = run_sim.build({k: v for k, v in cfg.items() if k != "standins"}, tmp_path / "plain")
    on = run_sim.build(cfg, tmp_path / "on")
    assert [a.model_dump() for a in off.everyone()] == [a.model_dump() for a in plain.everyone()]
    ids = [a.id for a in off.everyone()]
    assert [a.id for a in on.everyone()] == ids
    assert [a.owner for a in on.everyone()] == [a.owner for a in off.everyone()]
    swapped = [a for a in on.everyone() if a.strategy in ("ref_seller", "ref_buyer")]
    assert swapped and all(a.controller == "scripted" for a in swapped)
    assert not any(a.controller == "llm" for a in on.everyone())


def test_calib_mock_run(tmp_path):
    cfg = run_sim.load_config(CALIB)
    cfg["seeds"] = 1
    s = run_sim.run_sim(cfg, tmp_path, quiet=True)
    agents = s["mixes"]["anchors"]["agents"]
    assert any(a["agent"].startswith("ta_seller") for a in agents)
