"""A real engine market to take situations and observations from (no internals peeked)."""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from adlmarket.config import AgentSpec, MarketSpec
from adlmarket.market import Market, load_catalog
from adlmarket.schema import build_items_schema

ROOT = Path(__file__).resolve().parents[2]


def make_market(items: str = "scenarios/public/items_example.json", rotation: int = 0) -> Market:
    cfg = yaml.safe_load((ROOT / "configs/economy.yaml").read_text(encoding="utf-8"))
    market = dict(cfg["market"])
    market["schema"] = {**market["schema"], "items": items}
    spec = MarketSpec(**market)
    catalog = load_catalog(ROOT / spec.catalog)
    schema = build_items_schema("t", spec.schema_, items, catalog, ROOT, 5)
    sellers = [AgentSpec(id=f"s{i}", role="seller", controller="scripted", strategy="zi_seller")
               for i in range(5)]
    buyers = [AgentSpec(id=f"b{i}", role="buyer", controller="scripted", strategy="zi_buyer")
              for i in range(10)]
    m = Market.generate("t", spec, schema, {p.id: p for p in catalog}, sellers, buyers,
                        random.Random(0), rotation=rotation, seed_id="t")
    m.round, m.tick = 1, 1
    return m
