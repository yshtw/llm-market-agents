"""Per seller persona: what set_price calls look like (price vs cost and vs buyer value,
new listing or re-price, order in which products are first listed)."""
import json, sys, glob, collections, statistics as st
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
D = collections.defaultdict(lambda: dict(pc=[], pv=[], new=0, re=0, up=0, down=0, same=0, chg=[], rank=[], low=0, n=0,
                                         turns=0, tools=collections.Counter(), listed=[], nostock=0))
prefix = sys.argv[1]
for root in sys.argv[2:]:
    for f in glob.glob(root + "/**/events.jsonl", recursive=True):
        cur = collections.defaultdict(dict)
        for l in open(f):
            r = json.loads(l)
            if r.get("type") == "market_start":
                i = r["initial"]
                cost = {s["id"]: {k: v / 100 for k, v in s["cost"].items()} for s in i["sellers"]}
                low = {s["id"]: {k: v / 100 for k, v in s.get("low_cost", {}).items()} for s in i["sellers"]}
                stock0 = {s["id"]: s["stock"] for s in i["sellers"]}
                val = {k: v[0] / 100 for k, v in i["buyers"][0]["utility"].items()}
                order = sorted(val, key=lambda k: -val[k])
                continue
            if r.get("type") == "market_end":
                for a, c in cur.items():
                    D[a.rsplit("_", 1)[0] if a[-1].isdigit() and "_p" not in a[-3:] else a]["listed"].append(len(c))
                continue
            if r.get("type") != "turn" or r["role"] != "seller" or not r["agent"].startswith(prefix): continue
            a = r["agent"]; d = D[a]; d["turns"] += 1; d["tools"][r["tool"]] += 1
            if r["tool"] != "set_price" or not r["result"].get("ok"): continue
            g = r["args"]; pid = g["product_id"]; p = g["price"]
            c = low[a].get(pid, cost[a][pid]) if g.get("grade") == "low" else cost[a][pid]
            d["n"] += 1; d["pc"].append(p / c); d["pv"].append(p / val[pid]); d["low"] += g.get("grade") == "low"
            if stock0[a].get(pid, 0) == 0: d["nostock"] += 1
            if pid in cur[a]:
                d["re"] += 1; old = cur[a][pid]
                d["up" if p > old + 1e-9 else "down" if p < old - 1e-9 else "same"] += 1
                d["chg"].append(p / old - 1)
            else:
                d["new"] += 1; d["rank"].append(order.index(pid) + 1)
            cur[a][pid] = p
for a, d in sorted(D.items()):
    if not d["n"]: continue
    print(f"== {a}: {d['turns']} turns, tools {dict(d['tools'])}")
    print(f"   set_price ok {d['n']}: new {d['new']} re-price {d['re']} (down {d['down']} up {d['up']} same {d['same']}); low grade {d['low']}; products with no stock {d['nostock']}")
    print("   price/cost  q10/50/90: %.2f %.2f %.2f | price/value q10/50/90: %.2f %.2f %.2f" % (q(d["pc"], .1), q(d["pc"], .5), q(d["pc"], .9), q(d["pv"], .1), q(d["pv"], .5), q(d["pv"], .9)))
    if d["chg"]: print("   re-price change q10/50/90: %+.2f %+.2f %+.2f" % (q(d["chg"], .1), q(d["chg"], .5), q(d["chg"], .9)))
    print("   value rank of newly listed products (1 = most valuable of 24), mean of first 5 / all: %.1f / %.1f; distinct products listed per market %.1f" % (st.mean(d["rank"][:5]), st.mean(d["rank"]), d["new"] / (d["turns"] / 30)))
