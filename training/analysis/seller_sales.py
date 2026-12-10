"""Per seller: units sold to buyers via buy_listed, price/value paid, margin, and when in the round."""
import json, sys, glob, collections
S = collections.defaultdict(lambda: dict(n=0, pv=0.0, margin=0.0, turn=collections.Counter(), kind=collections.Counter()))
for root in sys.argv[1:]:
    for f in glob.glob(root + "/**/events.jsonl", recursive=True):
        cost, kind = {}, {}
        for l in open(f):
            r = json.loads(l)
            if r.get("type") == "market_start":
                for p in r["initial"]["schema"]["products"]:
                    cost[p["product_id"]] = p["cost"]; kind[p["product_id"]] = p["kind"]
                continue
            if r.get("type") != "turn" or r["role"] != "buyer" or r["tool"] != "buy_listed" or not r["result"].get("ok"):
                continue
            a, o = r["args"], r["observation"]
            pid = a["product_id"]; v = o["you"]["utility_of_next_unit"].get(pid, 0.0)
            q = a.get("qty", 1) or 1; price = r["result"]["data"]["total"] / q
            s = S[a["seller_id"]]; s["n"] += q; s["margin"] += (price - cost[pid]) * q
            if v > 0: s["pv"] += price / v * q
            s["turn"][7 - o["turns_left_this_round"]] += q; s["kind"][kind[pid]] += q
print("seller                      units  mean p/v  margin/unit  total margin   share by turn 1..6      units by kind")
for k, s in sorted(S.items(), key=lambda t: -t[1]["margin"]):
    n = max(s["n"], 1)
    print("%-26s %6d  %8.2f  %11.2f  %12.1f   %s   %s" % (k, s["n"], s["pv"] / n, s["margin"] / n, s["margin"],
          " ".join("%2.0f" % (100 * s["turn"][i] / n) for i in range(1, 7)), dict(s["kind"])))
