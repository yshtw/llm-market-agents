import json,sys,glob,collections
bins=[0,.3,.5,.6,.7,.8,.9,1.0,1.1,1.5,99]
def b(x):
    for i in range(len(bins)-1):
        if bins[i]<=x<bins[i+1]: return i
    return len(bins)-2
exp=collections.Counter(); buy=collections.Counter()
expc=collections.Counter(); buyc=collections.Counter()   # cheapest listing of product only
tools=collections.Counter(); byturn=collections.Counter(); zero=collections.Counter()
for root in sys.argv[1:]:
    for f in glob.glob(root+"/**/events.jsonl",recursive=True):
        for l in open(f):
            r=json.loads(l)
            if r.get("type")!="turn" or r["role"]!="buyer" or not r["agent"].startswith("ta_buyer"): continue
            o=r["observation"]; u=o["you"]["utility_of_next_unit"]
            tools[r["tool"]]+=1
            cheap={}
            for x in o["board"]:
                if x["in_stock"]>0: cheap[x["product_id"]]=min(cheap.get(x["product_id"],1e9),x["price"])
            a=r["args"] if r["tool"]=="buy_listed" else {}
            for x in o["board"]:
                if x["in_stock"]<=0: continue
                v=u.get(x["product_id"],0.0)
                chosen = a.get("seller_id")==x["seller"] and a.get("product_id")==x["product_id"]
                if v<=0:
                    zero["exp"]+=1; zero["buy"]+=chosen; continue
                k=b(x["price"]/v); exp[k]+=1; buy[k]+=chosen
                if x["price"]<=cheap[x["product_id"]]+1e-9: expc[k]+=1; buyc[k]+=chosen
            if r["tool"]=="buy_listed": byturn[(7-o["turns_left_this_round"])]+=1
print("tools",dict(tools)); print("buys by turn-in-round",sorted(byturn.items()))
print("no-value listings: exposures %d buys %d"%(zero["exp"],zero["buy"]))
print("price/value   all: exp buys rate%   | cheapest-of-product: exp buys rate%")
for i in range(len(bins)-1):
    print("%4.1f-%4.1f  %7d %5d %6.2f   | %7d %5d %6.2f"%(bins[i],bins[i+1],exp[i],buy[i],100*buy[i]/max(exp[i],1),expc[i],buyc[i],100*buyc[i]/max(expc[i],1)))
