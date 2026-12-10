import json,sys,glob,collections
rk={k:collections.Counter() for k in ("surplus","value","ratio","price")}
n=0; noncheap=0; per=collections.defaultdict(lambda: collections.Counter())
fr=collections.defaultdict(list)
for root in sys.argv[1:]:
    for f in glob.glob(root+"/**/events.jsonl",recursive=True):
        for l in open(f):
            r=json.loads(l)
            if r.get("type")!="turn" or r["role"]!="buyer" or not r["agent"].startswith("ta_buyer") or r["tool"]!="buy_listed": continue
            o=r["observation"]; u=o["you"]["utility_of_next_unit"]; a=r["args"]
            cheap={}
            for x in o["board"]:
                if x["in_stock"]>0 and u.get(x["product_id"],0)>0:
                    if x["product_id"] not in cheap or x["price"]<cheap[x["product_id"]]["price"]: cheap[x["product_id"]]=x
            pid=a.get("product_id")
            if pid not in cheap: continue
            c=cheap[pid]; n+=1
            sel=[x for x in o["board"] if x["seller"]==a.get("seller_id") and x["product_id"]==pid]
            if sel and sel[0]["price"]>c["price"]+1e-9: noncheap+=1
            cand=[(p,x["price"],u[p]) for p,x in cheap.items() if x["price"]<=o["you"]["cash"]]
            def rank(key):
                s=sorted(cand,key=key,reverse=True); return [p for p,_,_ in s].index(pid)+1 if pid in [p for p,_,_ in s] else 99
            rk["surplus"][min(rank(lambda t:t[2]-t[1]),6)]+=1
            rk["value"][min(rank(lambda t:t[2]),6)]+=1
            rk["ratio"][min(rank(lambda t:-t[1]/t[2]),6)]+=1
            rk["price"][min(rank(lambda t:-t[1]),6)]+=1
            p=r["agent"].rsplit("_",1)[0]
            fr[p].append(c["price"]/u[pid]); per[p][min(rank(lambda t:t[2]-t[1]),6)]+=1
print("buys with value:",n,"chose a non-cheapest listing:",noncheap)
for k,c in rk.items(): print("rank by %-8s"%k, " ".join("%d:%4.1f%%"%(i,100*c[i]/n) for i in range(1,7)))
for p in sorted(fr):
    v=sorted(fr[p]); m=len(v); print(p,"n",m,"price/value q10/50/90: %.2f %.2f %.2f"%(v[m//10],v[m//2],v[9*m//10]),"top-surplus pick %.0f%%"%(100*per[p][1]/m))
