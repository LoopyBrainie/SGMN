import json
d=json.load(open('dir90/out/main.json'))
a=d['arms']
tot=0
for k,v in a.items():
    s=v.get('sec')
    print(f"{k:22s} sec={s} acc_q={v.get('acc_q')} acc_item={v.get('acc_item')}")
    if isinstance(s,(int,float)): tot+=s
print("\nTOTAL min:",round(tot/60,1),"| per-run mean sec:",round(tot/len(a),1))
print("summary:",json.dumps(d['summary'],ensure_ascii=False)[:400])
