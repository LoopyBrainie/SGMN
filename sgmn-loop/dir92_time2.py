import json
d=json.load(open('dir90/out/main.json'))
print("top keys:",list(d))
for k,v in d.items():
    if isinstance(v,list):
        print(f"\n{k}: list len={len(v)}")
        if v and isinstance(v[0],dict):
            print("  first item keys:",list(v[0]))
            print("  sample:",{kk:v[0][kk] for kk in list(v[0])[:14]})
        sec=[r.get('sec') for r in v if isinstance(r,dict) and 'sec' in r]
        if sec: print("  total_min:",round(sum(sec)/60,1),"n:",len(sec))
    elif isinstance(v,dict):
        print(f"\n{k}: dict keys={list(v)[:10]}")
