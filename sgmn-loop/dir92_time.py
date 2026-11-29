import json,glob
for f in sorted(glob.glob('dir90/out/*.json')):
    try: d=json.load(open(f))
    except Exception as e: print(f,'ERR',e); continue
    if isinstance(d,list):
        sec=[r.get('sec') for r in d if isinstance(r,dict) and 'sec' in r]
        arms=sorted({str(r.get('arm')) for r in d if isinstance(r,dict) and r.get('arm')})
        print(f,'| runs',len(sec),'| total_min',round(sum(sec)/60,1) if sec else None,'| arms',arms)
    else:
        print(f,'| dict keys',list(d)[:8])
