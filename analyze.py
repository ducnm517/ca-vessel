import json,sys,collections,statistics as st,random,math
from pathlib import Path
p=Path(sys.argv[1]); meta=json.loads((p/'metadata.json').read_text()); rows=[]
for l in (p/'records.jsonl').open():
 try: rows.append(json.loads(l))
 except json.JSONDecodeError: print('Incomplete line ignored')
print('Completed',len({r['id'] for r in rows}),'/',len(meta['jobs']))
def points(r):
 return [(a['test']['mean']/max(1,r['baseline']['mean']),a['test']['cvar']/max(1,r['baseline']['cvar'])) for a in r['pareto']]
def nd(ps): return sorted(set(a for a in ps if not any(b!=a and b[0]<=a[0] and b[1]<=a[1] for b in ps)))
def hv(ps):
 last=1.2;h=0
 for x,y in sorted(ps):
  if x<1.2 and y<last:h+=(1.2-x)*(last-y);last=y
 return h
def igd(ps,ref):return st.mean(min(math.hypot(max(0,a[0]-b[0]),max(0,a[1]-b[1])) for a in ps) for b in ref)
def eps(ps,ref):return max(min(max(a[0]-b[0],a[1]-b[1]) for a in ps) for b in ref)
def key(r):return tuple(r[k] for k in ('alg','portfolio','engine','cache','mode','ms'))
groups=collections.defaultdict(list)
for r in rows:groups[(r['e'],r['n'],r['tight'],r['sigma'],r['rep'],r['ms'],r['mode'])].append(r)
summary=collections.defaultdict(list); paired=collections.defaultdict(list)
for g,rs in groups.items():
 ref=nd([a for r in rs for a in points(r)])
 for r in rs:
  ps=points(r); summary[(r['e'],key(r))].append([100*(1-r['test']['obj']/max(1,r['baseline']['obj'])),hv(ps),igd(ps,ref),eps(ps,ref),r['evals']/max(.001,r['searchMs'])*1000,100*r['featureMs']/max(.001,r['searchMs']),r['cacheHits'],r['cacheMisses']])
  for b in rs:
   if b is r or b['alg'] not in ('hc','sa','pls') or b['portfolio']!='generic' or b['engine']!='recon':continue
   if ('pls' in r['alg'])!=('pls' in b['alg']):continue
   paired[(r['e'],key(r),key(b))].append((r['rep'],100*(1-r['test']['obj']/max(1,b['test']['obj']))))
for k,v in sorted(summary.items()):print(k,len(v),dict(zip(['gain%','HV','IGD+','epsilon','eval/s','feature%','hits','misses'],[round(st.mean(a),6) for a in zip(*v)])))
for k,v in sorted(paired.items()):
 blocks=collections.defaultdict(list)
 for rep,x in v:blocks[rep].append(x)
 a=[st.mean(x) for x in blocks.values()];rng=random.Random(42);boot=sorted(st.mean(rng.choices(a,k=len(a))) for _ in range(1000));print('paired',k,'blocks',len(a),'gain%',round(st.mean(a),4),'bootstrap95',round(boot[25],4),round(boot[974],4))
for g,rs in groups.items():
 if g[0]=='E1' and len({r['trajectory'] for r in rs})>1:raise RuntimeError('E1 trajectory mismatch')
print('E1 checks',sum(r['checks'] for r in rows if r['e']=='E1'),'max error',max((r['maxError'] for r in rows if r['e']=='E1'),default=0))
