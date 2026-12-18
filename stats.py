import json,statistics as st,random,csv
from pathlib import Path
random.seed(1101)
def read(f):return [json.loads(s) for s in Path(f).read_text().splitlines() if s.startswith(('[','{'))]
r=[read(f'ab-cpu-off/micro{n}.jsonl') for n in range(4)]
e=read('progress')
print('rank counts',list(map(len,r)),'videos',len(e))
print('sha256',set(v['sha'] for q in r for v in q if 'sha' in v),set(x[3] for x in e))
print(r[0][:2])
arms='ABCDE'
data={k:{a:[] for a in arms} for k in ['loop','load','unload','request','e2e']}
for q in r:
 for x in q:
  if x['kind']=='http' and x['arm']=='A':
   x['later']=max([v['dt'] for v in q if v['kind']=='later' and v['i']==x['i']]+[0])
with open('samples.csv','w') as h:
 w=csv.writer(h)
 w.writerow(['kind','index','arm','encoder_ms','load_ms','unload_ms','e2e_ms','warmup','max_reserved_MiB'])
 for z in zip(*[[x for x in q if 'sha' in x] for q in r]):
  a=z[0]['arm'];i=z[0]['i'];k=z[0]['kind']
  assert all((v['kind'],v['arm'],v['i'],v['groups'],v['cache'])==(k,a,i,0 if a=='A' else q[int(a in 'CE')]['groups'],a in 'DE') for v,q in zip(z,r))
  ms=max(x['ms']+x.get('later',0) for x in z)
  load=max(x['load'] for x in z)
  unload=max(x['unload']+x.get('later',0) for x in z)
  warm=(i%10<2 if k=='loop' else i<10)
  wall=e[i][2]*1000 if k=='http' and i<len(e) else None
  w.writerow([k,i,a,ms,load,unload,wall,warm,max(x['reserved'] for x in z)/2**20])
  if not warm:
   if k=='loop':
    for metric,val in [('loop',ms),('load',load),('unload',unload)]:data[metric][a].append(val)
   elif wall:
    data['request'][a].append(ms)
    data['e2e'][a].append(wall)
for k,d in data.items():
 if min(map(len,d.values()))<2:continue
 print(k,'n mean median sd')
 for a,v in d.items():print(a,len(v),*[round(x,3) for x in (st.mean(v),st.median(v),st.stdev(v))])
 for a,b in ['AB','BC','BD','DE','AE']:
  v=[x-y for x,y in zip(d[a],d[b])]
  if k not in ('request','e2e'):v=[st.mean(v[i:i+8]) for i in range(0,len(v),8)]
  t=sorted(st.mean(random.choices(v,k=len(v))) for _ in range(10000))
  print(a+'-'+b,round(st.mean(v),3),[round(t[i],3) for i in (250,9749)],[round(n,2) for n in v])
