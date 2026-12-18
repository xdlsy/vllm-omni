import json,statistics as st,random,csv
from pathlib import Path
random.seed(1101)
def read(f):return [json.loads(s) for s in Path(f).read_text().splitlines() if s.startswith(('[','{'))]
r=[read(f'ab-lo-on/micro{n}.jsonl') for n in range(4)]
e=read('progress')
print('rank counts',list(map(len,r)),'videos',len(e))
print('sha256',set(v['sha'] for q in r for v in q),set(x[3] for x in e))
arms='ABCD'
data={k:{a:[] for a in arms} for k in ['loop','request','e2e']}
with open('samples.csv','w') as h:
 w=csv.writer(h)
 w.writerow(['kind','index','arm','encoder_ms','e2e_ms','warmup','max_reserved_MiB'])
 for z in zip(*r):
  a=z[0]['arm'];i=z[0]['i'];k=z[0]['kind']
  assert all((v['kind'],v['arm'],v['i'],v['groups'],v['cache'])==(k,a,i,5 if a in 'BD' else 28,a in 'CD') for v in z)
  ms=max(x['ms'] for x in z)
  warm=(i%16<4 if k=='loop' else i<8)
  wall=e[i][2]*1000 if k=='http' and i<len(e) else None
  w.writerow([k,i,a,ms,wall,warm,max(x['reserved'] for x in z)/2**20])
  if not warm:
   data['loop' if k=='loop' else 'request'][a].append(ms)
   if wall:data['e2e'][a].append(wall)
for k,d in data.items():
 if min(map(len,d.values()))<2:continue
 print(k,'n mean median sd')
 for a,v in d.items():print(a,len(v),*[round(x,3) for x in (st.mean(v),st.median(v),st.stdev(v))])
 for a,b in ['AC','AD','AB','CD']:
  v=[x-y for x,y in zip(d[a],d[b])]
  if k=='loop':v=[st.mean(v[i:i+12]) for i in range(0,len(v),12)]
  t=sorted(st.mean(random.choices(v,k=len(v))) for _ in range(10000))
  print(a+'-'+b,round(st.mean(v),3),[round(t[i],3) for i in (250,9749)],[round(n,2) for n in v])
