import csv,json,statistics as stats, math
from pathlib import Path
def read(p):
    return [json.loads(x) for x in p.read_text().splitlines()]
def summarize(xs):
    return [round(v,4) for v in (stats.mean(xs),stats.stdev(xs),stats.median(xs),max(xs))]
rows=read(Path('http.jsonl'))
hashes=set()
phases=['setup','encode','gap','release','window']
detail=[]
report=[]
for arm in dict.fromkeys(row[0] for row in rows):
    folder=Path(arm)
    times=[read(f) for f in sorted(folder.glob('times*.jsonl'))]
    peaks=read(folder/'peaks.jsonl')
    assert len(times)>0 and len(peaks)==len(times)*7 and all(len(t)==7 for t in times)
    mode,rev,trial=arm.split('-')
    if mode=='cpu' and rev in ('on','fail'):
        for rank in range(len(times)):
            d=json.loads((folder/f'pin{rank}.json').read_text())
            assert d['requested'] and d['groups']>0
            if rev=='on':assert d['pinned']==d['groups'] and not d['inject']
            else:assert d['pinned']==0 and d['inject'] and d['attempts']==2
    samples=[]
    for j in range(7):
        [(_,_,elapsed,sha)]=[r for r in rows if r[:2]==[arm,j]]
        hashes.add(sha)
        choices=[]
        for rank,trace in enumerate(times):
            t=[trace[j][k] for k in ['start','forward','encoded','release','end']]
            assert t==sorted(t)
            [(_,_,alloc,reserve)]=[p for p in peaks if p[:2]==[j,rank]]
            v=[(b-a)/1e6 for a,b in zip(t,t[1:])]+[(t[-1]-t[0])/1e6]
            choices.append(v+[alloc/2**30,reserve/2**30])
            detail.append([arm,j,j<2,rank,*v,alloc,reserve,elapsed,sha])
        if j>=2:
            samples.append([elapsed,*max(choices,key=lambda a:a[4])[:5],max(a[5] for a in choices),max(a[6] for a in choices)])
    names=['http_s']+[k+'_ms' for k in phases]+['allocated_GiB','reserved_GiB']
    result=[arm,*[v for col in zip(*samples) for v in summarize(col)]]
    report.append(result)
    print(arm,*result[1:5],result[17],result[21],result[-5],result[-1])
print(len(rows),len(detail),hashes)
assert len(hashes)==1 and len(detail)==len(rows)*len(times)
for file,head,data in [('summary.csv',['arm']+[k+'_'+q for k in names for q in ('mean','sd','p50','p100')],report),('samples.csv',['arm','request','warmup','rank']+[k+'_ms' for k in phases]+['allocated_bytes','reserved_bytes','http_s','sha256'],detail)]:
    with open(file,'w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(head)
        writer.writerows(data)
