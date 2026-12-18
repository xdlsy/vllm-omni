import csv, json, statistics as st
from pathlib import Path
rows=list(map(json.loads,Path('http.jsonl').read_text().splitlines()))
assert len(rows)==24 and len(set(r[3] for r in rows))==1
print(rows[0][3])
with open('measurements.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow('arm index rank setup_ms encode_ms gap_ms offload_ms window_ms http_s sha256'.split())
    for arm in ['cpu-base','cpu-on','lo-base','lo-on']:
        ranks=[list(map(json.loads,Path(arm,f'times{i}.jsonl').read_text().splitlines())) for i in range(4)]
        assert all(len(rank)==6 for rank in ranks)
        data=[]
        for j in range(6):
            (name,index,lat,sha),=[r for r in rows if r[:2]==[arm,j]]
            values=[]
            for i,rank in enumerate(ranks):
                t=[rank[j][k] for k in ('start','forward','encoded','release','end')]
                assert t==sorted(t)
                v=[(b-a)/1e6 for a,b in zip(t,t[1:])]+[(t[-1]-t[0])/1e6]
                writer.writerow([arm,j,i,*v,lat,sha])
                values.append(v)
            if j:data.append([*max(values,key=lambda v:v[-1]),lat])
        print(arm,' '.join(f'{st.mean(c):.3f}±{st.stdev(c):.3f}' for c in zip(*data)))
