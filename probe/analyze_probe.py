from pathlib import Path
import json,statistics as st
outputs=set()
for arm in ['lo-off1','lo-on1','lo-base','lo-on2','lo-off2']:
    ranks=[]
    for i in range(2):
        t=list(map(json.loads,Path(arm,f'times{i}.jsonl').read_text().splitlines()))
        h=Path(arm,f'encoded{i}.jsonl').read_text().splitlines()
        assert len(t)==len(h)==8
        outputs.update(h)
        ranks.append(t)
    vs=[]
    for pair in list(zip(*ranks))[1:]:
        r=max(pair,key=lambda x:x['end']-x['start'])
        vs.append([(r[b]-r[a])/1e6 for a,b in [('start','end'),('forward','encoded'),('release','end')]])
    print(arm,' '.join(f'{st.mean(c):.2f}±{st.stdev(c):.2f}' for c in zip(*vs)))
assert len(outputs)==1
