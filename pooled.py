import csv,statistics as st
from collections import defaultdict
groups=defaultdict(list)
for r in csv.DictReader(open("samples.csv")):
    if r["warmup"]=="False" and r["rank"]=="0":
        groups[r["arm"].rsplit("-",1)[0]].append(float(r["http_s"]))
assert len(groups)==7 and all(len(v)==10 for v in groups.values())
for k,v in sorted(groups.items()):
    b=groups[k.split('-')[0]+'-base']
    print(k,*(round(x,3) for x in [st.mean(v),st.stdev(v),st.median(v),max(v),100*(1-st.mean(v)/st.mean(b))]))
