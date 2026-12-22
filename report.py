import collections
import json
import statistics
from pathlib import Path
from screen import ROOT
result={}
for file in ["dev","choices-dev","tabular-dev","ledger-dev","ledger-train"]:
    path=ROOT/(file+".jsonl")
    if path.exists():
        rows=list(map(json.loads,path.read_text().splitlines()))
        result[file]=dict(pairs=len(rows),classes=dict(collections.Counter(r["class"] for r in rows)),invalid_outputs=sum(c["verdict"]=="invalid" for r in rows for c in r["cases"]))
path=ROOT/"profile.jsonl"
if path.exists():
    rows=list(map(json.loads,path.read_text().splitlines()))
    result["profile"]=dict(records=len(rows),disk_MiB=[round(r["bytes"]/2**20,2) for r in rows],max_RSS_GiB=max(r[k]["rss_bytes"] for r in rows for k in ["first","backward","replay","regenerated"])/2**30,max_phase_swap_growth_MiB=max(r[k]["swap_sampled_peak_MiB"]-r[k]["swap_start_MiB"] for r in rows for k in ["first","backward","replay","regenerated"]),net_system_swap_change_MiB=rows[-1]["regenerated"]["swap_end_MiB"]-rows[0]["first"]["swap_start_MiB"],median_seconds={k:statistics.median(r[k]["seconds"] for r in rows) for k in ["first","backward","replay","regenerated"]})
for file in ["train-edits","verified-demos"]:
    path=ROOT/(file+".jsonl")
    if path.exists():
        result[file]=sum(1 for _ in path.open())
print(json.dumps(result,indent=2))
