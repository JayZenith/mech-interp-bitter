import json
import random
from pathlib import Path
import torch
from demos import compile_demos
from interventions import record
from screen import ROOT

def ensure_status_demos(model,tok):
    rows=list(map(json.loads,(ROOT/"status-train.jsonl").read_text().splitlines()))
    selected=[]
    for r in rows:
        a,b=r["cases"]
        if r["class"]=="true/false" and a["output_ids"][0]!=b["output_ids"][0]:
            item=dict(r,matched_group=r["group"],group=r["group"]+".status")
            if not any(s["family"]==r["family"] for s in selected):
                selected.append(item)
    assert len(selected)==2
    def save(name,items):
        (ROOT/name).write_text("".join(json.dumps(i)+"\n" for i in items))
    save("status-selected.jsonl",selected)
    with torch.inference_mode():
        edits=[e for r in selected for e in record(model,tok,r,random.Random(r["group"]))]
        save("status-edits.jsonl",edits)
        compile_demos("status-selected.jsonl","status-edits.jsonl","verified-status.jsonl")
    p=ROOT/"verified-demos.jsonl"
    base=[r for r in map(json.loads,p.read_text().splitlines()) if not r["group"].endswith(".status")]
    save(p.name,base+list(map(json.loads,(ROOT/"verified-status.jsonl").read_text().splitlines())))
