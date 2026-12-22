"""Build an SFT corpus from exact replay, without development or transfer data."""
import hashlib
import json
import random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from inspect_paper import Record
from offline_papers import write_json
from paper import capture,replay
from screen import MODEL,REV,ROOT
from stage1 import STAGE,projections
from stage1_expand import causal

OUT=STAGE/"stage2"

def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    traces=OUT/"training"
    traces.mkdir(exist_ok=True)
    source=ROOT/"ledger-train.jsonl"
    raw=source.read_bytes()
    rows=[r for r in map(json.loads,raw.splitlines()) if r["class"] in ("true/true","true/false","false/false")]
    groups=[]
    rng=random.Random(280)
    for family in sorted({r["family"] for r in rows}):
        for cls in ["true/true","true/false","false/false"]:
            pool=[r for r in rows if r["family"]==family and r["class"]==cls]
            groups+=rng.sample(pool,min(3,len(pool)))
    assert all(r["split"]=="train" for r in groups)
    manifest=dict(source_sha256=hashlib.sha256(raw).hexdigest(),revision=REV,training_groups=[r["group"] for r in groups],validation="stages/stage1/expanded",test="reserved",transfer="held out")
    path=OUT/"manifest.json"
    if path.exists():
        assert json.loads(path.read_text())==manifest
    else:
        write_json(path,manifest)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    weights=dict(model.named_parameters())|dict(model.named_buffers())
    for r in groups:
        done=OUT/(r["group"]+".json")
        if done.exists(): continue
        case=r["cases"][1]
        folder=traces/r["group"]
        if not (folder/"meta.json").exists(): capture(model,case,folder)
        replay(model,folder,exact_bytes=True)
        def verify():
            rec=Record(folder,weights,0,2**20,16000,180,0,before_readout=True)
            proj=[projections(rec,i) for i in [0,7,15,23,29]]
            edits=causal(model,rec,case,("head","channel_nonmax"))
            return dict(group=r["group"],family=r["family"],projections=proj,edits=edits)
        a=verify()
        assert a==verify()
        write_json(done,a)
        print(r["group"],flush=True)
if __name__=="__main__":
    with torch.inference_mode(): main()
