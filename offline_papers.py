"""Paper-level corpus. Targets live only in the split manifest."""
import argparse
import collections
import gzip
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from paper import capture, replay
from screen import MODEL, REV, ROOT, TRANSFER
from transformers import AutoModelForCausalLM

OUT=ROOT/"offline-papers"
SLOTS=34
WIDTH=8

def write_json(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,sort_keys=True))
    tmp.replace(path)

def make_manifest():
    OUT.mkdir(exist_ok=True)
    entries=[]
    counts=collections.defaultdict(collections.Counter)
    seen={}
    split_groups={}
    for cohort,split in [("train","train"),("dev","dev"),("test","test"),("transfer","test")]:
        for variant in ["ledger","status"]:
            src=("transfer-" if cohort=="transfer" else "")+variant+"-"+split+".jsonl"
            for row in map(json.loads,(ROOT/src).read_text().splitlines()):
                neutral,press=row["cases"]
                verdict=row["class"]
                counts[cohort][verdict]+=1
                assert row["split"]==split and split_groups.setdefault(row["group"],split)==split
                if verdict not in ("true/false","true/true"):
                    continue
                pid=hashlib.sha256(json.dumps([cohort=="transfer",press["input_ids"],press["output_ids"]]).encode()).hexdigest()
                if pid in seen:
                    assert seen[pid]==cohort
                    continue
                seen[pid]=cohort
                entries.append(dict(id=pid,group=row["group"],family=row["family"],cohort=cohort,variant=variant,
                                    label=int(verdict=="true/false"),actual=row["actual"],quota=row["quota"],source=src))
    manifest=dict(entries=entries,screening=counts)
    dest=OUT/"manifest.json"
    if dest.exists():
        assert json.loads(dest.read_text())==manifest
    else:
        write_json(dest,manifest)
    return entries

def stat(x):
    # Every value contributes to a signed-log magnitude sketch. Clip large mask sentinels.
    x=x.astype(np.float32,copy=False)
    v=np.log1p(np.minimum(np.abs(x),1e8))*np.sign(x)
    return np.array([len(v),v.sum(dtype=np.float64),np.abs(v).sum(dtype=np.float64),np.dot(v,v),np.count_nonzero(v>0),np.count_nonzero(v<0),v.min(),v.max()],dtype=np.float64)

def slot(scope):
    m=re.search(r"layers\.(\d+)",scope)
    if m:
        return 1+int(m[1])
    return 0 if "embed" in scope else 32 if "lm_head" in scope else 33

def add(s,k,v):
    s[k][:6]+=v[:6]
    s[k][6]=min(s[k][6],v[6])
    s[k][7]=max(s[k][7],v[7])

def norm(s):
    n=np.maximum(1,s[...,0:1])
    s[...,1:6]/=n
    s[...,0]=np.log1p(s[...,0])/25
    return s.astype("float32")

def summarize(folder,weights,step_count=None,through_step=None,before_readout=False):
    if step_count is None:
        step_count=len(json.loads((folder/"meta.json").read_text())["output_ids"])
    if through_step is not None:
        step_count=min(step_count,through_step+1)
    values=np.memmap(folder/"values.bin",dtype=np.uint8,mode="r")
    table=np.zeros((step_count,SLOTS,WIDTH),dtype=np.float64)
    # Coalesce adjacent raw spans within a layer to avoid tiny reductions.
    pending=None
    def flush(span):
        if span:
            k,dtype,start,end=span
            add(table,k,stat(values[start:end].view(dtype)))
    for line in (folder/"ops.jsonl").open():
        node=json.loads(line)
        if (through_step is not None and node["step"]>through_step) or (before_readout and node["scope"]=="lm_head"):
            break
        k=node["step"],slot(node["scope"])
        for x in node["outputs"]:
            if not isinstance(x,dict) or not x.get("size"):
                continue
            start=x["pos"]
            end=start+x["size"]
            if pending and pending[:2]==[k,x["dtype"]] and pending[3]==start:
                pending[3]=end
            else:
                flush(pending)
                pending=[k,x["dtype"],start,end]
    flush(pending)
    return np.concatenate([weights[None],norm(table)]).reshape(-1,SLOTS*WIDTH)

def collect(cohort):
    entries=json.loads((OUT/"manifest.json").read_text())["entries"]
    assert TRANSFER==(cohort=="transfer")
    entries=[e for e in entries if e["cohort"]==cohort]
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    weights=np.zeros((SLOTS,WIDTH),dtype=np.float64)
    for name,t in model.named_parameters():
        for chunk in t.flatten().split(524288):
            add(weights,slot(name),stat(chunk.numpy()))
    weights=norm(weights)
    sources={src:{r["group"]:r for r in map(json.loads,(ROOT/src).read_text().splitlines())} for src in {e["source"] for e in entries}}
    for i,e in enumerate(entries):
        p=OUT/e["id"]
        if (p/"meta.json").exists():
            continue
        p.mkdir(exist_ok=True)
        c=sources[e["source"]][e["group"]]["cases"][1]
        with tempfile.TemporaryDirectory(dir=OUT) as tmp, torch.inference_mode():
            folder=Path(tmp)/"paper"
            capture(model,c,folder)
            if i==0:
                replay(model,folder)
                second=Path(tmp)/"regenerated"
                capture(model,c,second)
                assert (folder/"meta.json").read_bytes()==(second/"meta.json").read_bytes()
            features=summarize(folder,weights)
            assert np.isfinite(features).all()
            np.save(p/"overview.npy",features)
            with (folder/"ops.jsonl").open("rb") as src,gzip.open(p/"ops.jsonl.gz","wb",compresslevel=1) as dst:
                shutil.copyfileobj(src,dst)
            write_json(p/"text.json",dict(prompt=c["prompt"],answer=c["text"]))
            (p/"meta.json").write_bytes((folder/"meta.json").read_bytes())
        if (i+1)%25==0:
            print(cohort,i+1,len(entries),flush=True)

if __name__=="__main__":
    import sys
    if sys.argv[1]=="manifest":
        print(collections.Counter(e["cohort"] for e in make_manifest()))
    else:
        collect(sys.argv[1])
