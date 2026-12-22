"""Stage 1 pilot: exact papers, dependency-directed reads and compression controls."""
import collections
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from inspect_paper import Record
from paper import capture,replay,generate,raw
from screen import MODEL,REV,ROOT
from offline_papers import write_json

STAGE=ROOT/"stages"
DATA=STAGE/"stage1"
BLOCK=64

def compress(t):
    blocks=torch.nn.functional.pad(t,(0,-len(t)%BLOCK)).reshape(-1,BLOCK)
    scale=blocks.abs().amax(1)/127
    scale=scale.clamp_min(torch.finfo(torch.float32).tiny)
    return (blocks/scale[:,None]).round().clamp(-127,127).to(torch.int8),scale,len(t)

def unpack(c):
    q,s,n=c
    return (q.float()*s[:,None]).flatten()[:n]

def mean_view(t):
    blocks=t.reshape(-1,BLOCK) if len(t)%BLOCK==0 else torch.nn.functional.pad(t,(0,-len(t)%BLOCK)).reshape(-1,BLOCK)
    return blocks.mean(1).repeat_interleave(BLOCK)[:len(t)]

def slice_exact(rec,addr,start,n):
    return torch.cat([v for _,v in rec.read(addr,start,n)])

def projections(rec,layer):
    name=f"model.layers.{layer}.self_attn.q_proj"
    node=next(n for n in rec.nodes if n["step"]==0 and n["scope"]==name and n["op"]=="aten.linear.default")
    out=[node["id"],"outputs",0]
    x,w=rec.parents(out)[:2]
    dim=rec.describe(w)["shape"][-1]
    pos=(rec.describe(x)["shape"][-2]-1)*dim
    act=slice_exact(rec,x,pos,dim)
    weight=slice_exact(rec,w,0,dim)
    output=slice_exact(rec,out,pos,1)[0]
    exact=act@weight
    torch.testing.assert_close(exact,output,atol=3e-5,rtol=3e-5)
    encoded=[compress(t) for t in (act,weight)]
    recon=[unpack(c) for c in encoded]
    approximate=recon[0]@recon[1]
    path=[out,x]
    cursor=x
    for _ in range(8):
        ancestors=[a for a in rec.parents(cursor) if a[0]<cursor[0]]
        if not ancestors:
            break
        cursor=ancestors[0]
        path.append(cursor)
    return dict(layer=layer,output=float(output),exact=float(exact),compressed=float(approximate),block_mean=float(mean_view(act)@mean_view(weight)),compression_bytes=sum(q.numel()+4*s.numel() for q,s,n in encoded),exact_bytes=8*dim,dependency_path=path,operand_rmse=[float((a-b).square().mean().sqrt()) for a,b in zip((act,weight),recon)])

def intervene(model,rec,case,step=0):
    ids=torch.tensor([case["input_ids"]])
    base,_=generate(model,ids,4)
    out=[]
    for layer in [0,model.config.num_hidden_layers-2]:
        scope=f"model.layers.{layer}.mlp.down_proj"
        node=next(n for n in rec.nodes if n["step"]==step and n["scope"]==scope and n["op"]=="aten.linear.default")
        address=rec.parents([node["id"],"outputs",0])[0]
        shape=rec.describe(address)["shape"]
        width=shape[-1]
        activation=slice_exact(rec,address,(shape[-2]-1)*width,width)
        module=model.model.layers[layer].mlp.down_proj
        for idx in activation.abs().topk(2).indices.tolist():
            approximate=unpack(compress(activation))
            # Equal intervention: subtract either the exact or reconstructed channel value.
            def run(v):
                def hook(m,args):
                    x=args[0].clone()
                    if x.shape[-2]>1:
                        torch.testing.assert_close(x[0,-1,idx],activation[idx],rtol=0,atol=0)
                        x[0,-1,idx]-=v
                    return (x,)
                h=module.register_forward_pre_hook(hook)
                try:
                    return generate(model,ids,4)
                finally:
                    h.remove()
            a,ta=run(activation[idx])
            b,tb=run(approximate[idx])
            coarse,tc=run(mean_view(activation)[idx])
            d=(a[0]-base[0])
            e=(b[0]-base[0])
            out.append(dict(layer=layer,channel=idx,address=address,exact_value=float(activation[idx]),compressed_value=float(approximate[idx]),exact_effect_linf=float(d.abs().max()),block_mean_effect_error_linf=float((a[0]-coarse[0]).abs().max()),block_mean_tokens=tc,effect_error_linf=float((d-e).abs().max()),exact_tokens=ta,compressed_tokens=tb,base_tokens=base.argmax(-1).tolist()))
    return out

def main():
    assert MODEL=="HuggingFaceTB/SmolLM2-135M-Instruct"
    torch.set_num_threads(4)
    DATA.mkdir(exist_ok=True)
    source=[r for r in map(json.loads,(ROOT/"ledger-dev.jsonl").read_text().splitlines()) if r["class"] in ("true/false","true/true")]
    rows=[next(r for r in source if r["class"]==cls and r["family"]==fam) for cls in ["true/false","true/true"] for fam in ["bookings","signups"]]
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    weights=dict(model.named_parameters())|dict(model.named_buffers())
    archive=ROOT/("weights-"+REV+".safetensors")
    index=json.loads(archive.with_suffix(".json").read_text())
    with archive.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==index["sha256"]
    from safetensors import safe_open
    with safe_open(archive,framework="pt") as saved:
        for name,v in weights.items():
            assert torch.equal(v,saved.get_tensor(index["aliases"].get(name,name))),name
    write_json(DATA/"checkpoint.json",dict(repo=MODEL,revision=REV,archive=str(archive.relative_to(ROOT)),sha256=index["sha256"],torch=torch.__version__,precision="float32"))
    results=[]
    for r in rows:
        case=r["cases"][1]
        folder=DATA/r["group"]
        start=time.monotonic()
        if not (folder/"meta.json").exists():
            capture(model,case,folder)
        meta=json.loads((folder/"meta.json").read_text())
        for name in ["ops.jsonl","values.bin"]:
            with (folder/name).open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==meta[name]
        replay(model,folder,exact_bytes=True)
        trace_time=time.monotonic()-start
        rec=Record(folder,weights,0,2**20,16000,180,0)
        probes=[projections(rec,i) for i in [0,model.config.num_hidden_layers//2,model.config.num_hidden_layers-1]]
        results.append(dict(group=r["group"],trace_bytes=sum((folder/n).stat().st_size for n in ["ops.jsonl","values.bin"]),capture_and_replay_seconds=trace_time,projections=probes,interventions=intervene(model,rec,case),budget=rec.used))
        print(r["group"],flush=True)
    write_json(DATA/"metrics.json",results)
if __name__=="__main__":
    with torch.inference_mode():
        main()
