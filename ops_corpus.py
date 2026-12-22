"""Extract isolated operands and verify them against original ATen operation outputs."""
import json
import math
import random
import re
import torch
from transformers import AutoModelForCausalLM
from inspect_paper import Record
from offline_papers import write_json
from scale_corpus import OUT as SCALE
from screen import MODEL,REV

OUT=SCALE.parent/"ops"
LAYERS=(0,9,19,29)

def read(rec,a,k,n):
    return torch.cat([v for _,v in rec.read(a,k,n)])

def pair(rec,n):
    return rec.parents([n["id"],"outputs",0])[:2]

def add(rows,kind,layer,operands,target,actual,group):
    torch.testing.assert_close(actual,target,rtol=4e-5,atol=4e-5)
    if kind!="mlp":
        a,b=operands
        first=random.Random(group+kind+str(layer)).randrange(len(a)-3)
        a,b=a[first:first+4],b[first:first+4]
        residual=(operands[0][:first]@operands[1][:first])+(operands[0][first+4:]@operands[1][first+4:])
        local=a@b
        torch.testing.assert_close(local+residual,target,rtol=4e-5,atol=4e-5)
        operands=(a,b)
    else:
        local=target
    rows.append(dict(kind=kind,layer=layer,inputs=[x.tolist() for x in operands],target=float(local),verified_error=float((actual-target).abs()),group=group))

def examples(folder,weights,g):
    rec=Record(folder,weights,0,2**21,16000,180,0,before_readout=True)
    nodes=rec.nodes
    by_scope={}
    for n in nodes:
        by_scope.setdefault((n["scope"],n["op"]),[]).append(n)
    rng=random.Random(g)
    rows=[]
    for layer in LAYERS:
        prefix=f"model.layers.{layer}."
        q=by_scope[prefix+"self_attn.q_proj","aten.linear.default"][0]
        a,b=pair(rec,q)
        dim=rec.describe(b)["shape"][-1]
        d=rec.describe([q["id"],"outputs",0])["shape"]
        row=rng.randrange(d[-1])
        x=read(rec,a,(d[-2]-1)*dim,dim)
        w=read(rec,b,row*dim,dim)
        y=read(rec,[q["id"],"outputs",0],(d[-2]-1)*d[-1]+row,1)[0]
        add(rows,"matmul",layer,(x,w),y,x@w,g)
        # Attention reduction uses recorded normalized probabilities and value vectors.
        # This isolates the attention-weighted value sum without conflating QK or softmax.
        a_node=by_scope[prefix+"self_attn","aten.matmul.default"][-1]
        p,v=pair(rec,a_node)
        pd=rec.describe(p)["shape"]
        vd=rec.describe(v)["shape"]
        h=rng.randrange(pd[-3])
        col=rng.randrange(vd[-1])
        time=pd[-2]-1
        probs=read(rec,p,(h*pd[-2]+time)*pd[-1],pd[-1])
        vals=read(rec,v,h*vd[-2]*vd[-1],vd[-2]*vd[-1]).reshape(vd[-2],vd[-1])[:,col]
        y=read(rec,[a_node["id"],"outputs",0],(h*pd[-2]+time)*vd[-1]+col,1)[0]
        add(rows,"attention",layer,(probs,vals),y,probs@vals,g)
        # Use the unactivated gate value, the up projection, and the gated product.
        si=by_scope[prefix+"mlp.act_fn","aten.silu.default"][0]
        mul=by_scope[prefix+"mlp","aten.mul.Tensor"][0]
        ga=rec.parents([si["id"],"outputs",0])[0]
        p1,p2=pair(rec,mul)
        up=p2 if p1==[si["id"],"outputs",0] else p1
        d=rec.describe(up)["shape"]
        idx=rng.randrange(d[-1])
        k=(d[-2]-1)*d[-1]+idx
        gate=read(rec,ga,k,1)
        uv=read(rec,up,k,1)
        y=read(rec,[mul["id"],"outputs",0],k,1)[0]
        add(rows,"mlp",layer,(gate,uv),y,(torch.nn.functional.silu(gate)*uv)[0],g)
    return rows

def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32).eval()
    weights=dict(m.named_parameters())|dict(m.named_buffers())
    for split in ("train","dev","test"):
        rows=[]
        for d in sorted((SCALE/split).iterdir()):
            if d.is_dir():
                rows.extend(examples(d,weights,d.name))
        write_json(OUT/(split+".json"),rows)
        print(split,len(rows),flush=True)
if __name__=="__main__":
    with torch.inference_mode():main()
