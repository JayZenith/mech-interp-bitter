"""Revalidate static-only compression and byte-exact dynamic retrieval."""
import hashlib
import json
import math
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from paper import raw,replay,generate
from screen import MODEL,REV
from stage1 import DATA
from weight_only import BLOCK,OUT,Evidence,WeightStore,paths
from inspect_paper import BudgetExceeded
from offline_papers import write_json

def read(api,a,start,n):
    return torch.cat([v for _,v in api.call(dict(op="READ",address=a,start=start,count=n))])

def run():
    torch.set_num_threads(4)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    weights=dict(m.named_parameters())|dict(m.named_buffers())
    store=WeightStore()
    papers=sorted((DATA/"expanded").glob("dev-*/meta.json"))[:8]
    assert len(papers)==8
    results=[]
    for path in papers:
        meta=json.loads(path.read_text())
        assert meta["revision"]==REV
        replay(m,path.parent,exact_bytes=True)
        api=Evidence(path.parent,weights,store,through_step=7,before_readout=False,bytes_limit=2**21,tokens=12000,seconds=180)
        nodes=api.paper.nodes
        wanted={"embedding":"aten.embedding.default","attention_scores":"aten.matmul.default","attention_probs":"aten.softmax.int","nonlinearity":"aten.silu.default","residual":"aten.add.Tensor","logits":"aten.linear.default"}
        dynamics={}
        with (path.parent/"values.bin").open("rb") as f:
            for kind,op in wanted.items():
                n=next(n for n in nodes if n["op"]==op and (kind!="logits" or n["scope"]=="lm_head") and (kind!="attention_scores" or "self_attn" in n["scope"]) and (kind!="residual" or n["scope"].startswith("model.layers.") and n["scope"].count(".")==2))
                d=n["outputs"][0]
                start=math.prod(d["shape"])-64
                a=[n["id"],"outputs",0]
                got=read(api,a,start,64)
                f.seek(d["pos"]+start*got.element_size())
                assert raw(got)==f.read(64*got.element_size())
                dynamics[kind]=a
        projections=[]
        for layer in [0,7,15,23,29]:
            for suffix in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]:
                n=next(n for n in nodes if n["step"]==0 and n["op"]=="aten.linear.default" and n["scope"]==f"model.layers.{layer}.{suffix}")
                a=[n["id"],"outputs",0]
                x,w=api.call(dict(op="PARENTS",address=a))[:2]
                desc=api.paper.describe(w)
                width=desc["shape"][-1]
                offset=(api.paper.describe(x)["shape"][-2]-1)*width
                v=read(api,x,offset,width)
                start=width*(layer+1)
                exact=read(api,w,start,width)
                first=start//BLOCK
                q,s=api.call(dict(op="WEIGHT_INT8",name=desc["weight"],block=first,count=math.ceil((start%BLOCK+width)/BLOCK)))
                approx=(q.float()*s[:,None]).flatten()[start%BLOCK:start%BLOCK+width]
                out_addr=(api.paper.describe(a)["shape"][-2]-1)*desc["shape"][0]+layer+1
                truth=read(api,a,out_addr,1)[0]
                torch.testing.assert_close(v@exact,truth,atol=5e-5,rtol=5e-5)
                projections.append(dict(layer=layer,op=suffix,exact_error=float((v@exact-truth).abs()),weight_int8_error=float((v@approx-truth).abs())))
        small=Evidence(path.parent,weights,store,bytes_limit=128)
        try:
            small.call(dict(op="READ",address=dynamics["embedding"],start=0,count=64))
        except BudgetExceeded:
            assert small.paper.log[-1]["exhausted"]
        else:
            raise AssertionError("byte cap not enforced")
        try:
            small.call(dict(op="READ",address=dynamics["logits"],start=0,count=1))
        except ValueError:
            pass
        else:
            raise AssertionError("prefill reads exposed logits")
        results.append(dict(group=path.parent.name,dynamic=dynamics,projections=projections,read_usage=api.paper.used))
        print(path.parent.name,flush=True)
    source,dest=paths()
    write_json(OUT/"validation.json",dict(papers=results,raw_checkpoint_bytes=source.stat().st_size,compressed_weight_bytes=sum((dest/n).stat().st_size for n in store.index["files"])))
if __name__=="__main__":
    with torch.inference_mode():run()
