"""Broader development-only codec and causal-patch evaluation."""
import json
import math
import random
import statistics
import tempfile
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from inspect_paper import Record
from paper import capture,replay,generate
from screen import MODEL,REV,ROOT
from stage1 import DATA,compress,unpack,mean_view,projections,slice_exact
from offline_papers import write_json

def codecs(x):
    return [x,unpack(compress(x)),mean_view(x)]

def operation_probes(rec):
    probes=[]
    for name in ("aten.mul.Tensor","aten.add.Tensor","aten.rsqrt.default","aten.silu.default","aten.cos.default","aten.sin.default","aten.softmax.int"):
        nodes=[n for n in rec.nodes if n["op"]==name and any(isinstance(o,dict) and o.get("dtype")=="float32" and math.prod(o["shape"])>=16 for o in n["outputs"])]
        if name=="aten.add.Tensor":
            nodes=[n for n in nodes if n["scope"].startswith("model.layers.") and n["scope"].count(".")==2]
        if name=="aten.mul.Tensor":
            nodes=[n for n in nodes if n["scope"].endswith(".mlp")]
        picked=[nodes[0],nodes[len(nodes)//2],nodes[-1]] if nodes else []
        variants=[(n,masked) for n in picked for masked in ([False,True] if name=="aten.softmax.int" else [False])]
        for node,masked in variants:
            address=[node["id"],"outputs",0]
            parents=rec.parents(address)
            n=min(64,math.prod(rec.describe(address)["shape"]))
            op=getattr(getattr(torch.ops.aten,name.split(".")[1]),name.split(".")[2])
            if name=="aten.softmax.int":
                n=rec.describe(address)["shape"][-1]
                if node["args"][1]!=-1 or n<2:
                    continue
            if name in ("aten.mul.Tensor","aten.add.Tensor") and len(parents)!=2:
                continue
            if any(math.prod(rec.describe(a)["shape"]) not in (1,math.prod(rec.describe(address)["shape"])) for a in parents):
                continue
            offset=0
            if name=="aten.softmax.int":
                offset=(n//2)*n if masked else math.prod(rec.describe(address)["shape"])-n
            operands=[slice_exact(rec,a,offset,min(n,math.prod(rec.describe(a)["shape"]))) for a in parents]
            truth=slice_exact(rec,address,offset,n)
            if not operands or not all(t.isfinite().all() for t in operands) or not truth.isfinite().all():
                continue
            def invoke(k):
                args=[codecs(a)[k] if len(a)>1 else a for a in operands]
                if name=="aten.softmax.int":
                    # Mask sentinels make uniform INT8 block scaling fail. Keep that failure visible.
                    args.extend([-1,torch.float32])
                return op(*args)
            results=[invoke(k) for k in range(3)]
            if not torch.allclose(results[0],truth,atol=3e-5,rtol=3e-5):
                continue
            row=dict(op=name+(" (masked row)" if masked else ""),address=address,parents=parents,mae=[float((t-truth).abs().mean()) if t.isfinite().all() else None for t in results])
            if masked:
                x=operands[0]
                mask=x < -1e30
                if mask.any():
                    restored=unpack(compress(x.masked_fill(mask,0)))
                    restored[mask]=x[mask]
                    row["mask_aware_mae"]=float((restored.softmax(0)-truth).abs().mean())
                    row["mask_count"]=int(mask.sum())
            probes.append(row)

    return probes

def causal(model,rec,case,kinds=("head","channel","channel_nonmax")):
    ids=torch.tensor([case["input_ids"]])
    base,base_ids=generate(model,ids,4)
    rows=[]
    stride=model.config.hidden_size//model.config.num_attention_heads
    for layer in [0,7,15,23,model.config.num_hidden_layers-1]:
        for kind in kinds:
            block=model.model.layers[layer]
            suffix="self_attn.o_proj" if kind=="head" else "mlp.down_proj"
            module=block.self_attn.o_proj if kind=="head" else block.mlp.down_proj
            node=next(n for n in rec.nodes if n["scope"]==f"model.layers.{layer}.{suffix}" and n["op"]=="aten.linear.default")
            parent=rec.parents([node["id"],"outputs",0])[0]
            shape=rec.describe(parent)["shape"]
            width=shape[-1]
            x=slice_exact(rec,parent,(shape[-2]-1)*width,width)
            span=stride if kind=="head" else 1
            idx=int(x.reshape(-1,span).norm(dim=1).argmax())
            if kind=="channel_nonmax":
                idx=int(x.abs().argsort()[int(width*.8)])
            sl=slice(idx*span,(idx+1)*span)
            outputs=[]
            for v in codecs(x):
                def edit(_m,args):
                    t=args[0].clone()
                    if t.shape[-2]>1:
                        torch.testing.assert_close(t[0,-1,sl],x[sl],atol=0,rtol=0)
                        t[0,-1,sl]-=v[sl]
                    return (t,)
                h=module.register_forward_pre_hook(edit)
                try:
                    outputs.append(generate(model,ids,4))
                finally:
                    h.remove()
            exact,ids_exact=outputs[0]
            rows.append(dict(layer=layer,kind=kind,site=idx,node=node["id"],address=parent,offset=(shape[-2]-1)*width+idx*span,count=span,effect=float((exact[0]-base[0]).abs().max()),effect_error=[float((exact[0]-other[0]).abs().max()) for other,_ in outputs[1:]],changed=ids_exact!=base_ids,token_agreement=[ids_exact==ts for _,ts in outputs[1:]]))
    return rows

def main():
    torch.set_num_threads(4)
    folder=DATA/"expanded"
    folder.mkdir(exist_ok=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    weights=dict(model.named_parameters())|dict(model.named_buffers())
    rows=list(map(json.loads,(ROOT/"ledger-dev.jsonl").read_text().splitlines()))
    rng=random.Random(392)
    chosen=[]
    for cls in ["true/false","true/true","false/false"]:
        for fam in ["bookings","signups"]:
            group=[r for r in rows if r["class"]==cls and r["family"]==fam and not (DATA/r["group"]).exists()]
            chosen.extend(rng.sample(group,min(3,len(group))))
    results=[]
    for r in chosen:
        case=r["cases"][1]
        path=folder/r["group"]
        if not (path/"meta.json").exists():
            capture(model,case,path)
        replay(model,path,exact_bytes=True)
        rec=Record(path,weights,0,2**20,16000,180,0)
        results.append(dict(group=r["group"],family=r["family"],projections=[projections(rec,i) for i in [0,5,11,17,23,29]],operations=operation_probes(rec),causal=causal(model,rec,case)))
        write_json(folder/"metrics.json",results)
        print(r["group"],flush=True)
if __name__=="__main__":
    with torch.inference_mode():
        main()
