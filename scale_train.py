"""Matched Qwen3 size comparison, with three-stage replay-supervised curriculum."""
import argparse
import hashlib
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM,AutoTokenizer
from offline_papers import write_json
from scale_corpus import OUT

STAGES=("product","local","downstream")
MODELS={"small":"Qwen/Qwen3-0.6B","large":"Qwen/Qwen3-1.7B"}

class FrozenMatmul(torch.autograd.Function):
    """Cast one frozen matrix at a time; save no expanded FP32 weights."""
    @staticmethod
    def forward(ctx,x,w):
        ctx.save_for_backward(w)
        return nn.functional.linear(x.float(),w.float())
    @staticmethod
    def backward(ctx,grad):
        (w,)=ctx.saved_tensors
        return torch.matmul(grad,w.float()),None

class FrozenLinear(nn.Module):
    def __init__(self,base):
        super().__init__()
        assert base.bias is None
        self.weight=base.weight
        self.in_features=base.in_features
        self.out_features=base.out_features
    def forward(self,x):
        return FrozenMatmul.apply(x,self.weight)

class Adapter(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.a=nn.Linear(base.in_features,8,bias=False)
        self.b=nn.Linear(8,base.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.base(x)+(2.0*self.b(self.a(x.float()))).to(x.dtype)

def read(split):
    data=[]
    for f in sorted((OUT/split).glob("*.json")):
        r=json.loads(f.read_text())
        folder=f.with_suffix("")
        with (folder/"ops.jsonl").open() as graph:
            readout=next(z["outputs"][0] for z in map(json.loads,graph) if z["scope"]=="lm_head" and z["op"]=="aten.linear.default")
        with (folder/"values.bin").open("rb") as stream:
            width=readout["shape"][-1]
            pos=readout["pos"]+4*(math.prod(readout["shape"])-width)
            for e in r["examples"]:
                logits=[]
                for t in e["contrast"]:
                    stream.seek(pos+4*t)
                    logits.append(np.frombuffer(stream.read(4),dtype=np.float32).item())
                e["base_logits"]=logits
                data.append((r["case"],e))
    return data

def quantity(e,stage):
    if stage=="product":return float(np.float32(e["x"][0])*np.float32(e["w"][0]))
    return e["local" if stage=="local" else "margin_delta"]

def setup(size):
    torch.manual_seed(681)
    rev=(OUT/"qwen17.revision" if size=="large" else OUT.parent/"qwen3.revision").read_text().strip()
    tok=AutoTokenizer.from_pretrained(MODELS[size],revision=rev,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(MODELS[size],revision=rev,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="eager").requires_grad_(False)
    for _name,mod in list(m.model.named_modules()):
        for local,child in list(mod.named_children()):
            if isinstance(child,nn.Linear):
                setattr(mod,local,FrozenLinear(child))
    for layer in m.model.layers:
        for n in ["q_proj","v_proj"]:
            setattr(layer.self_attn,n,Adapter(getattr(layer.self_attn,n)))
    m.config.use_cache=False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    encoder=nn.Sequential(nn.Linear(448,64),nn.GELU(),nn.Linear(64,m.config.hidden_size),nn.LayerNorm(m.config.hidden_size))
    return rev,tok,m,encoder

def float_packet(values,kind):
    v=torch.tensor(values,dtype=torch.float32)
    pre=torch.zeros(448)
    n=len(v)
    assert n<=64
    pre[:n]=v.sign()*torch.log1p(v.abs())
    pre[64:64+n]=1
    pre[128:128+4*n]=v.view(torch.uint8).float()/255
    pre[400+kind]=1
    return pre

def weight_packets(e):
    out=[]
    for i,scale in enumerate(e["scales"]):
        p=float_packet([scale],3)
        p[64:128]=torch.tensor(e["int8"][64*i:64*i+64]).float()/127
        out.append(p)
    return out

def make(rows,stage,boundaries,tok):
    items=[]
    description={
        "product":"Multiply the first activation and first weight. Predict the product bin.",
        "local":"Predict the local output-coordinate delta, sum(activation * weight) times the negative suppression fraction.",
        "downstream":"Predict the change in the top-vs-runner-up logit margin after the specified write is suppressed. Negative means the old top token loses margin.",
    }[stage]
    for c,e in rows:
        values=([e["x"][0]],[e["w"][0]]) if stage=="product" else (e["x"],e["w"])
        packets=[float_packet(values[0],0),float_packet(values[1],1),float_packet([e["alpha"]],2)]
        if stage!="product":
            packets.extend(weight_packets(e))
        if stage=="downstream":
            packets.append(float_packet(e["base_logits"],4))
        question=f"{description}\nLayer {e['layer']}, {e['kind']} {e['site']}, suppression fraction {e['alpha']}.\n"
        if stage=="downstream":
            question+=f"The token IDs in the fixed contrast are {e['contrast'][0]} and {e['contrast'][1]}. The final evidence packet contains their original logits.\n"
        question+="Bin boundaries: "+", ".join(f"{b:.8g}" for b in boundaries)+". Choose bin A, B, C or D from lowest to highest.\nEvidence:"
        text=torch.tensor(tok.encode(question,add_special_tokens=False))
        suffix=torch.tensor(tok.encode("\nAnswer:",add_special_tokens=False))
        label=int(np.searchsorted(boundaries,quantity(e,stage),side="right"))
        items.append(dict(group=c["id"],family=c["family"],kind=e["kind"],text=text,suffix=suffix,evidence=torch.stack(packets),label=label))
    return items

def forward(m,enc,ids,items,condition="exact",replacement=None):
    a=[]
    for i,e in enumerate(items):
        data=e["evidence"]
        if condition=="withheld":
            data=torch.zeros_like(data)
        elif condition=="logits_only":
            data=torch.zeros_like(data)
            data[-1]=e["evidence"][-1]
        elif condition=="shuffled":
            other=replacement[i]["evidence"]
            # Match packet roles and preserve the specified intervention fraction.
            data=data.clone()
            data[:2]=other[:2]
            data[3:-1]=other[3:-1]
        h=enc(data)
        embed=m.get_input_embeddings()
        a.append(torch.cat([embed(e["text"]).float(),h,embed(e["suffix"]).float()]))
    ends=torch.tensor([len(x)-1 for x in a])
    padded=nn.utils.rnn.pad_sequence(a,batch_first=True)
    states=m.model(inputs_embeds=padded,use_cache=False).last_hidden_state[torch.arange(len(a)),ends]
    return nn.functional.linear(states,m.lm_head.weight[ids].float()).float()

def donors(items):
    rng=random.Random(1209)
    result=[]
    for e in items:
        candidate=[x for x in items if x["group"]!=e["group"] and x["kind"]==e["kind"] and x["evidence"].shape==e["evidence"].shape]
        assert candidate
        result.append(rng.choice(candidate))
    return result

@torch.inference_mode()
def evaluate(m,enc,ids,items,task):
    m.eval()
    enc.eval()
    shuffled=donors(items)
    p={}
    for condition in (["exact","withheld","shuffled","logits_only"] if task=="downstream" else ["exact"]):
        p[condition]=[]
        for i in range(0,len(items),8):
            scores=forward(m,enc,ids,items[i:i+8],condition,shuffled[i:i+8])
            p[condition].extend(scores.argmax(-1).tolist())
    return dict(labels=[e["label"] for e in items],groups=[e["group"] for e in items],families=[e["family"] for e in items],predictions=p)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("size",choices=tuple(MODELS))
    a.add_argument("--smoke",action="store_true")
    args=a.parse_args()
    torch.set_num_threads(4)
    rev,tok,m,enc=setup(args.size)
    ids=[tok.encode(x,add_special_tokens=False)[0] for x in "ABCD"]
    assert all(len(tok.encode(x,add_special_tokens=False))==1 for x in "ABCD")
    params=[v for v in m.parameters() if v.requires_grad]
    train=read("train")
    split=json.loads((OUT/"manifest.json").read_text())["splits"]
    assert len(train)==8*len(split["train"]) if not args.smoke else len(train)>=8
    rng=random.Random(681)
    name=OUT/args.size
    name.mkdir(exist_ok=True)
    bins={}
    start=0
    ck=name/"progress.pt"
    if not args.smoke and ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=True)
        assert state["revision"]==rev
        with torch.no_grad():
            for k,v in m.named_parameters():
                if v.requires_grad:v.copy_(state["adapters"][k])
        enc.load_state_dict(state["encoder"])
        bins=state["bins"]
        start=state["completed"]
    for phase,stage in enumerate(STAGES):
        rng.shuffle(train)
        if phase<start:continue
        selected=train if stage=="downstream" else train[:144]
        cuts=np.quantile([quantity(e,stage) for _,e in train],[.25,.5,.75]).tolist()
        assert len(set(cuts))==3, cuts
        # Use exactly the thresholds shown to Qwen for labeling.
        cuts=[float(f"{x:.8g}") for x in cuts]
        bins[stage]=cuts
        opt=torch.optim.AdamW([dict(params=params,lr=1e-4),dict(params=enc.parameters(),lr=3e-4)])
        items=make(selected,stage,cuts,tok)
        if args.smoke:items=items[:8]
        m.train()
        enc.train()
        for i in range(0,len(items),8):
            b=items[i:i+8]
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(forward(m,enc,ids,b),torch.tensor([e["label"] for e in b]))
            loss.backward()
            nn.utils.clip_grad_norm_(params+list(enc.parameters()),1,error_if_nonfinite=True)
            opt.step()
            print(args.size,stage,i+len(b),len(items),float(loss.detach()),flush=True)
        if args.smoke:return
        state=dict(revision=rev,model=MODELS[args.size],bins=bins,completed=phase+1,encoder=enc.state_dict(),adapters={k:v.detach() for k,v in m.named_parameters() if v.requires_grad})
        tmp=ck.with_suffix(".tmp")
        torch.save(state,tmp)
        tmp.replace(ck)
    held={}
    for splitname in ["dev","test"]:
        data=read(splitname)
        assert len(data)==8*len(split[splitname])
        for task in STAGES:
            held[splitname+"/"+task]=evaluate(m,enc,ids,make(data,task,bins[task],tok),task)
        write_json(name/"results.json",dict(model=MODELS[args.size],revision=rev,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),heldout=held))
if __name__=="__main__":main()
