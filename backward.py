"""One full-record backward resource probe. Does not update parameters."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from screen import MODEL, REV, ROOT

class Adapter(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.a=nn.Linear(base.in_features,8,bias=False)
        self.b=nn.Linear(8,base.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.base(x)+2*self.b(self.a(x))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=nn.Linear(128,32)
        self.value=nn.Linear(128,32)
        self.query=nn.Parameter(torch.randn(32)/math.sqrt(32))
        self.project=nn.Linear(32,896)
    def chunk(self,flat,base,total):
        length=flat.numel()
        pad=(-length)%64
        v=torch.nn.functional.pad(flat.float(),(0,pad)).view(-1,64)
        offset=torch.arange(base,base+length+pad,dtype=torch.float32)
        v=v.sign()*torch.log1p(v.abs().clamp_max(1e30))
        address=(offset/max(1,total)).reshape_as(v)
        pair=torch.cat((v,address),1)
        score=self.key(pair)@self.query
        z=score.logsumexp(0)
        return z,score.softmax(0)@self.value(pair)
    def overview(self,streams):
        encoded=[]
        for group,items in streams.items():
            total=sum(t.numel() for t in items)
            base=0
            zs=[]
            vs=[]
            for t in items:
                for arr in t.split(8192*64):
                    if arr.numel():
                        z,v=checkpoint(self.chunk,arr,base,total,use_reentrant=False,preserve_rng_state=False)
                        zs.append(z)
                        vs.append(v)
                    base+=arr.numel()
            if zs:
                encoded.append(self.project(torch.stack(zs).softmax(0)@torch.stack(vs)))
        return torch.stack(encoded)

def layer(name):
    match=re.search(r"layers\.(\d+)",name)
    return "layer"+match[1] if match else name.split(".")[-1]

def streams_for(folder):
    from collections import defaultdict
    streams=defaultdict(list)
    target=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    for name,t in target.state_dict().items():
        if name=="lm_head.weight" and target.config.tie_word_embeddings:
            continue
        streams["weights",layer(name.removesuffix(".weight"))].append(t.reshape(-1))
    mapped=np.memmap(folder/"values.bin",mode="c",dtype=np.uint8)
    groups=defaultdict(list)
    with (folder/"ops.jsonl").open() as graph:
        for line in graph:
            node=json.loads(line)
            g=(node["step"],layer(node["scope"]))
            for x in node["outputs"]:
                if isinstance(x,dict) and x.get("size",0):
                    if x["dtype"]=="float32" and groups[g] and groups[g][-1][1]==x["pos"] and groups[g][-1][2]=="float32":
                        groups[g][-1][1]+=x["size"]
                    else:
                        groups[g].append([x["pos"],x["pos"]+x["size"],x["dtype"]])
    for g,items in groups.items():
        for start,end,dtype in items:
            streams[g].append(torch.from_numpy(mapped[start:end]).view(getattr(torch,dtype)))
    return streams

if __name__=="__main__":
    import sys
    torch.manual_seed(0)
    torch.set_num_threads(4)
    folder=Path(sys.argv[1])
    streams=streams_for(folder)
    qwen=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",revision=(ROOT/"qwen.revision").read_text().strip(),local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").requires_grad_(False)
    for block in qwen.model.layers:
        for name in ["q_proj","v_proj"]:
            setattr(block.self_attn,name,Adapter(getattr(block.self_attn,name)))
    qwen.config.use_cache=False
    qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    qwen.train()
    enc=Encoder()
    # Per-group summaries. Backpropagate one diagnostic scalar, without an optimizer step.
    overview=enc.overview(streams)
    hidden=qwen.model(inputs_embeds=overview[None],use_cache=False).last_hidden_state
    loss=hidden[0,-1,0].square()
    loss.backward()
    assert torch.isfinite(enc.query.grad).all()
    assert torch.isfinite(qwen.model.layers[0].self_attn.q_proj.b.weight.grad).all()
    print("summary tokens",len(overview),"diagnostic",float(loss.detach()))
