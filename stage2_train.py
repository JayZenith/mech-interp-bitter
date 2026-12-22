"""Qwen3 causal SFT with tool responses masked from the loss."""
import argparse
import json
import math
import random
import statistics
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM,AutoTokenizer
from backward import Adapter
from inspect_paper import Record
from offline_papers import write_json
from screen import MODEL,REV
from stage1 import DATA,STAGE
from stage1_qwen import Context,QWEN
from stage2_corpus import OUT
from weight_only import WeightStore,OUT as ARCHITECTURE
from functools import lru_cache

@lru_cache(maxsize=1)
def shared_weights():
    return WeightStore()

SYSTEM="Navigate the shared INT8 weight blocks with WEIGHT_INT8. Follow computational parents and use READ for exact weights and exact dynamic operands. Return compact JSON tool calls, then commit a numerical prediction."
FOOT="\nAssistant\n"
def js(x):return json.dumps(x,separators=(",",":"))

class Example(Context):
    def __init__(self,*args):
        super().__init__(*args)
        self.labels=[]
    def append(self,emb):
        super().append(emb)
        self.labels.append(torch.full((len(emb),),-100))
    def target(self,text):
        ids=self.tok.encode(text,add_special_tokens=False)
        self.append(self.model.get_input_embeddings()(torch.tensor(ids)))
        self.labels[-1]=torch.tensor(ids)
    def tool(self,call):
        if call["op"]=="WEIGHT_INT8":
            name,start,count=(call[k] for k in ("name","block","count"))
            self.record.charge(call["op"],[name,start],bytes=count*68,tokens=count)
            q,s=shared_weights().read(name,start,count)
            self.text(js(dict(name=name,block=start,count=count))+"\n")
            self.numeric(torch.cat([q.float(),s[:,None]],1))
            return
        if call["op"]!="READ":
            return super().tool(call)
        a=call["address"]
        packets=self.record.read(a,call["start"],call["count"])
        self.text(js(dict(address=a,start=call["start"],count=call["count"],dtype=str(packets[0][1].dtype)))+"\n")
        blocks=[]
        for _,v in packets:
            block=torch.zeros(608)
            block[:len(v)]=v.float()
            block[64:64+len(v)]=1
            data=v.contiguous().view(torch.uint8)
            block[96:96+len(data)]=data.float()
            blocks.append(block)
        self.numeric(torch.stack(blocks))
    def action(self,call):
        self.target(js(call)+"\n")
        self.text("Tool result\n")
        self.tool(call)
        self.text(FOOT)

def setup():
    torch.manual_seed(18021)
    revision=(STAGE/"qwen3.revision").read_text().strip()
    tok=AutoTokenizer.from_pretrained(QWEN,revision=revision,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(QWEN,revision=revision,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").requires_grad_(False)
    for layer in m.model.layers:
        for name in ("q_proj","v_proj"):
            setattr(layer.self_attn,name,Adapter(getattr(layer.self_attn,name)))
    m.config.use_cache=False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    m.train()
    target=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    return revision,tok,m,dict(target.named_parameters())|dict(target.named_buffers())

def selection_cases(row):
    candidates=sorted((x for x in row.get("edits",row.get("causal",[])) if x["kind"]!="channel"),key=lambda x:x["effect"],reverse=True)
    rng=random.Random(row["group"])
    cases=[]
    for start in [0,1,2]:
        choices=candidates[start:start+2]+candidates[-2:]
        if len({c["node"] for c in choices})<4:
            continue
        best=choices[0]
        rng.shuffle(choices)
        cases.append(dict(options=choices,choice=choices.index(best)))
    return cases

def make(rec,m,tok,which,item,probe=False):
    c=Example(m,tok,rec,4096)
    c.text(SYSTEM+"\nUser\n")
    if which=="selection":
        options=item["options"]
        public=[{k:x[k] for k in ["layer","kind","site","node","offset","count"]} for x in options]
        c.text("Select the index of the write whose suppression causes the largest next-token logit change. Candidate writes: "+js(public)+". Each candidate includes exact activation values and one navigable static weight block. Answer with a single digit 0 to 3.")
        for i,option in enumerate(options):
            c.text("Candidate "+str(i)+"\n")
            _,weight=rec.parents([option["node"],"outputs",0])[:2]
            desc=rec.describe(weight)
            column=option["offset"]%desc["shape"][-1]
            c.tool(dict(op="WEIGHT_INT8",name=desc["weight"],block=column//64,count=1))
            c.tool(dict(op="READ",address=option["address"],start=option["offset"],count=option["count"]))
        c.text(FOOT)
        if probe: return c
        c.target(str(item["choice"])+"\n")
        selected=options[item["choice"]]
        c.text(FOOT)
        c.action(dict(op="PARENTS",address=[selected["node"],"outputs",0]))
        c.action(dict(op="READ",address=selected["address"],start=selected["offset"],count=selected["count"]))
    elif which=="projection":
        out,x=item["dependency_path"][:2]
        parents=rec.parents(out)
        w=parents[1]
        width=rec.describe(w)["shape"][-1]
        offset=(rec.describe(x)["shape"][-2]-1)*width
        c.text("Reconstruct the first projection coordinate at the last input position. Output node "+js(out)+". Return the dot product rounded to two decimals."+FOOT)
        c.action(dict(op="PARENTS",address=out))
        c.action(dict(op="WEIGHT_INT8",name=rec.describe(w)["weight"],block=0,count=math.ceil(width/64)))
        c.action(dict(op="READ",address=x,start=offset,count=width))
        c.action(dict(op="READ",address=w,start=0,count=width))
        c.target(js(dict(dot=round(item["output"],2)))+"\n")
    else:
        out=[item["node"],"outputs",0]
        c.text(f"Predict the largest absolute next-logit change when suppressing {item['kind']} {item['site']} in layer {item['layer']}. Projection output is "+js(out)+". Read the write operand at offset "+str(item["offset"])+" for "+str(item["count"])+" values. Predict whether any of the next four generated IDs changes. Report effect in these bins: 0 under 0.05, 1 under 0.5, 2 otherwise."+FOOT)
        c.action(dict(op="PARENTS",address=out))
        c.action(dict(op="READ",address=item["address"],start=item["offset"],count=item["count"]))
        weight=rec.parents(out)[1]
        desc=rec.describe(weight)
        column=item["offset"]%desc["shape"][-1]
        c.action(dict(op="WEIGHT_INT8",name=desc["weight"],block=column//64,count=math.ceil((column%64+item["count"])/64)))
        c.action(dict(op="READ",address=weight,start=column,count=item["count"]))
        c.target(js(dict(effect_bin=effect_bin(item["effect"]),four_token_sequence_changes=item["changed"]))+"\n")
    return c

def effect_bin(x):return 0 if x<.05 else 1 if x<.5 else 2

def loss(m,c):
    labels=torch.cat(c.labels)[1:]
    hidden=m.model(inputs_embeds=torch.cat(c.parts)[None],use_cache=False).last_hidden_state[0,:-1]
    mask=labels!=-100
    return nn.functional.cross_entropy(m.lm_head(hidden[mask]),labels[mask])

def valid(m,tok,w):
    data=json.loads((DATA/"expanded"/"metrics.json").read_text())[:6]
    stats=[]
    m.eval()
    with torch.inference_mode():
        for r in data:
            p=DATA/"expanded"/r["group"]
            for typ,key in [("projection","projections"),("edit","causal")]:
                rec=Record(p,w,0,2**20,16000,120,0,before_readout=True)
                c=make(rec,m,tok,typ,r[key][0])
                stats.append((typ,float(loss(m,c))))
    m.train()
    return {key:statistics.mean(v for k,v in stats if k==key) for key in ("projection","edit")}

def main():
    for name in ("validation.json","qwen-smoke.json","causal.json"):
        assert (ARCHITECTURE/name).exists(), "weight-only validation pending"
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    revision,tok,m,w=setup()
    table=[json.loads((OUT/(g+".json")).read_text()) for g in json.loads((OUT/"manifest.json").read_text())["training_groups"]]
    examples=[(r["group"],typ,x) for r in table for typ,key in [("projection","projections"),("edit","edits")] for x in r[key]]
    examples += [(r["group"],"selection",x) for r in table for x in selection_cases(r)]
    pars=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(pars,lr=.0001)
    baseline=valid(m,tok,w)
    rng=random.Random(18021)
    rng.shuffle(examples)
    losses=[]
    opt.zero_grad(set_to_none=True)
    for i,(group,typ,item) in enumerate(examples):
        rec=Record(OUT/"training"/group,w,0,2**20,16000,120,0,before_readout=True)
        c=make(rec,m,tok,typ,item)
        val=loss(m,c)
        batch=min(8,len(examples)-(i//8)*8)
        (val/batch).backward()
        losses.append(float(val.detach()))
        if (i+1)%8==0 or i+1==len(examples):
            nn.utils.clip_grad_norm_(pars,1,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            print(i+1,len(examples),statistics.mean(losses[-batch:]),flush=True)
    final=valid(m,tok,w)
    torch.save(dict(revision=revision,architecture="static-int8-exact-dynamic",adapters={n:p.detach() for n,p in m.named_parameters() if p.requires_grad}),OUT/"weight-only-sft.pt")
    write_json(OUT/"weight-only-sft-metrics.json",dict(groups=len(table),examples=len(examples),train_losses=losses,development_teacher_forced_cross_entropy_before=baseline,development_teacher_forced_cross_entropy_after=final))
if __name__=="__main__":main()
