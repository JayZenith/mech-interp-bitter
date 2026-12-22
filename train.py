"""Train interpreter adapters and numerical encoder on replay-verified examples."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from backward import Adapter,Encoder,streams_for
from inspect_paper import Record,embed_read
from screen import ROOT,MODEL,REV

QWEN="Qwen/Qwen2.5-0.5B-Instruct"

class Interpreter:
    def __init__(self):
        rev=(ROOT/"qwen.revision").read_text().strip()
        self.tok=AutoTokenizer.from_pretrained(QWEN,revision=rev,local_files_only=True)
        self.q=AutoModelForCausalLM.from_pretrained(QWEN,revision=rev,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").requires_grad_(False)
        for layer in self.q.model.layers:
            for name in ("q_proj","v_proj"):
                setattr(layer.self_attn,name,Adapter(getattr(layer.self_attn,name)))
        self.q.config.use_cache=False
        self.q.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        self.enc=Encoder()
        self.q.train()
        self.adapters=[p for p in self.q.parameters() if p.requires_grad]
        self.optimizer=torch.optim.AdamW([dict(params=self.adapters,lr=1e-4),dict(params=self.enc.parameters(),lr=3e-4)])
        self.weights=None

    def text(self,s):
        ids=self.tok.encode(s,add_special_tokens=False)
        t=torch.tensor(ids)
        return self.q.get_input_embeddings()(t),t

    def loss(self,embs,labels):
        inputs=torch.cat(embs)
        targets=torch.cat(labels)
        hidden=self.q.model(inputs_embeds=inputs[None],use_cache=False).last_hidden_state[0,:-1]
        mask=targets[1:]!=-100
        return F.cross_entropy(self.q.lm_head(hidden[mask]),targets[1:][mask])

    def example(self,ex,masked=False,retrieval=False,shared_overview=None):
        folder=ROOT/"training-papers"/ex["group"]
        if self.weights is None:
            target=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32).requires_grad_(False)
            self.weights=dict(target.named_parameters())|dict(target.named_buffers())
        paper=Record(folder,self.weights,ex["step"],2**20,16000,120,1)
        embs=[]
        labels=[]
        def add_text(s,supervise=False):
            v,t=self.text(s)
            embs.append(v)
            labels.append(t if supervise else torch.full_like(t,-100))
        def add_numeric(arr):
            embs.append(arr)
            labels.append(torch.full((len(arr),),-100))
        def read(action):
            addr=action["address"]
            packets=paper.read(addr,action["start"],action["count"])
            embeds=[embed_read(addr[0],int(addr[1]=="args"),addr[2],start,v) for start,v in packets]
            return torch.stack(embeds),torch.cat([v for _,v in packets])
        if retrieval:
            act=dict(ex["actions"][1])
            act["count"]=1
            add_text("Retrieve the FP32 operand at coordinate "+json.dumps(act["address"])+" offset "+str(act["start"])+". Request it and report its value to four decimals.\n")
            add_text(json.dumps(act,separators=(",",":"))+"\n",True)
            embeddings,raw=read(act)
            add_numeric(embeddings)
            add_text(f"{float(raw[0]):.4f}\n",True)
        elif masked:
            # A strict operand-only view excludes every summary, alias and descendant.
            a,b=ex["actions"][1:3]
            x,values=read(a)
            w,weights=read(b)
            add_numeric(self.enc.overview({"activation":[values],"weight":[weights]}))
            add_text("Compute output coordinate zero of this linear projection from the activation and weight row. Round to four decimal places.\n")
            add_numeric(x)
            add_numeric(w)
            add_text(f"{float(values@weights):.4f}\n",True)
        else:
            if shared_overview is None:
                streams=streams_for(folder)
                public={k:v for k,v in streams.items() if k[0]=="weights" or k[0]<=ex["step"]}
                shared_overview=self.enc.overview(public)
            add_numeric(shared_overview)
            directory=[(n["id"],n["step"],n["scope"]) for n in paper.nodes if n["step"]==ex["step"] and n["op"]=="aten.linear.default" and n["scope"].endswith(("o_proj","down_proj"))]
            # Equal catalog for every candidate, with no highlighted verified site.
            add_text("Public projection index in layer order, attention then MLP: "+",".join(str(n) for n,_,_ in directory)+"\n")
            add_text("Investigate the report. Request evidence, propose an edit, predict its effects, and explain. Emit JSON actions.\n")
            for action in ex["actions"]:
                add_text(json.dumps(action,separators=(",",":"))+"\n",True)
                if action["op"]=="READ":
                    arr,_=read(action)
                    add_numeric(arr)
                elif action["op"]=="PARENTS":
                    add_text(json.dumps(paper.parents(action["address"]))+"\n")
        return self.loss(embs,labels)

    def save(self,path,extra):
        payload=dict(adapters={n:p.detach().clone() for n,p in self.q.named_parameters() if p.requires_grad},encoder=self.enc.state_dict(),**extra)
        tmp=path.with_suffix(".tmp")
        torch.save(payload,tmp)
        tmp.replace(path)

    def load(self,path):
        ck=torch.load(path,map_location="cpu",weights_only=True)
        with torch.no_grad():
            for n,p in self.q.named_parameters():
                if p.requires_grad:
                    p.copy_(ck["adapters"][n])
        self.enc.load_state_dict(ck["encoder"])
        return ck

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--updates",type=int,default=1)
    args=p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    demos=list(map(json.loads,(ROOT/"verified-demos.jsonl").read_text().splitlines()))
    manifest_hash=hashlib.sha256((ROOT/"split.json").read_bytes()+(ROOT/"transfer.json").read_bytes()).hexdigest()
    groups=defaultdict(list)
    for ex in demos:
        groups[ex["group"]].append(ex)
    runner=Interpreter()
    rng=random.Random(0)
    for stage in ["retrieval","masked","sft"]:
        for step in range(args.updates):
            runner.optimizer.zero_grad(set_to_none=True)
            logs=[]
            for i in range(8):
                group=sorted(groups)[(step*8+i)%len(groups)]
                ex=rng.choice(groups[group])
                loss=runner.example(ex,masked=stage=="masked",retrieval=stage=="retrieval")
                logs.append(float(loss.detach()))
                (loss/8).backward()
                del loss
            norm=torch.nn.utils.clip_grad_norm_(runner.adapters+list(runner.enc.parameters()),1,error_if_nonfinite=True)
            runner.optimizer.step()
            print(stage,step,"loss",sum(logs)/8,"gradient norm",float(norm),flush=True)
        runner.save(ROOT/(stage+".pt"),dict(split_hash=manifest_hash,stage=stage))
if __name__=="__main__":
    from screen import TRANSFER
    assert not TRANSFER, "transfer checkpoint excluded from training and tuning"
    main()
