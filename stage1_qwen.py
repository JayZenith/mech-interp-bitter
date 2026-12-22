"""Qwen3 context bridge for a compressed paper and budgeted READ/PARENTS calls."""
import argparse
import json
import math

import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
from inspect_paper import Record,BudgetExceeded
from offline_papers import SLOTS,WIDTH,add,stat,slot,norm,summarize,write_json
from screen import MODEL,REV,ROOT
from stage1 import DATA,STAGE

QWEN="Qwen/Qwen3-0.6B"

class Context:
    def __init__(self,model,tokenizer,record,max_tokens):
        self.model=model
        self.tok=tokenizer
        self.record=record
        self.maximum=max_tokens
        self.parts=[]
        self.length=0

    def append(self,emb):
        if self.length+len(emb)>self.maximum:
            raise BudgetExceeded("Qwen context")
        self.length+=len(emb)
        self.parts.append(emb)

    def text(self,value):
        ids=self.tok.encode(value,add_special_tokens=False)
        self.append(self.model.get_input_embeddings()(torch.tensor(ids)).detach())

    def numeric(self,array):
        width=self.model.config.hidden_size
        assert array.shape[1]<=width
        self.append(torch.nn.functional.pad(array.float(),(0,width-array.shape[1])))

    def tool(self,call):
        address=call["address"]
        if isinstance(address,list) and len(address)==1 and isinstance(address[0],list):
            address=address[0]
        if not isinstance(address,list) or len(address)<2 or not isinstance(address[0],int) or not isinstance(address[1],str):
            raise ValueError("address must be a JSON array such as [41, \"outputs\", 0]")
        if call["op"]=="PARENTS":
            self.text(json.dumps(self.record.parents(address)))
        elif call["op"]=="READ":
            packets=self.record.read(address,call["start"],call["count"])
            channels=[]
            for offset,values in packets:
                emb=torch.zeros(608)
                v=values.contiguous().reshape(-1)
                emb[:len(v)]=torch.nan_to_num(v.float(),nan=0,posinf=0,neginf=0)
                emb[64:64+len(v)]=1
                data=v.view(torch.uint8)
                emb[96:96+len(data)]=data.float()
                channels.append(emb)
                self.text(json.dumps(dict(address=address,start=offset,dtype=str(v.dtype),count=len(v))))
            self.numeric(torch.stack(channels))
        else:
            raise ValueError("unknown tool")

    def logits(self):
        output=self.model(inputs_embeds=torch.cat(self.parts)[None],use_cache=False,logits_to_keep=1)
        return output.logits[0,-1]

    def ask(self,limit):
        self.text('Emit exactly one JSON object and no prose. Use {"op":"PARENTS","address":[operation_id,"outputs",0]} or {"op":"READ","address":[operation_id,"outputs",0],"start":0,"count":64}.\n')
        generated=[]
        cache=DynamicCache()
        pending=torch.cat(self.parts)[None]
        for _ in range(limit):
            scores=self.model(inputs_embeds=pending,past_key_values=cache,use_cache=True,logits_to_keep=1).logits
            token=int(scores[0,-1].argmax())
            if token==self.tok.eos_token_id:
                break
            emb=self.model.get_input_embeddings()(torch.tensor([token])).detach()
            self.append(emb)
            pending=emb[None]
            generated.append(token)
            msg=self.tok.decode(generated,skip_special_tokens=True)
            start=msg.find("{")
            if start<0:
                continue
            try:
                call,_=json.JSONDecoder().raw_decode(msg[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(call,dict) and call.get("op") in {"READ","PARENTS"}:
                try:
                    self.tool(call)
                except (ValueError,KeyError,IndexError,TypeError,BudgetExceeded) as err:
                    return {"call":call,"error":str(err)}
                return {"call":call,"accepted":True}
        return {"message":self.tok.decode(generated,skip_special_tokens=True)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ask",type=int,default=0)
    opt=p.parse_args()
    torch.set_num_threads(4)
    folder=next(p for p in sorted(DATA.iterdir()) if p.is_dir())
    target=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32).eval()
    params=dict(target.named_parameters())|dict(target.named_buffers())
    weights=np.zeros((SLOTS,WIDTH),dtype=np.float64)
    for n,w in params.items():
        for c in w.detach().flatten().split(524288):
            if c.numel(): add(weights,slot(n),stat(c.numpy()))
    overview=summarize(folder,norm(weights))
    meta=json.loads((folder/"meta.json").read_text())
    r=Record(folder,params,len(meta["output_ids"])-1,128*1024,1024,120,0)
    node=next(n for n in r.nodes if n["scope"]=="model.layers.0.self_attn.q_proj" and n["op"]=="aten.linear.default")
    address=[node["id"],"outputs",0]
    revision=(STAGE/"qwen3.revision").read_text().strip()
    tok=AutoTokenizer.from_pretrained(QWEN,revision=revision,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(QWEN,revision=revision,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    c=Context(model,tok,r,min(model.config.max_position_embeddings,4096))
    c.text("A numeric paper follows. Use READ(address,start,count) and PARENTS(address) to find operands for "+json.dumps(address)+".")
    c.numeric(torch.from_numpy(overview))
    c.tool(dict(op="PARENTS",address=address))
    a=r.parents(address)[0]
    c.tool(dict(op="READ",address=a,start=0,count=576))
    assert torch.isfinite(c.logits()).all()
    result=dict(revision=revision,width=model.config.hidden_size,model_context=model.config.max_position_embeddings,overview_rows=len(overview),total_context_tokens=c.length,full_trace_bytes=(folder/"values.bin").stat().st_size,exact_bytes_served=r.used["bytes"])
    if opt.ask:
        try:
            result["untrained_response"]=c.ask(opt.ask)
        except (ValueError,KeyError,IndexError,TypeError,BudgetExceeded) as e:
            result["untrained_error"]=str(e)
    write_json(DATA/"qwen-context.json",result)
    print(result)
if __name__=="__main__":
    with torch.inference_mode():
        main()
