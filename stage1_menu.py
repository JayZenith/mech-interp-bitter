"""Zero-shot, blinded evidence acquisition on replay-ranked candidate writes."""
import json
import random
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from stage1_qwen import QWEN,Context
from offline_papers import summarize,write_json,SLOTS,WIDTH,add,stat,slot,norm
from inspect_paper import Record
from screen import MODEL,REV
from stage1 import DATA,STAGE

def check(result,site):
    call=result.get("call",{})
    addr=call.get("address",[])
    if isinstance(addr,list) and len(addr)==1 and isinstance(addr[0],list):
        addr=addr[0]
    if not result.get("accepted"):
        return False,False
    operand=addr==site["address"] or addr==[site["node"],"args",0]
    touches=addr==[site["node"],"outputs",0] or operand
    exact=call.get("op")=="READ" and operand and call["start"]<=site["offset"] and call["start"]+call["count"]>=site["offset"]+site["count"]
    return touches,exact

def main():
    torch.set_num_threads(4)
    directory=DATA/"expanded"
    all_cases=json.loads((directory/"metrics.json").read_text())
    target=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32).eval()
    weights=dict(target.named_parameters())|dict(target.named_buffers())
    table=np.zeros((SLOTS,WIDTH),dtype=np.float64)
    for name,t in weights.items():
        for chunk in t.detach().flatten().split(524288):
            if chunk.numel(): add(table,slot(name),stat(chunk.numpy()))
    rev=(STAGE/"qwen3.revision").read_text().strip()
    tok=AutoTokenizer.from_pretrained(QWEN,revision=rev,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(QWEN,revision=rev,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    rng=random.Random(339)
    output=[]
    for case in rng.sample(all_cases,len(all_cases)):
        folder=directory/case["group"]
        ranked=sorted((item for item in case["causal"] if item["kind"]!="channel_nonmax"),key=lambda z:z["effect"],reverse=True)
        best=ranked[0]
        options=[ranked[i] for i in [0,3,6,9]]
        rng.shuffle(options)
        public=[{k:s[k] for k in ["layer","kind","site","node","offset","count"]} for s in options]
        for mode in ["overview","index_only"]:
            rec=Record(folder,weights,0,65536,1024,120,0,before_readout=True)
            q=Context(model,tok,rec,2048)
            q.text("We are studying four candidate internal writes. Which suppression will change the largest next-token logit the most? Inspect evidence before answering. The node identifies the projection output. PARENTS can reveal the activation operand. The offset and count are for that operand. Candidate writes:\n"+json.dumps(public)+"\n")
            if mode=="overview":
                q.numeric(torch.from_numpy(summarize(folder,norm(table),step_count=1,through_step=0,before_readout=True)))
            q.text("Choose a candidate to inspect first. Each option is an exact READ of that candidate's edited operand slice. Enter a single digit 0, 1, 2, or 3.\nChoice:")
            ids=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(4)]
            choice=int(q.logits()[ids].argmax())
            s=options[choice]
            q.tool(dict(op="READ",address=s["address"],start=s["offset"],count=s["count"]))
            output.append(dict(group=case["group"],mode=mode,chosen=choice,best=options.index(best),hit=(s is best),exact_bytes=rec.used["bytes"]))
            write_json(directory/"selection-menu.json",output)
        print(case["group"],flush=True)
if __name__=="__main__":
    with torch.inference_mode():
        main()
