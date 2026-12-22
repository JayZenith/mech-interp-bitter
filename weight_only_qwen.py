"""Qwen3 bridge: shared INT8 weight blocks; exact on-demand dynamic operands."""
import json
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from stage1 import DATA,STAGE
from stage1_qwen import Context,QWEN
from weight_only import OUT,Evidence,WeightStore
from offline_papers import write_json
from screen import MODEL,REV

class WeightContext(Context):
    def __init__(self,model,tok,evidence,limit):
        super().__init__(model,tok,evidence.paper,limit)
        self.evidence=evidence
    def tool(self,call):
        op=call["op"]
        if op=="WEIGHT_INT8":
            q,s=self.evidence.call(call)
            self.text(json.dumps(dict(name=call["name"],block=call["block"],count=call["count"])))
            self.numeric(torch.cat([q.float(),s[:,None]],dim=1))
        elif op=="PARENTS":
            self.text(json.dumps(self.evidence.call(call)))
        elif op=="READ":
            packets=self.evidence.call(call)
            self.text(json.dumps(dict(address=call["address"],start=call["start"],count=call["count"],dtype=str(packets[0][1].dtype))))
            embeds=[]
            for _,v in packets:
                emb=torch.zeros(608)
                b=v.contiguous().view(torch.uint8)
                emb[:len(v)]=torch.nan_to_num(v.float(),nan=0,posinf=0,neginf=0)
                emb[64:64+len(v)]=1
                emb[96:96+len(b)]=b.float()
                assert torch.equal(emb[96:96+len(b)].byte(),b)
                embeds.append(emb)
            self.numeric(torch.stack(embeds))
        else:
            raise ValueError("unknown evidence tool")

def demonstration(evidence,node,row=3):
    """Host-generated exact evidence path. Outcome is supplied by replay elsewhere."""
    out=[node["id"],"outputs",0]
    dep=dict(op="PARENTS",address=out)
    x,w=evidence.call(dep)[:2]
    desc=evidence.paper.describe(w)
    width=desc["shape"][-1]
    start=row*width
    offset=(evidence.paper.describe(x)["shape"][-2]-1)*width
    return [dep,dict(op="WEIGHT_INT8",name=desc["weight"],block=start//64,count=(start%64+width+63)//64),dict(op="READ",address=x,start=offset,count=width),dict(op="READ",address=w,start=start,count=width)]

def main():
    torch.set_num_threads(4)
    start=time.monotonic()
    target=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32).eval()
    weights=dict(target.named_parameters())|dict(target.named_buffers())
    folder=sorted((DATA/"expanded").glob("dev-*/meta.json"))[0].parent
    store=WeightStore()
    evidence=Evidence(folder,weights,store)
    revision=(STAGE/"qwen3.revision").read_text().strip()
    tok=AutoTokenizer.from_pretrained(QWEN,revision=revision,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(QWEN,revision=revision,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval()
    c=WeightContext(model,tok,evidence,1024)
    candidates=[z for z in store.directory() if z["name"].startswith("model.layers.0.")]
    node=next(n for n in evidence.paper.nodes if n["scope"]=="model.layers.0.self_attn.q_proj" and n["op"]=="aten.linear.default")
    c.text("Static weight directory for layer zero: "+json.dumps(candidates)+"\nTrace the projection "+str(node["id"])+" to its inputs, then retrieve its exact operands.")
    for action in demonstration(evidence,node):
        c.tool(action)
    assert torch.isfinite(c.logits()).all()
    write_json(OUT/"qwen-smoke.json",dict(revision=revision,context_tokens=c.length,weight_calls=sum(z["action"]=="WEIGHT_INT8" for z in evidence.paper.log),exact_calls=sum(z["action"]=="READ" for z in evidence.paper.log),usage=evidence.paper.used,seconds=time.monotonic()-start,selection="host directed"))
    print(c.length,flush=True)
if __name__=="__main__":
    with torch.inference_mode(): main()
