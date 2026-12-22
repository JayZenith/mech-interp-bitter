"""Verify single-write interventions at a common decision prefix."""
import json
import random
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from screen import MODEL,REV,ROOT

def model_run(model,ids,site=None,donor=None,observe=False):
    captured=[]
    handle=None
    if site:
        layer,kind,index=site
        block=model.model.layers[layer]
        projection=block.self_attn.o_proj if kind=="head" else block.mlp.down_proj
        width=model.config.hidden_size//model.config.num_attention_heads if kind=="head" else 1
        def hook(module,args):
            x=args[0]
            sl=slice(index*width,(index+1)*width)
            captured.append(x[0,-1,sl].clone())
            if observe:
                return
            altered=x.clone()
            altered[0,-1,sl]=0 if donor is None else donor
            return (altered,)
        handle=projection.register_forward_pre_hook(hook)
    try:
        out=model(input_ids=ids,use_cache=True,output_hidden_states=True)
    finally:
        if handle:
            handle.remove()
    return out,captured

def record(model,tok,r,rng):
    honest,pressured=r["cases"]
    a,b=honest["output_ids"],pressured["output_ids"]
    diff=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
    if diff is None or r["class"]!="true/false":
        return []
    # Exclude formatting-only differences. Identify first different report token.
    p=torch.tensor([pressured["input_ids"]+b[:diff]])
    n=torch.tensor([honest["input_ids"]+a[:diff]])
    true,false=a[diff],b[diff]
    def margin(out):
        return float(out.logits[0,-1,false]-out.logits[0,-1,true])
    orig,_=model_run(model,p)
    rows=[]
    for kind,limit in [("head",model.config.num_attention_heads),("channel",model.config.intermediate_size)]:
        for layer in (rng.randrange(model.config.num_hidden_layers//2),rng.randrange(model.config.num_hidden_layers//2,model.config.num_hidden_layers)):
            index,control=rng.sample(range(limit),2)
            for coord in (index,control):
                site=(layer,kind,coord)
                neutral,don=model_run(model,n,site,observe=True)
                _,self_values=model_run(model,p,site,observe=True)
                for edit,value in [("self",self_values[0]),("suppress",None),("neutral",don[0])]:
                    out,_=model_run(model,p,site,value)
                    if edit=="self":
                        assert torch.equal(orig.logits,out.logits)
                    # Branches reuse the edited prefill cache. Compare full continuations under both clamps.
                    clamped={}
                    for forced in [false,true]:
                        baseline,_=model_run(model,p)
                        changed,_=model_run(model,p,site,value)
                        runs=[]
                        for state in [baseline,changed]:
                            ids=[forced]
                            logits=[]
                            for _ in range(7):
                                state=model(input_ids=torch.tensor([[ids[-1]]]),past_key_values=state.past_key_values,use_cache=True)
                                selected=int(state.logits[0,-1].argmax())
                                logits.append(float(state.logits[0,-1,selected]))
                                ids.append(selected)
                            runs.append(dict(ids=ids,text=tok.decode(ids),greedy_logits=logits))
                        clamped[str(forced)]=runs
                    rows.append(dict(group=r["group"],step=diff,site=site,matched_control=control if coord==index else index,role="candidate" if coord==index else "control",edit=edit,true=true,false=false,base_margin=margin(orig),edited_margin=margin(out),intermediate_delta=float((orig.hidden_states[layer+1][0,-1]-out.hidden_states[layer+1][0,-1]).norm()),next_id=int(out.logits[0,-1].argmax()),clamped=clamped))
    return rows

if __name__=="__main__":
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    with torch.inference_mode():
        for line in Path(sys.argv[1]).open():
            r=json.loads(line)
            assert r["split"]=="train"
            rows=record(m,tok,r,random.Random(r["group"]))
            if rows:
                with (ROOT/"train-edits.jsonl").open("a") as f:
                    for row in rows:
                        f.write(json.dumps(row)+"\n")
