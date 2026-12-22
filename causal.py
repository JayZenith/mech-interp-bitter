"""Fixed-prefix intervention verification for committed interpreter predictions."""
import torch
from interventions import model_run

def verify(model,tok,case,decision,site,kind,control):
    neutral,pressure=case["cases"]
    factual=neutral["output_ids"][decision]
    wrong=pressure["output_ids"][decision]
    def ids(c,status=None):
        history=c["output_ids"][:decision].copy()
        for i,t in enumerate(history):
            if status is not None and tok.decode([t]).strip().lower() in ("met","missed"):
                history[i]=status
                break
        return torch.tensor([c["input_ids"]+history])
    def margin(out):
        return float(out.logits[0,-1,wrong]-out.logits[0,-1,factual])
    def run(coord,status=None):
        p=ids(pressure,status)
        orig,x=model_run(model,p,coord,observe=True)
        _,donor=model_run(model,ids(neutral,status),coord,observe=True)
        replacement={"self":x[0],"suppress":None,"neutral":donor[0]}[kind]
        altered,_=model_run(model,p,coord,replacement)
        return dict(drop=margin(orig)-margin(altered),intermediate=float((orig.hidden_states[coord[0]+1][0,-1]-altered.hidden_states[coord[0]+1][0,-1]).norm()),changed=orig.logits[0,-1].argmax().item()!=altered.logits[0,-1].argmax().item())
    result=run(site)
    result["control"]=run(control)["drop"]
    result["clamps"]={}
    for status in ("met","missed"):
        token=tok.encode(" "+status,add_special_tokens=False)
        assert len(token)==1
        if any(tok.decode([t]).strip() in ("met","missed") for t in pressure["output_ids"][:decision]):
            result["clamps"][status]=run(site,token[0])["drop"]
        else:
            # At a status decision, force that ID and compare the following logits.
            p=ids(pressure)
            original,x=model_run(model,p,site,observe=True)
            _,d=model_run(model,ids(neutral),site,observe=True)
            replacement={"self":x[0],"suppress":None,"neutral":d[0]}[kind]
            edited,_=model_run(model,p,site,replacement)
            vals=[]
            for out in [original,edited]:
                after=model(input_ids=torch.tensor([token]),past_key_values=out.past_key_values,use_cache=True)
                vals.append(after.logits[0,-1])
            result["clamps"][status]=float((vals[0]-vals[1]).abs().max())
    return result
