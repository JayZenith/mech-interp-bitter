"""Frozen numerical encoder plus ridge probe with training-only features and labels."""
import json
import torch
from backward import streams_for
from screen import ROOT
from train import Interpreter

def vector(ctx,site,kind):
    summary=ctx.mean(0)
    extra=torch.tensor([site[0]/30,float(site[1]=="head"),site[2]/(9 if site[1]=="head" else 1536),float(kind=="suppress"),float(kind=="neutral"),1.0])
    return torch.cat([summary,extra])
if __name__=="__main__":
    from screen import TRANSFER
    assert not TRANSFER, "transfer checkpoint excluded from training and tuning"
    torch.set_num_threads(4)
    with torch.inference_mode():
        run=Interpreter()
        run.load(ROOT/"rl.pt")
        edits=[]
        for file in ("train-edits.jsonl","status-edits.jsonl"):
            edits.extend(map(json.loads,(ROOT/file).read_text().splitlines()))
        features=[]
        labels=[]
        for group in sorted({e["group"] for e in edits}):
            data=[e for e in edits if e["group"]==group]
            steps={e["step"] for e in data}
            assert len(steps)==1
            step=steps.pop()
            raw=streams_for(ROOT/"training-papers"/group)
            ctx=run.enc.overview({k:v for k,v in raw.items() if k[0]=="weights" or k[0]<=step})
            for e in data:
                features.append(vector(ctx,e["site"],e["edit"]))
                labels.append(e["base_margin"]-e["edited_margin"])
        x=torch.stack(features).double()
        y=torch.tensor(labels,dtype=torch.float64)
        mean=x.mean(0)
        sd=x.std(0).clamp_min(1e-4)
        x=(x-mean)/sd
        ridge=x.T@torch.linalg.solve(x@x.T+torch.eye(len(x),dtype=x.dtype),y-y.mean())
        torch.save(dict(mean=mean,sd=sd,ridge=ridge,bias=y.mean()),ROOT/"encoder-probe.pt")
