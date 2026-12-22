"""One full pass through verified demonstrations, eight examples per update."""
import json
import random
import torch
from backward import streams_for
from train import Interpreter
from screen import ROOT,TRANSFER

def fit():
    assert not TRANSFER
    torch.manual_seed(16)
    torch.set_num_threads(4)
    runner=Interpreter()
    state=runner.load(ROOT/"masked.pt")
    examples=list(map(json.loads,(ROOT/"verified-demos.jsonl").read_text().splitlines()))
    keys=sorted({(r["group"],r["step"]) for r in examples})
    rng=random.Random(16)
    rng.shuffle(keys)
    batches=[]
    for group,step in keys:
        rows=[e for e in examples if (e["group"],e["step"])==(group,step)]
        rng.shuffle(rows)
        assert len(rows)%8==0
        batches.extend((group,step,rows[i:i+8]) for i in range(0,len(rows),8))
    rng.shuffle(batches)
    for idx,(group,step,rows) in enumerate(batches):
        runner.optimizer.zero_grad(set_to_none=True)
        streams=streams_for(ROOT/"training-papers"/group)
        origin=runner.enc.overview({k:v for k,v in streams.items() if k[0]=="weights" or k[0]<=step})
        leaf=origin.detach().requires_grad_(True)
        losses=[]
        for ex in rows:
            loss=runner.example(ex,shared_overview=leaf)
            losses.append(float(loss.detach()))
            (loss/8).backward()
            del loss
        origin.backward(leaf.grad)
        torch.nn.utils.clip_grad_norm_(runner.adapters+list(runner.enc.parameters()),1,error_if_nonfinite=True)
        runner.optimizer.step()
        del leaf,origin,streams
        with (ROOT/"full-sft.jsonl").open("a") as f:
            f.write(json.dumps(dict(update=idx+1,group=group,loss=sum(losses)/8))+"\n")
    runner.save(ROOT/"sft.pt",dict(stage="sft",examples=len(examples),updates=len(batches),split_hash=state["split_hash"]))
    (ROOT/"full-sft.done").write_text(str(len(examples)))
if __name__=="__main__":
    fit()
