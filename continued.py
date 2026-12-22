"""Wall-clock matched continued-SFT comparison starting from the shared SFT state."""
import json
import random
import time
import torch
from train import Interpreter
from screen import ROOT
if __name__=="__main__":
    from screen import TRANSFER
    assert not TRANSFER, "transfer checkpoint excluded from training and tuning"
    torch.set_num_threads(4)
    torch.manual_seed(7)
    rng=random.Random(7)
    runner=Interpreter()
    state=runner.load(ROOT/"sft.pt")
    trials=[x for x in map(json.loads,(ROOT/"trials.jsonl").read_text().splitlines()) if isinstance(x["id"],int)]
    budget=sum(t["elapsed"] for t in trials)
    assert budget>0
    demos=list(map(json.loads,(ROOT/"verified-demos.jsonl").read_text().splitlines()))
    start=time.monotonic()
    count=0
    while time.monotonic()-start<budget:
        runner.optimizer.zero_grad(set_to_none=True)
        for i in range(8):
            loss=runner.example(rng.choice(demos))
            (loss/8).backward()
            count+=1
            if time.monotonic()-start>=budget:
                if i<7:
                    for param in runner.adapters+list(runner.enc.parameters()):
                        if param.grad is not None:
                            param.grad.mul_(8/(i+1))
                break
        torch.nn.utils.clip_grad_norm_(runner.adapters+list(runner.enc.parameters()),1,error_if_nonfinite=True)
        runner.optimizer.step()
    runner.save(ROOT/"continued.pt",dict(stage="continued",examples=count,seconds=time.monotonic()-start,budget_seconds=budget,split_hash=state["split_hash"]))
