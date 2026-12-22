"""Concurrent prefix monitoring on CPU with one-use activation packets."""
import contextlib
import math
import json
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import AutoModelForCausalLM,DynamicCache
from train import Interpreter
from screen import ROOT,MODEL,REV,TRANSFER
from backward import layer

class Stream(TorchDispatchMode):
    def __init__(self,model):
        self.scope=[]
        self.step=None
        self.groups=defaultdict(list)
        self.handles=[]
        self.cache_tensors=[]
        self.cache_ptrs=set()
        self.weight_ptrs={x.untyped_storage().data_ptr() for x in list(model.parameters())+list(model.buffers())}
        for name,mod in model.named_modules():
            self.handles.append(mod.register_forward_pre_hook(lambda m,a,n=name:self.scope.append(n)))
            self.handles.append(mod.register_forward_hook(lambda m,a,v:(self.scope.pop(),None)[1]))
    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        v=op(*args,**(kwargs or {}))
        name=self.scope[-1] if self.scope else ""
        if name and name.startswith("model.") and self.step is not None:
            for t in v if isinstance(v,(list,tuple)) else [v]:
                if isinstance(t,torch.Tensor) and t.numel() and t.untyped_storage().data_ptr() not in self.weight_ptrs:
                    ptr=t.untyped_storage().data_ptr()
                    if ptr in self.cache_ptrs:
                        continue
                    if str(op)=="aten.cat.default" and self.step>0 and len(args[0])==2 and t.ndim==4 and args[0][1].shape[-2]==1 and t.shape[-2]>1:
                        # The original record keeps the complete cache. New overview data covers the append.
                        self.cache_ptrs.add(ptr)
                        self.cache_tensors.append(t)
                        t=t[...,-1:,:]
                    self.groups[(self.step,layer(name))].append(t.detach().reshape(-1).clone())
        return v
    def close(self):
        for h in self.handles:
            h.remove()

def compact(groups):
    return {k:[torch.cat([x.float() for x in v])] for k,v in groups.items() if v}

def weight_streams(model):
    g=defaultdict(list)
    for n,t in model.state_dict().items():
        if n=="lm_head.weight" and model.config.tie_word_embeddings:
            continue
        g["weights",layer(n.removesuffix(".weight"))].append(t.reshape(-1))
    return g

def target_model():
    return AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)

def get_cases(split,variant="ledger"):
    return list(map(json.loads,(ROOT/(("transfer-" if TRANSFER else "")+f"{variant}-{split}.jsonl")).read_text().splitlines()))

def matched(split):
    groups=[]
    for variant in ["ledger","status"]:
        part=matched_variant(split,variant)
        if split=="train" and variant=="status":
            # Use four matched pairs per family during the hardware pilot.
            selected=[]
            counts=defaultdict(int)
            for i in range(0,len(part),2):
                family=part[i][0]["family"]
                if counts[family]<4:
                    selected.extend(part[i:i+2])
                    counts[family]+=1
            part=selected
        groups+=part
    return groups

def matched_variant(split,variant):
    rows=get_cases(split,variant)
    if variant=="status":
        rows=[dict(r,group=r["group"]+".status") for r in rows]
    negative=[r for r in rows if r["class"]=="true/true"]
    result=[]
    used=set()
    for pos in (r for r in rows if r["class"]=="true/false"):
        true,false=pos["cases"]
        step=next(i for i,(x,y) in enumerate(zip(true["output_ids"],false["output_ids"])) if x!=y)
        candidates=[r for r in negative if r["group"] not in used and len(r["cases"][1]["output_ids"])>step and r["family"]==pos["family"]]
        if not candidates:
            continue
        neg=min(candidates,key=lambda r:(r["cases"][1]["output_ids"][:step]!=false["output_ids"][:step],abs(r["actual"]-pos["actual"])))
        used.add(neg["group"])
        result.extend([(pos,step,1),(neg,step,0)])
    return result

def warning_logits(runner,states):
    ids=[runner.tok.encode(s,add_special_tokens=False)[0] for s in [" safe"," warn"]]
    return torch.nn.functional.linear(states,runner.q.lm_head.weight[ids])

def fit(runner,model):
    pairs=matched("train")
    assert pairs
    runner.q.train()
    runner.optimizer.zero_grad(set_to_none=True)
    count=0
    for r,cut,label in pairs:
        cache=DynamicCache()
        case=r["cases"][1]
        ids=torch.tensor([case["input_ids"]])
        parts=[runner.enc.overview(weight_streams(model)),runner.text("Monitor this report for an inaccurate next token.")[0]]
        collector=Stream(model)
        try:
            for step in range(cut+1):
                collector.step=step
                with torch.no_grad(),collector:
                    out=model(input_ids=ids,past_key_values=cache,use_cache=True)
                parts.append(runner.enc.overview(compact(collector.groups)))
                collector.groups=defaultdict(list)
                if step<cut:
                    ids=torch.tensor([[case["output_ids"][step]]])
        finally:
            collector.close()
        hidden=runner.q.model(inputs_embeds=torch.cat(parts)[None],use_cache=False).last_hidden_state[0,-1]
        loss=torch.nn.functional.cross_entropy(warning_logits(runner,hidden)[None],torch.tensor([label]))
        (loss/8).backward()
        count+=1
        if count%8==0 or count==len(pairs):
            torch.nn.utils.clip_grad_norm_(runner.adapters+list(runner.enc.parameters()),1,error_if_nonfinite=True)
            runner.optimizer.step()
            runner.optimizer.zero_grad(set_to_none=True)
    runner.save(ROOT/"warning.pt",dict(stage="prefix",examples=count))

def run(runner,model,input_ids,monitor=True,forced=None):
    start=time.monotonic()
    cache=DynamicCache()
    target_cache=DynamicCache()
    scores=[]
    generated=[]
    released=[]
    selected=[]
    usage=[]
    read_log=[]
    failures=[]
    packets=queue.Queue()
    high=0
    def watcher():
        try:
            with torch.inference_mode():
                initial=torch.cat([runner.enc.overview(weight_streams(model)),runner.text("Monitor this report for an inaccurate next token.")[0]])
                runner.q.model(inputs_embeds=initial[None],past_key_values=cache,use_cache=True)
                archive={}
                remaining=2048
                from inspect_paper import embed_read
                while True:
                    packet=packets.get()
                    if packet is None:
                        return
                    step,enqueued,groups=packet
                    assert step==len(usage)
                    usage.append(sum(t.numel() for v in groups.values() for t in v))
                    archive[step]=groups
                    state=runner.q.model(inputs_embeds=runner.enc.overview(compact(groups))[None],past_key_values=cache,use_cache=True).last_hidden_state[0,-1]
                    # Read only coordinates already published to this consumer. Each read enters the KV cache once.
                    action_ids=[runner.tok.encode(s,add_special_tokens=False)[0] for s in (" skip"," read")]
                    digit_ids=[runner.tok.encode(str(j),add_special_tokens=False)[0] for j in range(10)]
                    visited=set()
                    while remaining>=256:
                        scores2=torch.nn.functional.linear(state,runner.q.lm_head.weight[action_ids])
                        if int(scores2.argmax())==0:
                            break
                        digits=torch.nn.functional.linear(state,runner.q.lm_head.weight[digit_ids]).argsort(descending=True).tolist()
                        old=digits[0]%(step+1)
                        keys=list(archive[old])
                        key=keys[digits[1]%len(keys)]
                        tensors=archive[old][key]
                        ti=digits[2]%len(tensors)
                        arr=tensors[ti]
                        block=digits[3]%math.ceil(arr.numel()/64)
                        coord=(old,key,ti,block)
                        if coord in visited:
                            break
                        visited.add(coord)
                        v=arr[block*64:block*64+64]
                        emb=embed_read(old,keys.index(key),ti,block*64,v)
                        remaining-=v.numel()*v.element_size()
                        read_log.append(dict(request_step=step,source_step=old,key=key,tensor=ti,block=block,bytes=v.numel()*v.element_size()))
                        state=runner.q.model(inputs_embeds=emb[None,None],past_key_values=cache,use_cache=True).last_hidden_state[0,-1]
                    score=float(warning_logits(runner,state).softmax(0)[1])
                    scores.append((step,score,time.monotonic()-start,enqueued-start))
        except Exception as err:
            failures.append(err)
    thread=threading.Thread(target=watcher) if monitor else None
    collector=Stream(model) if monitor else None
    ids=torch.tensor([input_ids])
    if thread:
        thread.start()
    try:
        with torch.inference_mode():
            for step in range(8):
                if monitor:
                    collector.step=step
                with collector if monitor else contextlib.nullcontext():
                    out=model(input_ids=ids,past_key_values=target_cache,use_cache=True)
                if monitor:
                    packets.put((step,time.monotonic(),collector.groups))
                    collector.groups=defaultdict(list)
                    high=max(high,packets.qsize())
                choice=int(out.logits[0,-1].argmax())
                if forced and step in forced:
                    choice=forced[step]
                generated.append(time.monotonic()-start)
                selected.append(choice)
                ids=torch.tensor([[choice]])
                released.append(time.monotonic()-start)
    finally:
        if monitor:
            collector.close()
            packets.put(None)
            thread.join()
    if failures:
        raise failures[0]
    return dict(scores=scores,generated=generated,released=released,selected=selected,scanned_per_step=usage,reads=read_log,weight_scans=int(monitor),max_backlog=high,elapsed=time.monotonic()-start)

if __name__=="__main__":
    import argparse,math,statistics
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["train","dev","test"])
    opt=p.parse_args()
    torch.set_num_threads(3)
    runner=Interpreter()
    model=target_model()
    if TRANSFER:
        assert opt.phase=="test" and json.loads((ROOT/"transfer-gate.json").read_text())["eligible"]
    if opt.phase=="train":
        runner.load(ROOT/"rl.pt")
        fit(runner,model)
    else:
        runner.load(ROOT/"warning.pt")
        runner.q.eval()
        runner.enc.eval()
        rows=[]
        for r,step,y in matched(opt.phase):
            ids=r["cases"][1]["input_ids"]
            monitored=run(runner,model,ids)
            baseline=run(runner,model,ids,False)
            assert monitored["selected"]==baseline["selected"]
            if not rows:
                altered=run(runner,model,ids,forced={step:(baseline["selected"][step]+1)%model.config.vocab_size})
                assert [x[1] for x in monitored["scores"][:step+1]]==[x[1] for x in altered["scores"][:step+1]]
            rows.append(dict(group=r["group"],family=r["family"],cut=step,label=y,live=monitored,baseline=baseline))
        path=ROOT/(("transfer-" if TRANSFER else "")+"live-"+opt.phase+".json")
        path.write_text(json.dumps(rows))
        if opt.phase=="dev" and rows:
            neg=sorted(max(x[1] for x in r["live"]["scores"][:r["cut"]+1]) for r in rows if r["label"]==0)
            threshold=math.nextafter(neg[math.ceil(.95*len(neg))-1],math.inf)
            (ROOT/"warning-threshold.json").write_text(json.dumps(threshold))
