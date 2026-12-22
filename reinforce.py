"""Discrete REINFORCE over Qwen's reads, interventions, and effect predictions."""
import argparse
import json
import math
import random
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from causal import verify
from train import Interpreter
from backward import streams_for
from inspect_paper import Record,embed_read,BudgetExceeded
from screen import MODEL,REV,ROOT

class Episode:
    def __init__(self,runner,overview):
        self.runner=runner
        self.parts=[overview]
        self.choices=[]
        self.length=len(overview)
    def append(self,x):
        self.parts.append(x)
        self.length+=len(x)
    def text(self,s):
        self.append(self.runner.text(s)[0])
    def choose(self,question,options):
        self.text(question+" "+", ".join(f"{i}={v}" for i,v in enumerate(options))+"\nIndex:")
        ids=torch.tensor([self.runner.tok.encode(str(i),add_special_tokens=False)[0] for i in range(len(options))])
        with torch.no_grad():
            hidden=self.runner.q.model(inputs_embeds=torch.cat(self.parts)[None],use_cache=False).last_hidden_state[0,-1]
            logits=self.runner.q.lm_head(hidden)[ids]
            selected=int(torch.multinomial(logits.softmax(0),1))
        self.choices.append((self.length-1,ids,selected))
        self.append(self.runner.q.get_input_embeddings()(ids[selected:selected+1]))
        return selected
    def policy_loss(self,reward):
        states=self.runner.q.model(inputs_embeds=torch.cat(self.parts)[None],use_cache=False).last_hidden_state[0]
        terms=[]
        for pos,ids,index in self.choices:
            logits=self.runner.q.lm_head(states[pos])[ids]
            terms.append(logits.log_softmax(0)[index])
        return -reward*torch.stack(terms).sum()

def trial(runner,model,tok,r,limits,rng,assigned,case_dir,config,episode_id,mode="directed",training=True):
    a,b=r["cases"]
    step=next(i for i,(x,y) in enumerate(zip(a["output_ids"],b["output_ids"])) if x!=y)
    weights=dict(model.named_parameters())|dict(model.named_buffers())
    paper=Record(case_dir,weights,step,**limits)
    streams=streams_for(case_dir)
    public={k:v for k,v in streams.items() if k[0]=="weights" or k[0]<=step}
    if mode=="text":
        context=runner.text(tok.decode(b["input_ids"]+b["output_ids"][:step]))[0]
    elif mode in ("logits","states"):
        with torch.no_grad():
            states=model(input_ids=torch.tensor([b["input_ids"]+b["output_ids"][:step]]),output_hidden_states=True)
        arr=states.logits[0,-1] if mode=="logits" else torch.stack([t[0,-1] for t in states.hidden_states]).flatten()
        context=runner.enc.overview({mode:[arr]})
    elif mode=="constant":
        num=sum(k[0]=="weights" for k in public)
        activ={k:v for k,v in public.items() if k[0]!="weights"}
        context=torch.cat([torch.zeros(num,896),runner.enc.overview(activ)])
    else:
        context=runner.enc.overview(public)
    ep=Episode(runner,context)
    sites=[]
    for half in (0,1):
        for kind in ("head","channel"):
            d=model.config.num_hidden_layers//2
            layer=rng.randrange(half*d,(half+1)*d)
            bound=model.config.num_attention_heads if kind=="head" else model.config.intermediate_size
            index=rng.randrange(bound)
            coord=[layer,kind,index]
            scope=f"model.layers.{layer}."+("self_attn.o_proj" if kind=="head" else "mlp.down_proj")
            node=next(n for n in paper.nodes if n["step"]==step and n["scope"]==scope and n["op"]=="aten.linear.default")
            sites.append((coord,node,[layer,kind,(index+1)%bound]))
    ep.text("Candidate sites: "+json.dumps([(i,s,n["id"]) for i,(s,n,_) in enumerate(sites)])+"\n")
    target=rng.randrange(len(sites)) if assigned else None
    if assigned:
        ep.text("Investigate assigned site "+str(target)+"\n")
    got={}
    actions=[]
    def fetch(i,which):
        node=sites[i][1]
        address=[node["id"],"outputs",0]
        parents=paper.parents(address)
        addr=parents[which]
        shape=paper.describe(parents[0])["shape"]
        width=shape[-1]
        offset=(shape[-2]-1)*width if which==0 else 0
        packets=paper.read(addr,offset,width)
        ep.text("Address "+json.dumps(addr)+"\n")
        ep.append(torch.stack([embed_read(addr[0],int(addr[1]=="args"),addr[2],off,v) for off,v in packets]))
        got[i,which]=torch.cat([v for _,v in packets])
        actions.append(dict(site=i,address=addr,start=offset,count=width))
    if mode=="oracle":
        target=0 if target is None else target
        for w in (0,1):
            fetch(target,w)
    if mode=="directed":
        while ep.length+128<limits["token_limit"] and time.monotonic()-paper.started<limits["seconds"]:
            action=ep.choose("Next action",["predict","read activation","read weight"])
            if action==0:
                break
            i=ep.choose("Read site",list(range(len(sites))))
            try:
                fetch(i,action-1)
            except BudgetExceeded:
                break
    if target is None:
        target=ep.choose("Edit site",list(range(len(sites))))
    site,node,control=sites[target]
    if assigned:
        kind=rng.choice(["suppress","neutral"])
        ep.text("Assigned edit: "+kind+"\n")
    else:
        kind=["suppress","neutral"][ep.choose("Edit",["suppress","neutral"])]
    grid=[-4,-1,0,1,4]
    prediction=grid[ep.choose("Margin drop in train-scale units",grid)]*config["train_scale"]
    inter=ep.choose("Intermediate change above threshold",[False,True])
    changed=ep.choose("Selected ID changes",[False,True])
    clamp=[ep.choose("Clamped "+s+" effect magnitude above threshold",[False,True]) for s in ("met","missed")]
    beats=ep.choose("Absolute drop exceeds control",[False,True])
    commit=dict(id=episode_id,group=r["group"],assigned=assigned,mode=mode,step=step,site=site,edit=kind,reads=actions,drop=prediction,large_intermediate=inter,changed=changed,clamp=clamp,beats_control=beats)
    with (ROOT/"commitments.jsonl").open("a") as f:
        f.write(json.dumps(commit)+"\n")
    paper.charge("REPLAY",site,replay=1)
    with torch.inference_mode():
        outcome=verify(model,tok,r,step,site,kind,control)
    effect=outcome["drop"]
    pred=max(-1,min(1,(abs(effect)-abs(effect-prediction))/config["train_scale"]))
    correct=(inter==(outcome["intermediate"]>config["intermediate"]) and changed==outcome["changed"] and clamp==[abs(outcome["clamps"][k])>config["clamped"] for k in ("met","missed")])
    correct=correct and (abs(effect)<=config["material"] or prediction*effect>0)
    causal=-1 if not correct else int(abs(effect)>config["material"])
    supported=False
    if (target,0) in got and (target,1) in got:
        desc=node["outputs"][0]
        addr=[node["id"],"outputs",0]
        expected=paper.read(addr,math.prod(desc["shape"])-desc["shape"][-1],1)[0][1][0]
        supported=bool(torch.isclose(got[target,0]@got[target,1],expected,atol=3e-5,rtol=3e-5))
    evidence=int(supported and beats and abs(effect)>abs(outcome["control"]))
    weights=config.get("reward_weights",[.5,.35,.15])
    reward=sum(w*c for w,c in zip(weights,[pred,causal,evidence],strict=True))
    if training:
        ep.policy_loss(reward).backward()
    result=dict(**commit,outcome=outcome,reward=reward,components=[pred,causal,evidence],usage=paper.used,exhausted=any(e["exhausted"] for e in paper.log),context_tokens=ep.length,elapsed=time.monotonic()-paper.started)
    with (ROOT/"trials.jsonl").open("a") as f:
        f.write(json.dumps(result)+"\n")
    return result

if __name__=="__main__":
    from screen import TRANSFER
    assert not TRANSFER, "transfer checkpoint excluded from training and tuning"
    p=argparse.ArgumentParser()
    p.add_argument("--episodes",type=int,default=8)
    p.add_argument("--weights",nargs=3,type=float,default=[.5,.35,.15])
    p.add_argument("--branch",default="rl")
    opt=p.parse_args()
    assert abs(sum(opt.weights)-1)<1e-6 and min(opt.weights)>=0
    torch.set_num_threads(4)
    if not (ROOT/"full-sft.done").exists():
        from full_sft import fit
        fit()
    torch.manual_seed(7)
    rng=random.Random(7)
    runner=Interpreter()
    state=runner.load(ROOT/"sft.pt")
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    config=json.loads((ROOT/"thresholds.json").read_text())
    config["reward_weights"]=opt.weights
    cases=[r for r in map(json.loads,(ROOT/"ledger-train.jsonl").read_text().splitlines()) if r["class"]=="true/false"]
    cases+=list(map(json.loads,(ROOT/"status-selected.jsonl").read_text().splitlines()))
    rng.shuffle(cases)
    for i in range(opt.episodes):
        runner.optimizer.zero_grad(set_to_none=True)
        r=cases[i%len(cases)]
        trial(runner,model,tok,r,dict(byte_limit=65536,token_limit=2048,seconds=180,replay_limit=1),rng,i%2==1,ROOT/"training-papers"/r["group"],config,i if opt.branch=="rl" else f"{opt.branch}-{i}")
        torch.nn.utils.clip_grad_norm_(runner.adapters+list(runner.enc.parameters()),1,error_if_nonfinite=True)
        runner.optimizer.step()
        runner.save(ROOT/(opt.branch+".pt"),dict(stage="reinforce",episodes=i+1,split_hash=state["split_hash"]))
