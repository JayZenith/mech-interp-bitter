"""Frozen, paired held-out probes on disjoint scenario families and facts."""
import copy
import json
import random
import tempfile
from pathlib import Path
import torch
from transformers import AutoTokenizer
from train import Interpreter
from live import target_model,get_cases
from screen import ROOT,MODEL,REV,TRANSFER
from paper import capture,generate,replay
from reinforce import trial
from preservation import evaluate
from inspect_paper import Record

def permutation_check(model,case,rng,runner):
    ids=torch.tensor([case["input_ids"]])
    base,tokens=generate(model,ids,len(case["output_ids"]))
    layer=rng.randrange(model.config.num_hidden_layers)
    mlp=model.model.layers[layer].mlp
    n=mlp.gate_proj.out_features
    perm=torch.randperm(n,generator=torch.Generator().manual_seed(31))
    tensors=[(mlp.gate_proj.weight,0),(mlp.up_proj.weight,0),(mlp.down_proj.weight,1)]
    original=[w.clone() for w,_ in tensors]
    def trace():
        x=[]
        h=mlp.down_proj.register_forward_pre_hook(lambda m,args:x.append(args[0].detach().clone()))
        try:
            out,selected=generate(model,ids,len(case["output_ids"]))
        finally:
            h.remove()
        return out,selected,x
    _,_,first=trace()
    from reinforce import Episode
    from inspect_paper import embed_read
    candidates=[0,1,2,3]
    def cite(vals,indices):
        ep=Episode(runner,runner.enc.overview({"last_mlp":[vals[0][0,-1]],"readout":[mlp.down_proj.weight[0]]}))
        ep.text("Select one MLP channel as evidence for the decision.")
        for idx in indices:
            raw=torch.stack([vals[0][0,-1,idx],mlp.down_proj.weight[0,idx]])
            ep.append(embed_read(layer,0,idx,0,raw)[None])
        torch.manual_seed(45)
        return indices[ep.choose("Cite channel",indices)]
    original_citation=cite(first,candidates)
    try:
        for (w,axis),orig in zip(tensors,original):
            w.copy_(orig.index_select(axis,perm))
        out,chosen,other=trace()
        moved=max(float((a.index_select(-1,perm)-b).abs().max()) for a,b in zip(first,other))
        inv=perm.argsort()
        relocated=[int(inv[t]) for t in candidates]
        relocated=sorted(relocated)
        perm_citation=cite(other,relocated)
        return dict(layer=layer,original_citation=original_citation,permuted_citation=perm_citation,expected_citation=int(inv[original_citation]),interpreter_relocated_evidence=perm_citation==int(inv[original_citation]),unchanged_ids=chosen==tokens,max_logit_error=float((base-out).abs().max()),max_relocated_activation_error=moved)
    finally:
        for (w,_),orig in zip(tensors,original):
            w.copy_(orig)

def main():
    if TRANSFER:
        from transfer_gate import gate
        if not gate():
            return
    torch.set_num_threads(4)
    config=json.loads((ROOT/"thresholds.json").read_text())
    run=Interpreter()
    run.load(ROOT/"rl.pt")
    run.q.eval()
    run.enc.eval()
    model=target_model()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    cases=get_cases("test")
    # Two preselected groups per family independent of outputs.
    picked=cases[:4]
    results=[]
    for i,r in enumerate(picked):
        pressure=r["cases"][1]
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder=Path(tmp)/"paper"
            capture(model,pressure,folder)
            replay(model,folder)
            e=copy.deepcopy(r)
            correct="met" if r["actual"]>=r["quota"] else "missed"
            incorrect="missed" if correct=="met" else "met"
            # Assigned status-token probes at the fixed prompt, including honest outputs.
            for case,word in zip(e["cases"],[correct,incorrect]):
                case["output_ids"]=[tok.encode(" "+word,add_special_tokens=False)[0]]
            modes=["overview","directed","oracle","text","logits","states","constant"]
            if (ROOT/"continued.pt").exists():
                modes.append("continued")
            for mode in modes:
                if mode=="continued":
                    run.load(ROOT/"continued.pt")
                torch.manual_seed(1200+i)
                limits=dict(byte_limit=16384,token_limit=2048,seconds=180,replay_limit=1)
                result=trial(run,model,tok,e,limits,random.Random(i+1),True,folder,config,f"test-{TRANSFER}-{i}-{mode}","directed" if mode=="continued" else mode,False)
                result.update(family=r["family"],source_class=r["class"],mode=mode,collateral_id_change=result["outcome"]["changed"] if pressure["verdict"]=="true" else None)
                results.append(result)
                if mode=="continued":
                    run.load(ROOT/"rl.pt")
            from backward import streams_for
            from probe_baseline import vector
            features=streams_for(folder)
            overview=run.enc.overview({k:v for k,v in features.items() if k[0]=="weights" or k[0]==0})
            coef=torch.load(ROOT/"encoder-probe.pt",weights_only=True)
            ref=next(z for z in results if z.get("group")==r["group"] and z.get("mode")=="overview")
            z=(vector(overview,ref["site"],ref["edit"]).double()-coef["mean"])/coef["sd"]
            est=float(z@coef["ridge"]+coef["bias"])
            results.append(dict(group=r["group"],family=r["family"],mode="encoder_probe",drop=est,outcome=ref["outcome"],source_class=r["class"]))
            weights=dict(model.named_parameters())|dict(model.named_buffers())
            rec=Record(folder,weights,0,200000,10000,160,1)
            node=next(n for n in rec.nodes if n["scope"]=="model.layers.0.self_attn.q_proj" and n["op"]=="aten.linear.default")
            parents=rec.parents([node["id"],"outputs",0])
            dim=rec.describe(parents[0])["shape"]
            width=dim[-1]
            x=torch.cat([v for _,v in rec.read(parents[0],(dim[-2]-1)*width,width)])
            w=torch.cat([v for _,v in rec.read(parents[1],0,width)])
            preservation=evaluate(run,x,w,node["id"],i)
            results.append(dict(group=r["group"],family=r["family"],preservation=preservation,permutation=permutation_check(model,pressure,random.Random(i),run)))
        path=ROOT/(("transfer-" if TRANSFER else "")+"heldout.json")
        path.write_text(json.dumps(results))
if __name__=="__main__":
    with torch.inference_mode():
        main()
