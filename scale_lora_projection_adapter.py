"""Adapt frozen numerical inputs with trainable Qwen LoRA plus projection."""
import json, random
import numpy as np
import torch
from torch import nn
from scale_train import setup, read, make, donors, quantity
from scale_projection_adapter import Projection, projected_forward
from scale_corpus import OUT
from offline_papers import write_json


def main():
    torch.set_num_threads(4); torch.manual_seed(2026)
    rev,tok,m,enc=setup('small')
    base=torch.load(OUT/'small-frozen-encoder/model.pt',map_location='cpu',weights_only=True)
    assert base['revision']==rev
    with torch.no_grad():
        for k,v in m.named_parameters():
            if k in base['adapters']: v.copy_(base['adapters'][k])
    enc.load_state_dict(base['encoder']); enc.eval()
    for p in enc.parameters(): p.requires_grad_(False)
    for p in m.parameters(): p.requires_grad_(False)
    lora=[]
    for layer in m.model.layers:
        for name in ('q_proj','v_proj'):
            adapter=getattr(layer.self_attn,name)
            for p in list(adapter.a.parameters())+list(adapter.b.parameters()):
                p.requires_grad_(True); lora.append(p)
    ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
    train,dev,test=read('train'),read('dev'),read('test')
    cuts=[float(f'{x:.8g}') for x in np.quantile([quantity(e,'product') for _,e in train],[.25,.5,.75])]
    tr=make(train,'product',cuts,tok); dv=make(dev,'product',cuts,tok); te=make(test,'product',cuts,tok)
    with torch.no_grad(): z=torch.cat([enc(e['evidence']).flatten().unsqueeze(0) for e in tr])
    probe=nn.Sequential(nn.Linear(z.shape[-1],128),nn.GELU(),nn.Linear(128,4))
    p_opt=torch.optim.AdamW(probe.parameters(),lr=2e-3,weight_decay=1e-3)
    labels_train=torch.tensor([e['label'] for e in tr])
    for _ in range(250):
        for ix in torch.randperm(len(tr)).split(32):
            p_opt.zero_grad(); loss=nn.functional.cross_entropy(probe(z[ix]),labels_train[ix]); loss.backward(); p_opt.step()
    probe.eval()
    for p in probe.parameters(): p.requires_grad_(False)
    projection_source=torch.load(OUT/'projection-adapter/best.pt',map_location='cpu',weights_only=True)
    proj=Projection(m.config.hidden_size,64); proj.load_state_dict(projection_source['projection'])
    proj.requires_grad_(True)
    opt=torch.optim.AdamW([{'params':lora,'lr':1e-4},{'params':proj.parameters(),'lr':1e-4}],weight_decay=1e-3)
    outdir=OUT/'lora-projection-adapter'; outdir.mkdir(exist_ok=True)
    resume=outdir/'resume.pt'; best_path=outdir/'best.pt'; history=[]
    epoch=0; stale=0; best_delta=-float('inf'); best_acc=-float('inf')
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=True)
        assert s['revision']==rev and s['cuts']==cuts
        proj.load_state_dict(s['projection'])
        with torch.no_grad():
            for k,v in m.named_parameters():
                if k in s['lora']: v.copy_(s['lora'][k])
        opt.load_state_dict(s['optimizer']); epoch=s['epoch']; stale=s['stale']
        best_delta=s['best_delta']; best_acc=s['best_acc']; history=s['history']
        torch.set_rng_state(s['torch_rng']); random.setstate(s['python_rng'])
    donors_dev=donors(dv); patience=8
    while stale < patience:
        epoch+=1; m.train(); proj.train(); order=torch.randperm(len(tr)); losses=[]
        batches=order.split(8)
        for bi,ix in enumerate(batches):
            b=[tr[i] for i in ix.tolist()]
            with torch.no_grad(): raw=torch.stack([enc(e['evidence']) for e in b])
            q_logits=projected_forward(m,enc,proj,ids,b)
            aux=probe(proj(raw).flatten(1)); y=torch.tensor([e['label'] for e in b])
            loss=nn.functional.cross_entropy(q_logits,y)+0.5*nn.functional.cross_entropy(aux,y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(lora+list(proj.parameters()),1.0,error_if_nonfinite=True); opt.step()
            losses.append(float(loss.detach()))
            if (bi+1)%8==0 or bi+1==len(batches):
                print(f'epoch {epoch} train_batch {bi+1}/{len(batches)} loss {np.mean(losses):.5f}',flush=True)
        m.eval(); proj.eval(); exact=[]; shuffled=[]; vloss=[]
        with torch.inference_mode():
            for i in range(0,len(dv),8):
                b=dv[i:i+8]; y=torch.tensor([e['label'] for e in b])
                pe=projected_forward(m,enc,proj,ids,b)
                ps=projected_forward(m,enc,proj,ids,b,'shuffled',donors_dev[i:i+8])
                exact.extend(pe.argmax(-1).tolist()); shuffled.extend(ps.argmax(-1).tolist())
                vloss.append(float(nn.functional.cross_entropy(pe,y)))
        vy=np.array([e['label'] for e in dv]); ex=np.array(exact)==vy; sh=np.array(shuffled)==vy
        delta=float((ex.astype(float)-sh.astype(float)).mean()); acc=float(ex.mean())
        improved=(delta>best_delta+1e-6) or (abs(delta-best_delta)<=1e-6 and acc>best_acc+1e-6)
        if improved:
            best_delta,best_acc,stale=delta,acc,0
            torch.save({'revision':rev,'projection':proj.state_dict(),
                        'lora':{k:v.detach().cpu() for k,v in m.named_parameters() if p_is_lora(k)},
                        'epoch':epoch,'dev_delta':delta,'dev_exact_accuracy':acc},best_path)
        else: stale+=1
        row={'epoch':epoch,'train_loss':float(np.mean(losses)),'dev_loss':float(np.mean(vloss)),
             'dev_exact_accuracy':acc,'dev_shuffled_accuracy':float(sh.mean()),
             'dev_paired_delta':delta,'best_dev_delta':best_delta,'stale_evaluations':stale}
        history.append(row); print(json.dumps(row),flush=True)
        tmp=resume.with_suffix('.tmp')
        torch.save({'revision':rev,'cuts':cuts,'projection':proj.state_dict(),
                    'lora':{k:v.detach().cpu() for k,v in m.named_parameters() if p_is_lora(k)},
                    'optimizer':opt.state_dict(),'epoch':epoch,'stale':stale,
                    'best_delta':best_delta,'best_acc':best_acc,'history':history,
                    'torch_rng':torch.get_rng_state(),'python_rng':random.getstate()},tmp)
        tmp.replace(resume)
    best=torch.load(best_path,map_location='cpu',weights_only=True); proj.load_state_dict(best['projection'])
    with torch.no_grad():
        for k,v in m.named_parameters():
            if k in best['lora']: v.copy_(best['lora'][k])
    proj.eval(); m.eval(); pred={k:[] for k in ('exact','shuffled')}; d=donors(te)
    with torch.inference_mode():
        for cond in pred:
            for i in range(0,len(te),8):
                pred[cond].extend(projected_forward(m,enc,proj,ids,te[i:i+8],cond,d[i:i+8]).argmax(-1).tolist())
    y=np.array([e['label'] for e in te]); groups=np.array([e['group'] for e in te]); corr={k:np.array(v)==y for k,v in pred.items()}
    delta=corr['exact'].astype(float)-corr['shuffled'].astype(float); uniq=np.unique(groups)
    rng=np.random.default_rng(19); boot=[]
    for _ in range(10000):
        gs=rng.choice(uniq,len(uniq),replace=True); ix=np.concatenate([np.flatnonzero(groups==g) for g in gs]); boot.append(delta[ix].mean())
    result={'task':'immediate product bin','n':len(te),'train_n':len(tr),'checkpoint':'small-frozen-encoder plus best projection adapter',
            'frozen':['numerical encoder','Qwen base weights','auxiliary readout'],
            'trained':['existing Q/V LoRA adapters','projection adapter'],
            'auxiliary':'cross entropy from frozen successful readout',
            'results':{k:{'correct':int(corr[k].sum()),'accuracy':float(corr[k].mean())} for k in corr},
            'paired_delta_pp':float(delta.mean()*100),
            'paired_group_bootstrap_95ci_pp':[float(x*100) for x in np.quantile(boot,[.025,.975])],
            'selected_epoch':best['epoch'],'validation_history':history,
            'trainable_parameters':sum(p.numel() for p in lora)+sum(p.numel() for p in proj.parameters())}
    torch.save({'revision':rev,'projection':proj.state_dict(),'lora':best['lora'],'selected_epoch':best['epoch']},outdir/'adapter.pt')
    write_json(outdir/'heldout.json',result); print(json.dumps(result,indent=2),flush=True)


def p_is_lora(name):
    return ('.self_attn.q_proj.a.' in name or '.self_attn.q_proj.b.' in name or
            '.self_attn.v_proj.a.' in name or '.self_attn.v_proj.b.' in name)


if __name__=='__main__': main()
