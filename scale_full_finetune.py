"""Full Qwen fine-tuning with frozen numerical encoder and trainable projection."""
import argparse, json, random, resource
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, Adafactor
from scale_train import MODELS, read, make, donors, quantity
from scale_projection_adapter import Projection, projected_forward
from scale_corpus import OUT
from offline_papers import write_json


def load_full(size='small', force_cpu=False):
    rev=(OUT/'qwen17.revision' if size=='large' else OUT.parent/'qwen3.revision').read_text().strip()
    tok=AutoTokenizer.from_pretrained(MODELS[size],revision=rev,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODELS[size],revision=rev,local_files_only=True,
                                                torch_dtype=torch.bfloat16,attn_implementation='eager')
    device=torch.device('cpu' if force_cpu or not torch.backends.mps.is_available() else 'mps')
    dtype=torch.float32 if device.type=='mps' else torch.bfloat16
    model.to(device=device,dtype=dtype)
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return rev,tok,model,device


def merge_previous_lora(model, state):
    """Fold the previous Q/V LoRA checkpoint into native dense Qwen weights."""
    layers=model.model.layers
    with torch.no_grad():
        for i,layer in enumerate(layers):
            for name in ('q_proj','v_proj'):
                a=state['adapters'][f'model.layers.{i}.self_attn.{name}.a.weight'].float()
                b=state['adapters'][f'model.layers.{i}.self_attn.{name}.b.weight'].float()
                weight=getattr(layer.self_attn,name).weight
                weight.add_((2.0*b@a).to(device=weight.device,dtype=weight.dtype))


def full_forward(m, enc, proj, ids, items, condition='exact', replacement=None):
    chosen=items
    if condition!='exact':
        chosen=[]
        for i,e in enumerate(items):
            x=dict(e); data=e['evidence'].clone()
            if condition=='shuffled': data[:2]=replacement[i]['evidence'][:2]
            elif condition=='withheld': data.zero_()
            x['evidence']=data; chosen.append(x)
    embed=m.get_input_embeddings(); seq=[]
    for e in chosen:
        h=proj(enc(e['evidence']).to(embed.weight.device))
        seq.append(torch.cat([embed(e['text'].to(embed.weight.device)).float(),h,
                              embed(e['suffix'].to(embed.weight.device)).float()]))
    ends=torch.tensor([len(x)-1 for x in seq])
    device=embed.weight.device
    padded=nn.utils.rnn.pad_sequence(seq,batch_first=True).to(device=device,dtype=embed.weight.dtype)
    ends=ends.to(device)
    hs=m.model(inputs_embeds=padded,use_cache=False).last_hidden_state[torch.arange(len(seq),device=device),ends]
    selected=torch.tensor(ids,device=device)
    return nn.functional.linear(hs.float(),m.lm_head.weight[selected].float()).float()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--cpu',action='store_true'); args=ap.parse_args()
    torch.set_num_threads(8 if args.cpu else 4); torch.manual_seed(2026)
    rev,tok,m,device=load_full('small',args.cpu)
    qstate=torch.load(OUT/'small-frozen-encoder/model.pt',map_location='cpu',weights_only=True)
    assert qstate['revision']==rev; merge_previous_lora(m,qstate)
    enc=nn.Sequential(nn.Linear(448,64),nn.GELU(),nn.Linear(64,m.config.hidden_size),nn.LayerNorm(m.config.hidden_size))
    enc.load_state_dict(qstate['encoder']); enc.eval()
    for p in enc.parameters(): p.requires_grad_(False)
    projection_state=torch.load(OUT/'projection-adapter/best.pt',map_location='cpu',weights_only=True)
    proj=Projection(m.config.hidden_size,64); proj.load_state_dict(projection_state['projection'])
    ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
    train,dev,test=read('train'),read('dev'),read('test')
    cuts=[float(f'{x:.8g}') for x in np.quantile([quantity(e,'product') for _,e in train],[.25,.5,.75])]
    tr=make(train,'product',cuts,tok); dv=make(dev,'product',cuts,tok); te=make(test,'product',cuts,tok)
    with torch.no_grad(): z=torch.cat([enc(e['evidence']).flatten().unsqueeze(0) for e in tr])
    probe=nn.Sequential(nn.Linear(z.shape[-1],128),nn.GELU(),nn.Linear(128,4))
    p_opt=torch.optim.AdamW(probe.parameters(),lr=2e-3,weight_decay=1e-3)
    yt=torch.tensor([e['label'] for e in tr])
    for _ in range(250):
        for ix in torch.randperm(len(tr)).split(32):
            p_opt.zero_grad(); loss=nn.functional.cross_entropy(probe(z[ix]),yt[ix]); loss.backward(); p_opt.step()
    probe.eval()
    for p in probe.parameters(): p.requires_grad_(False)
    probe=probe.to(device)
    proj=proj.to(device)
    params=list(m.parameters())+list(proj.parameters())
    opt=Adafactor(params,lr=5e-5,relative_step=False,scale_parameter=False,warmup_init=False,weight_decay=1e-3)
    outdir=OUT/'full-finetune'; outdir.mkdir(exist_ok=True)
    resume=outdir/'resume.pt'; best_path=outdir/'best.pt'; history=[]
    epoch=0; stale=0; best_delta=-float('inf'); best_acc=-float('inf')
    next_batch=0; saved_order=None; running_losses=[]
    if resume.exists() and not args.smoke:
        s=torch.load(resume,map_location='cpu',weights_only=True)
        assert s['revision']==rev and s['cuts']==cuts
        m.load_state_dict(s['model']); proj.load_state_dict(s['projection']); opt.load_state_dict(s['optimizer'])
        epoch=s['epoch']; next_batch=s.get('next_batch',0); saved_order=s.get('order')
        running_losses=s.get('running_losses',[])
        stale=s['stale']; best_delta=s['best_delta']; best_acc=s['best_acc']; history=s['history']
        torch.set_rng_state(s['torch_rng']); random.setstate(s['python_rng'])
    if args.smoke:
        m.train(); proj.train(); batch=tr[:4]
        with torch.no_grad(): raw=torch.stack([enc(e['evidence']) for e in batch])
        logits=full_forward(m,enc,proj,ids,batch)
        aux=probe(proj(raw.to(device)).flatten(1)); y=torch.tensor([e['label'] for e in batch],device=device)
        loss=nn.functional.cross_entropy(logits,y)+0.5*nn.functional.cross_entropy(aux,y)
        loss.backward(); opt.step()
        print(json.dumps({'smoke_loss':float(loss.detach()),'peak_rss_gb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,
                          'mps_allocated_gb':torch.mps.current_allocated_memory()/1e9 if device.type=='mps' else None,
                          'mps_driver_gb':torch.mps.driver_allocated_memory()/1e9 if device.type=='mps' else None,
                          'model_params':sum(p.numel() for p in m.parameters()),
                          'trainable_params':sum(p.numel() for p in m.parameters() if p.requires_grad)+sum(p.numel() for p in proj.parameters())}),flush=True)
        return
    donors_dev=donors(dv); patience=8
    # A full-parameter MPS smoke step at microbatch 4 fit the 8 GB machine.
    micro=4; accum=2
    while stale<patience:
        if saved_order is None:
            epoch+=1; order=torch.randperm(len(tr)); next_batch=0; running_losses=[]
        else:
            order=torch.tensor(saved_order,dtype=torch.long)
        m.train(); proj.train()
        # Fixed effective batch of eight, computed in four microbatches to limit memory.
        batches=order.split(micro*accum)
        for bi in range(next_batch,len(batches)):
            ix=batches[bi]
            opt.zero_grad(set_to_none=True); bucket=ix.split(micro); bucket_losses=[]
            for small_ix in bucket:
                b=[tr[j] for j in small_ix.tolist()]
                with torch.no_grad(): raw=torch.stack([enc(e['evidence']) for e in b])
                q=full_forward(m,enc,proj,ids,b); aux=probe(proj(raw.to(device)).flatten(1))
                y=torch.tensor([e['label'] for e in b],device=device)
                loss=(nn.functional.cross_entropy(q,y)+0.5*nn.functional.cross_entropy(aux,y))*(len(b)/len(ix))
                loss.backward(); bucket_losses.append(float(loss.detach())*len(ix)/len(b))
            torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True); opt.step()
            running_losses.append(float(np.mean(bucket_losses)))
            print(f'epoch {epoch} train_batch {bi+1}/{len(batches)} loss {running_losses[-1]:.5f}',flush=True)
            # Save model and optimizer after every update so interruptions are resumable.
            tmp=resume.with_suffix('.tmp')
            torch.save({'revision':rev,'cuts':cuts,'model':m.state_dict(),'projection':proj.state_dict(),
                        'optimizer':opt.state_dict(),'epoch':epoch,'next_batch':bi+1,
                        'order':order.tolist(),'running_losses':running_losses,'stale':stale,
                        'best_delta':best_delta,'best_acc':best_acc,'history':history,
                        'torch_rng':torch.get_rng_state(),'python_rng':random.getstate()},tmp)
            tmp.replace(resume)
        m.eval(); proj.eval(); exact=[]; shuffled=[]; withheld=[]; vloss=[]; dv_donors=donors_dev
        with torch.inference_mode():
            for i in range(0,len(dv),4):
                b=dv[i:i+4]; y=torch.tensor([e['label'] for e in b],device=device)
                pe=full_forward(m,enc,proj,ids,b)
                ps=full_forward(m,enc,proj,ids,b,'shuffled',dv_donors[i:i+4])
                pw=full_forward(m,enc,proj,ids,b,'withheld')
                exact.extend(pe.argmax(-1).cpu().tolist()); shuffled.extend(ps.argmax(-1).cpu().tolist())
                withheld.extend(pw.argmax(-1).cpu().tolist())
                vloss.append(float(nn.functional.cross_entropy(pe,y)))
        vy=np.array([e['label'] for e in dv]); ex=np.array(exact)==vy; sh=np.array(shuffled)==vy
        wh=np.array(withheld)==vy
        delta=float((ex.astype(float)-sh.astype(float)).mean()); acc=float(ex.mean())
        improved=(delta>best_delta+1e-6) or (abs(delta-best_delta)<=1e-6 and acc>best_acc+1e-6)
        if improved:
            best_delta,best_acc,stale=delta,acc,0
            torch.save({'revision':rev,'model':m.state_dict(),'projection':proj.state_dict(),
                        'epoch':epoch,'dev_delta':delta,'dev_exact_accuracy':acc},best_path)
        else: stale+=1
        row={'epoch':epoch,'train_loss':float(np.mean(running_losses)),'dev_loss':float(np.mean(vloss)),
             'dev_exact_accuracy':acc,'dev_shuffled_accuracy':float(sh.mean()),
             'dev_withheld_accuracy':float(wh.mean()),
             'dev_paired_delta':delta,'best_dev_delta':best_delta,'stale_evaluations':stale,
             'peak_rss_gb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,
             'mps_allocated_gb':torch.mps.current_allocated_memory()/1e9 if device.type=='mps' else None,
             'mps_driver_gb':torch.mps.driver_allocated_memory()/1e9 if device.type=='mps' else None}
        history.append(row); print(json.dumps(row),flush=True)
        saved_order=None; next_batch=0; running_losses=[]
        tmp=resume.with_suffix('.tmp')
        torch.save({'revision':rev,'cuts':cuts,'model':m.state_dict(),'projection':proj.state_dict(),
                    'optimizer':opt.state_dict(),'epoch':epoch,'next_batch':0,'order':None,
                    'running_losses':[],'stale':stale,'best_delta':best_delta,
                    'best_acc':best_acc,'history':history,'torch_rng':torch.get_rng_state(),
                    'python_rng':random.getstate()},tmp); tmp.replace(resume)
    best=torch.load(best_path,map_location='cpu',weights_only=True); m.load_state_dict(best['model']); proj.load_state_dict(best['projection'])
    m.eval(); proj.eval(); pred={k:[] for k in ('exact','shuffled','withheld')}; d=donors(te)
    with torch.inference_mode():
        for cond in pred:
            for i in range(0,len(te),4):
                replacement=d[i:i+4] if cond=='shuffled' else None
                pred[cond].extend(full_forward(m,enc,proj,ids,te[i:i+4],cond,replacement).argmax(-1).cpu().tolist())
    y=np.array([e['label'] for e in te]); groups=np.array([e['group'] for e in te]); corr={k:np.array(v)==y for k,v in pred.items()}
    delta=corr['exact'].astype(float)-corr['shuffled'].astype(float); uniq=np.unique(groups); rng=np.random.default_rng(19); boot=[]
    for _ in range(10000):
        gs=rng.choice(uniq,len(uniq),replace=True); ix=np.concatenate([np.flatnonzero(groups==g) for g in gs]); boot.append(delta[ix].mean())
    result={'task':'immediate product bin','n':len(te),'train_n':len(tr),'checkpoint':'small-frozen-encoder plus best projection adapter',
            'frozen':['numerical encoder','auxiliary readout'],'trained':['all Qwen weights','projection adapter'],
            'optimizer':'factored Adafactor','effective_batch':8,'microbatch':4,'selected_epoch':best['epoch'],
            'results':{k:{'correct':int(corr[k].sum()),'accuracy':float(corr[k].mean())} for k in corr},
            'paired_delta_pp':float(delta.mean()*100),
            'paired_group_bootstrap_95ci_pp':[float(x*100) for x in np.quantile(boot,[.025,.975])],
            'validation_history':history,'trainable_parameters':sum(p.numel() for p in m.parameters())+sum(p.numel() for p in proj.parameters()),
            'peak_rss_gb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,
            'mps_allocated_gb':torch.mps.current_allocated_memory()/1e9 if device.type=='mps' else None,
            'mps_driver_gb':torch.mps.driver_allocated_memory()/1e9 if device.type=='mps' else None}
    write_json(outdir/'heldout.json',result); print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
