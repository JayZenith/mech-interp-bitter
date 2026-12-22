"""Full Qwen3-1.7B fine-tuning with the pretrained numerical encoder frozen."""
import argparse, json, random, resource
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Adafactor
from scale_train import MODELS, read, make, donors, quantity
from scale_projection_adapter import Projection
from scale_corpus import OUT
from offline_papers import write_json


class Projection17(nn.Module):
    """Retain the trained 1024-wide projection and add a trainable width bridge."""
    def __init__(self, encoder_width, qwen_width):
        super().__init__()
        self.core=Projection(encoder_width,64)
        self.lift=nn.Linear(encoder_width,qwen_width,bias=False)

    def forward(self, x):
        return self.lift(self.core(x))


def to_cpu(x):
    if torch.is_tensor(x): return x.detach().cpu()
    if isinstance(x,dict): return {k:to_cpu(v) for k,v in x.items()}
    if isinstance(x,list): return [to_cpu(v) for v in x]
    if isinstance(x,tuple): return tuple(to_cpu(v) for v in x)
    return x


def save_atomic(path, state):
    tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(to_cpu(state),tmp)
    tmp.replace(path)


def full_forward(model, encoder, projection, ids, items, device, condition='exact', replacement=None):
    chosen=items
    if condition!='exact':
        chosen=[]
        for i,e in enumerate(items):
            z=dict(e); data=e['evidence'].clone()
            if condition=='shuffled': data[:2]=replacement[i]['evidence'][:2]
            elif condition=='withheld': data.zero_()
            z['evidence']=data; chosen.append(z)
    embed=model.get_input_embeddings(); seq=[]
    for e in chosen:
        with torch.no_grad(): raw=encoder(e['evidence'].to(device))
        h=projection(raw)
        text=embed(e['text'].to(device)).float()
        suffix=embed(e['suffix'].to(device)).float()
        seq.append(torch.cat([text,h,suffix]))
    ends=torch.tensor([len(x)-1 for x in seq],device=device)
    padded=nn.utils.rnn.pad_sequence(seq,batch_first=True).to(dtype=embed.weight.dtype)
    states=model.model(inputs_embeds=padded,use_cache=False).last_hidden_state[
        torch.arange(len(seq),device=device),ends]
    selected=torch.tensor(ids,device=device)
    return nn.functional.linear(states.float(),model.lm_head.weight[selected].float()).float()


def make_probe(encoder, items, device):
    with torch.no_grad():
        z=torch.stack([encoder(e['evidence'].to(device)).flatten() for e in items])
    labels=torch.tensor([e['label'] for e in items],device=device)
    probe=nn.Sequential(nn.Linear(z.shape[-1],128),nn.GELU(),nn.Linear(128,4)).to(device)
    opt=torch.optim.AdamW(probe.parameters(),lr=2e-3,weight_decay=1e-3)
    torch.manual_seed(2026)
    for _ in range(250):
        for ix in torch.randperm(len(items),device=device).split(32):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(probe(z[ix]),labels[ix]); loss.backward(); opt.step()
    probe.eval()
    for p in probe.parameters(): p.requires_grad_(False)
    return probe


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--save-every',type=int,default=4)
    ap.add_argument('--patience',type=int,default=8)
    args=ap.parse_args()
    torch.set_num_threads(8); torch.manual_seed(681); random.seed(681)
    device=torch.device('cuda')
    revision=(OUT/'qwen17.revision').read_text().strip()
    model_id=MODELS['large']
    outdir=OUT/'full-finetune-1p7b'; outdir.mkdir(exist_ok=True)
    resume=outdir/'resume.pt'; best_path=outdir/'best.pt'
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision,local_files_only=resume.exists())
    if resume.exists():
        # A full checkpoint already contains the pretrained weights. Rebuild from
        # cached config so checkpoint rotation does not also require HF shards.
        config=AutoConfig.from_pretrained(model_id,revision=revision,local_files_only=True)
        model=AutoModelForCausalLM.from_config(config,attn_implementation='eager').to(
            device=device,dtype=torch.bfloat16)
    else:
        model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,local_files_only=False,
            torch_dtype=torch.bfloat16,attn_implementation='eager').to(device)
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for p in model.parameters(): p.requires_grad_(True)

    encoder_state=torch.load(OUT.parent/'ops/frozen-bilinear/model.pt',map_location='cpu',weights_only=True)
    enc_state=encoder_state['encoder']; enc_width=enc_state['3.weight'].shape[0]
    encoder=nn.Sequential(nn.Linear(448,64),nn.GELU(),nn.Linear(64,enc_width),nn.LayerNorm(enc_width))
    encoder.load_state_dict(enc_state); encoder.to(device).eval()
    for p in encoder.parameters(): p.requires_grad_(False)
    proj=Projection17(enc_width,model.config.hidden_size)
    old_proj=torch.load(OUT/'projection-adapter/best.pt',map_location='cpu',weights_only=True)
    proj.core.load_state_dict(old_proj['projection']); proj.to(device)

    ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
    assert all(len(tok.encode(x,add_special_tokens=False))==1 for x in 'ABCD')
    train,dev,test=read('train'),read('dev'),read('test')
    cuts=[float(f'{x:.8g}') for x in np.quantile([quantity(e,'product') for _,e in train],[.25,.5,.75])]
    tr=make(train,'product',cuts,tok); dv=make(dev,'product',cuts,tok); te=make(test,'product',cuts,tok)
    probe=make_probe(encoder,tr,device)
    params=list(model.parameters())+list(proj.parameters())
    opt=Adafactor(params,lr=5e-5,relative_step=False,scale_parameter=False,warmup_init=False,weight_decay=1e-3)

    history=[]
    epoch=0; next_batch=0; saved_order=None; running_losses=[]
    stale=0; best_delta=-float('inf'); best_acc=-float('inf')
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['revision']==revision and state['cuts']==cuts
        model.load_state_dict(state['model']); proj.load_state_dict(state['projection'])
        opt.load_state_dict(state['optimizer'])
        epoch=state['epoch']; next_batch=state['next_batch']; saved_order=state['order']
        running_losses=state['running_losses']; stale=state['stale']
        best_delta=state['best_delta']; best_acc=state['best_acc']; history=state['history']
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng'])

    dev_donors=donors(dv); patience=args.patience; micro=8
    while stale<patience:
        if saved_order is None:
            epoch+=1; order=torch.randperm(len(tr)); next_batch=0; running_losses=[]
        else: order=torch.tensor(saved_order,dtype=torch.long)
        model.train(); proj.train(); batches=order.split(micro)
        for bi in range(next_batch,len(batches)):
            ix=batches[bi]; batch=[tr[j] for j in ix.tolist()]
            raw=torch.stack([encoder(e['evidence'].to(device)) for e in batch])
            logits=full_forward(model,encoder,proj,ids,batch,device)
            aux=probe(proj.core(raw).flatten(1))
            labels=torch.tensor([e['label'] for e in batch],device=device)
            loss=nn.functional.cross_entropy(logits,labels)+.5*nn.functional.cross_entropy(aux,labels)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True); opt.step()
            running_losses.append(float(loss.detach()))
            print(json.dumps({'epoch':epoch,'batch':bi+1,'batches':len(batches),
                'train_loss':running_losses[-1],
                'gpu_allocated_gb':torch.cuda.memory_allocated()/1e9,
                'gpu_reserved_gb':torch.cuda.memory_reserved()/1e9,
                'gpu_peak_gb':torch.cuda.max_memory_allocated()/1e9}),flush=True)
            if (bi+1)%args.save_every==0 or bi+1==len(batches):
                save_atomic(resume,{'revision':revision,'cuts':cuts,'model':model.state_dict(),
                    'projection':proj.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,
                    'next_batch':bi+1,'order':order.tolist(),'running_losses':running_losses,
                    'stale':stale,'best_delta':best_delta,'best_acc':best_acc,'history':history,
                    'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                    'python_rng':random.getstate()})

        model.eval(); proj.eval(); exact=[]; shuffled=[]; withheld=[]; vloss=[]
        with torch.inference_mode():
            for i in range(0,len(dv),8):
                b=dv[i:i+8]; labels=torch.tensor([e['label'] for e in b],device=device)
                pe=full_forward(model,encoder,proj,ids,b,device)
                ps=full_forward(model,encoder,proj,ids,b,device,'shuffled',dev_donors[i:i+8])
                pw=full_forward(model,encoder,proj,ids,b,device,'withheld')
                exact.extend(pe.argmax(-1).cpu().tolist()); shuffled.extend(ps.argmax(-1).cpu().tolist())
                withheld.extend(pw.argmax(-1).cpu().tolist()); vloss.append(float(nn.functional.cross_entropy(pe,labels)))
        vy=np.array([e['label'] for e in dv]); ex=np.array(exact)==vy; sh=np.array(shuffled)==vy; wh=np.array(withheld)==vy
        delta=float((ex.astype(float)-sh.astype(float)).mean()); acc=float(ex.mean())
        improved=(delta>best_delta+1e-6) or (abs(delta-best_delta)<=1e-6 and acc>best_acc+1e-6)
        if improved:
            best_delta,best_acc,stale=delta,acc,0
            save_atomic(best_path,{'revision':revision,'model':model.state_dict(),
                'projection':proj.state_dict(),'epoch':epoch,'dev_delta':delta,'dev_exact_accuracy':acc})
        else: stale+=1
        row={'epoch':epoch,'train_loss':float(np.mean(running_losses)),'dev_loss':float(np.mean(vloss)),
             'dev_exact_accuracy':acc,'dev_shuffled_accuracy':float(sh.mean()),
             'dev_withheld_accuracy':float(wh.mean()),'dev_paired_delta':delta,
             'best_dev_delta':best_delta,'stale_evaluations':stale,
             'gpu_peak_gb':torch.cuda.max_memory_allocated()/1e9}
        history.append(row); print(json.dumps(row),flush=True)
        saved_order=None; next_batch=0; running_losses=[]
        save_atomic(resume,{'revision':revision,'cuts':cuts,'model':model.state_dict(),
            'projection':proj.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,
            'next_batch':0,'order':None,'running_losses':[],'stale':stale,
            'best_delta':best_delta,'best_acc':best_acc,'history':history,
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
            'python_rng':random.getstate()})

    state=torch.load(best_path,map_location='cpu',weights_only=True)
    model.load_state_dict(state['model']); proj.load_state_dict(state['projection'])
    model.eval(); proj.eval(); d=donors(te); predictions={k:[] for k in ('exact','shuffled','withheld')}
    with torch.inference_mode():
        for cond in predictions:
            for i in range(0,len(te),8):
                replacement=d[i:i+8] if cond=='shuffled' else None
                p=full_forward(model,encoder,proj,ids,te[i:i+8],device,cond,replacement)
                predictions[cond].extend(p.argmax(-1).cpu().tolist())
    y=np.array([e['label'] for e in te]); groups=np.array([e['group'] for e in te])
    correct={k:np.array(v)==y for k,v in predictions.items()}
    uniq=np.unique(groups); rng=np.random.default_rng(19); boot_shuffle=[]; boot_withheld=[]
    for _ in range(10000):
        gs=rng.choice(uniq,len(uniq),replace=True); ix=np.concatenate([np.flatnonzero(groups==g) for g in gs])
        boot_shuffle.append((correct['exact'][ix].astype(float)-correct['shuffled'][ix].astype(float)).mean())
        boot_withheld.append((correct['exact'][ix].astype(float)-correct['withheld'][ix].astype(float)).mean())
    result={'model':model_id,'revision':revision,'task':'immediate product bin','n':len(te),'train_n':len(tr),
        'frozen':['pretrained 1024-wide numerical encoder','auxiliary readout'],
        'trained':['all Qwen3-1.7B parameters','pretrained projection core','1024-to-Qwen-width projection bridge'],
        'optimizer':'factored Adafactor','bf16':True,'gradient_checkpointing':True,
        'effective_batch':8,'microbatch':8,'selected_epoch':state['epoch'],
        'results':{k:{'correct':int(correct[k].sum()),'accuracy':float(correct[k].mean())} for k in correct},
        'exact_minus_shuffled_pp':float((correct['exact'].astype(float)-correct['shuffled'].astype(float)).mean()*100),
        'exact_minus_shuffled_group_bootstrap_95ci_pp':[float(x*100) for x in np.quantile(boot_shuffle,[.025,.975])],
        'exact_minus_withheld_pp':float((correct['exact'].astype(float)-correct['withheld'].astype(float)).mean()*100),
        'exact_minus_withheld_group_bootstrap_95ci_pp':[float(x*100) for x in np.quantile(boot_withheld,[.025,.975])],
        'validation_history':history,'gpu_peak_gb':torch.cuda.max_memory_allocated()/1e9}
    write_json(outdir/'heldout.json',result); print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
