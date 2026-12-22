"""Train a small interface adapter while freezing the encoder and Qwen."""
import hashlib, json, random
import numpy as np
import torch
from torch import nn
from scale_train import setup, read, make, forward, donors, quantity
from scale_corpus import OUT
from offline_papers import write_json


class Projection(nn.Module):
    """Shared residual low-rank map over encoder packet embeddings."""
    def __init__(self, width, rank=64):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(torch.nn.functional.gelu(self.down(x)))


def projected_forward(m, enc, proj, ids, items, condition="exact", replacement=None):
    # Keep the baseline interface and replace only the frozen-encoder embeddings.
    if condition == "exact":
        chosen = items
    else:
        chosen = []
        for i, e in enumerate(items):
            d = replacement[i]
            z = dict(e)
            data = e["evidence"].clone()
            if condition == "shuffled": data[:2] = d["evidence"][:2]
            elif condition == "withheld": data.zero_()
            z["evidence"] = data
            chosen.append(z)
    embeds=[]
    for e in chosen:
        x=proj(enc(e["evidence"]))
        embed=m.get_input_embeddings()
        embeds.append(torch.cat([embed(e["text"]).float(),x,embed(e["suffix"]).float()]))
    ends=torch.tensor([len(x)-1 for x in embeds])
    padded=nn.utils.rnn.pad_sequence(embeds,batch_first=True)
    hs=m.model(inputs_embeds=padded,use_cache=False).last_hidden_state[torch.arange(len(embeds)),ends]
    return nn.functional.linear(hs,m.lm_head.weight[ids].float()).float()


def main():
    torch.set_num_threads(4); torch.manual_seed(2026)
    rev,tok,m,enc=setup('small')
    state=torch.load(OUT/'small-frozen-encoder/model.pt',map_location='cpu',weights_only=True)
    assert state['revision']==rev
    with torch.no_grad():
        for k,v in m.named_parameters():
            if k in state['adapters']: v.copy_(state['adapters'][k])
    enc.load_state_dict(state['encoder']); enc.eval()
    for p in list(enc.parameters())+list(m.parameters()): p.requires_grad_(False)
    ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
    train=read('train'); dev=read('dev'); test=read('test')
    cuts=[float(f'{x:.8g}') for x in np.quantile([quantity(e,'product') for _,e in train],[.25,.5,.75])]
    tr=make(train,'product',cuts,tok); te=make(test,'product',cuts,tok)
    with torch.no_grad():
        z=torch.cat([enc(e['evidence']).flatten().unsqueeze(0) for e in tr])
    probe=nn.Sequential(nn.Linear(z.shape[-1],128),nn.GELU(),nn.Linear(128,4))
    opt=torch.optim.AdamW(probe.parameters(),lr=2e-3,weight_decay=1e-3)
    y=torch.tensor([e['label'] for e in tr])
    for epoch in range(250):
        for ix in torch.randperm(len(tr)).split(32):
            opt.zero_grad(); loss=nn.functional.cross_entropy(probe(z[ix]),y[ix]); loss.backward(); opt.step()
    probe.eval()
    for p in probe.parameters(): p.requires_grad_(False)
    proj=Projection(m.config.hidden_size,64)
    train_opt=torch.optim.AdamW(proj.parameters(),lr=2e-4,weight_decay=1e-3)
    dev_items=make(dev,'product',cuts,tok); dev_donors=donors(dev_items)
    outdir=OUT/'projection-adapter'; outdir.mkdir(exist_ok=True)
    checkpoint=outdir/'resume.pt'; best_path=outdir/'best.pt'; history=[]
    start_epoch=0; best_delta=-float('inf'); best_acc=-float('inf'); stale=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert saved['revision']==rev and saved['cuts']==cuts
        proj.load_state_dict(saved['projection']); train_opt.load_state_dict(saved['optimizer'])
        start_epoch=saved['epoch']; best_delta=saved['best_delta']; best_acc=saved['best_acc']
        stale=saved['stale']; history=saved['history']
    # Train exclusively on train records. Auxiliary probe loss retains the successful
    # numerical readout while Qwen loss teaches the interface to drive frozen Qwen.
    patience=8; epoch=start_epoch
    while stale < patience:
        epoch += 1
        order=torch.randperm(len(tr)); proj.train()
        losses=[]
        batches=order.split(8)
        for bi,ix in enumerate(batches):
            batch=[tr[i] for i in ix.tolist()]
            with torch.no_grad(): raw=torch.stack([enc(e['evidence']) for e in batch])
            pred=projected_forward(m,enc,proj,ids,batch)
            aux=probe(proj(raw).flatten(1))
            labels=torch.tensor([e['label'] for e in batch])
            loss=nn.functional.cross_entropy(pred,labels)+0.5*nn.functional.cross_entropy(aux,labels)
            train_opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(proj.parameters(),1.0,error_if_nonfinite=True); train_opt.step()
            losses.append(float(loss.detach()))
            if (bi+1)%8==0 or bi+1==len(batches):
                print(f'epoch {epoch} train_batch {bi+1}/{len(batches)} loss {np.mean(losses):.5f}',flush=True)
        proj.eval(); exact=[]; shuffled=[]; vloss=[]
        with torch.inference_mode():
            for i in range(0,len(dev_items),8):
                b=dev_items[i:i+8]; yb=torch.tensor([e['label'] for e in b])
                pe=projected_forward(m,enc,proj,ids,b)
                ps=projected_forward(m,enc,proj,ids,b,'shuffled',dev_donors[i:i+8])
                exact.extend(pe.argmax(-1).tolist()); shuffled.extend(ps.argmax(-1).tolist())
                vloss.append(float(nn.functional.cross_entropy(pe,yb)))
        vy=np.array([e['label'] for e in dev_items]); ex=np.array(exact)==vy; sh=np.array(shuffled)==vy
        delta=float((ex.astype(float)-sh.astype(float)).mean()); acc=float(ex.mean())
        improved=(delta>best_delta+1e-6) or (abs(delta-best_delta)<=1e-6 and acc>best_acc+1e-6)
        if improved:
            best_delta,best_acc,stale=delta,acc,0
            torch.save({'revision':rev,'projection':proj.state_dict(),'epoch':epoch,'dev_delta':delta,'dev_exact_accuracy':acc},best_path)
        else: stale+=1
        row={'epoch':epoch,'train_loss':float(np.mean(losses)),'dev_loss':float(np.mean(vloss)),
             'dev_exact_accuracy':acc,'dev_shuffled_accuracy':float(sh.mean()),
             'dev_paired_delta':delta,'best_dev_delta':best_delta,'stale_evaluations':stale}
        history.append(row); print(json.dumps(row),flush=True)
        tmp=checkpoint.with_suffix('.tmp')
        torch.save({'revision':rev,'cuts':cuts,'projection':proj.state_dict(),'optimizer':train_opt.state_dict(),
                    'epoch':epoch,'best_delta':best_delta,'best_acc':best_acc,'stale':stale,'history':history},tmp)
        tmp.replace(checkpoint)
    best=torch.load(best_path,map_location='cpu',weights_only=True); proj.load_state_dict(best['projection']); proj.eval()
    d=donors(te); pred={k:[] for k in ('exact','shuffled')}
    with torch.inference_mode():
        for cond in pred:
            for i in range(0,len(te),8):
                pred[cond].extend(projected_forward(m,enc,proj,ids,te[i:i+8],cond,d[i:i+8]).argmax(-1).tolist())
    labels=np.array([e['label'] for e in te]); groups=np.array([e['group'] for e in te]); out={}
    for cond in pred:
        out[cond]={'correct':int((np.array(pred[cond])==labels).sum()),'accuracy':float((np.array(pred[cond])==labels).mean())}
    delta=(np.array(pred['exact'])==labels).astype(float)-(np.array(pred['shuffled'])==labels).astype(float)
    uniq=np.unique(groups); rng=np.random.default_rng(19); boot=[]
    for _ in range(10000):
        gs=rng.choice(uniq,len(uniq),replace=True); ix=np.concatenate([np.flatnonzero(groups==g) for g in gs]); boot.append(delta[ix].mean())
    result={'task':'immediate product bin','n':len(te),'train_n':len(tr),'checkpoint':'small-frozen-encoder','frozen':['encoder','Qwen base and Q/V adapters','auxiliary readout'],'trained':'shared rank-64 residual projection only','auxiliary':'cross entropy from frozen successful readout','results':out,'paired_delta_pp':float(delta.mean()*100),'paired_group_bootstrap_95ci_pp':[float(x*100) for x in np.quantile(boot,[.025,.975])],'projection_parameters':sum(p.numel() for p in proj.parameters())}
    torch.save({'revision':rev,'projection':proj.state_dict(),'seed':2026},outdir/'projection.pt')
    result['selected_epoch']=best['epoch']; result['validation_history']=history
    write_json(outdir/'heldout.json',result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
