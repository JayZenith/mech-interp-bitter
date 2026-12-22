"""Held-out immediate-product comparison: frozen encoder probe vs trained Qwen."""
import json, random
import numpy as np
import torch
from torch import nn
from scale_train import setup, read, make, forward, donors, quantity
from scale_corpus import OUT
from offline_papers import write_json

def main():
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    rev,tok,m,enc=setup('small')
    state=torch.load(OUT/'small-frozen-encoder/model.pt',map_location='cpu',weights_only=True)
    assert state['revision']==rev
    for k,v in m.named_parameters():
        if k in state['adapters']: v.data.copy_(state['adapters'][k])
    enc.load_state_dict(state['encoder']); enc.eval()
    for p in enc.parameters(): p.requires_grad_(False)
    ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
    train=read('train'); test=read('test')
    cuts=[float(f'{x:.8g}') for x in np.quantile([quantity(e,'product') for _,e in train],[.25,.5,.75])]
    tr=make(train,'product',cuts,tok); te=make(test,'product',cuts,tok)
    # Readout sees only the same frozen numerical embeddings supplied to Qwen.
    with torch.inference_mode(): z=torch.cat([enc(e['evidence']).flatten().unsqueeze(0) for e in tr])
    probe=nn.Sequential(nn.Linear(z.shape[-1],128),nn.GELU(),nn.Linear(128,4))
    opt=torch.optim.AdamW(probe.parameters(),lr=2e-3,weight_decay=1e-3)
    y=torch.tensor([e['label'] for e in tr])
    for epoch in range(250):
        order=torch.randperm(len(tr))
        for ix in order.split(32):
            opt.zero_grad(); loss=nn.functional.cross_entropy(probe(z[ix]),y[ix]); loss.backward(); opt.step()
    d=donors(te); preds={}
    with torch.inference_mode():
        for cond in ('exact','shuffled'):
            preds['probe_'+cond]=[]; preds['qwen_'+cond]=[]
            for start in range(0,len(te),8):
                batch=te[start:start+8]; db=d[start:start+8]
                vals=torch.cat([enc((e['evidence'] if cond=='exact' else torch.cat([db[i]['evidence'][:2],e['evidence'][2:]]))).flatten().unsqueeze(0) for i,e in enumerate(batch)])
                preds['probe_'+cond].extend(probe(vals).argmax(-1).tolist())
                preds['qwen_'+cond].extend(forward(m,enc,ids,batch,cond,db).argmax(-1).tolist())
    labels=np.array([e['label'] for e in te]); groups=np.array([e['group'] for e in te]); result={}
    for model in ('probe','qwen'):
        acc={k:float((np.array(preds[model+'_'+k])==labels).mean()) for k in ('exact','shuffled')}
        correct={k:np.array(preds[model+'_'+k])==labels for k in ('exact','shuffled')}
        delta=correct['exact'].astype(float)-correct['shuffled'].astype(float)
        uniq=np.unique(groups); rng=np.random.default_rng(19); boot=[]
        for _ in range(10000):
            chosen=rng.choice(uniq,len(uniq),replace=True)
            ix=np.concatenate([np.flatnonzero(groups==g) for g in chosen]); boot.append(delta[ix].mean())
        result[model]={'exact_accuracy':acc['exact'],'shuffled_accuracy':acc['shuffled'],'exact_correct':int(correct['exact'].sum()),'shuffled_correct':int(correct['shuffled'].sum()),'paired_delta_pp':float(delta.mean()*100),'paired_group_bootstrap_95ci_pp':[float(x*100) for x in np.quantile(boot,[.025,.975])]}
    write_json(OUT/'encoder-vs-qwen-product.json',{'task':'immediate product bin','n':len(te),'train_n':len(tr),'cuts':cuts,'probe':'2-layer MLP trained on frozen encoder outputs only; no Qwen','qwen_checkpoint':'small-frozen-encoder','results':result})
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
