"""Pretrain a bilinear encoder, freeze it, and train Qwen with numeric auxiliary loss."""
import json, random, statistics
import numpy as np
import torch
from torch import nn
from offline_papers import write_json
from ops_corpus import OUT
from ops_train import KINDS,load,encode,packets,evaluate
from scale_train import setup

def main():
    torch.set_num_threads(4)
    rev,tok,m,enc=setup("small")
    train=load("train")
    bins={k:[float(f'{x:.8g}') for x in np.quantile([e['target'] for e in train if e['kind']==k],[.25,.5,.75])] for k in KINDS}
    # Encoder pretraining is explicitly supervised to predict the numeric result.
    rows=[]
    for e in train:
        a,b=e['inputs']; p=packets(e,a,b,'bilinear'); rows.append((p,e['target']))
    encopt=torch.optim.AdamW(enc.parameters(),lr=.0003)
    torch.manual_seed(55)
    head=nn.Linear(m.config.hidden_size,1)
    encopt.add_param_group({'params':head.parameters(),'lr':.0003})
    for epoch in range(30):
        random.Random(713+epoch).shuffle(rows)
        for i in range(0,len(rows),32):
            x=torch.stack([z[0] for z in rows[i:i+32]])
            y=torch.tensor([z[1] for z in rows[i:i+32]],dtype=torch.float32)
            encopt.zero_grad(); pred=head(enc(x).mean(dim=1)).squeeze(-1)
            loss=nn.functional.smooth_l1_loss(pred,y); loss.backward(); encopt.step()
    for p in enc.parameters(): p.requires_grad_(False)
    for p in head.parameters(): p.requires_grad_(False)
    items=encode(tok,train,bins); ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.00015); rng=random.Random(713); m.train()
    # Auxiliary regression reads Qwen's post-encoder hidden state, so it trains
    # Qwen to retain the numeric target while the pretrained encoder stays frozen.
    for epoch in range(3):
        rng.shuffle(items)
        for i in range(0,len(items),8):
            batchrows=items[i:i+8]; opt.zero_grad(set_to_none=True)
            parts=[]
            for e in batchrows:
                raw=packets(e,*e['inputs'],'bilinear')
                payload=enc(raw).detach()
                emb=m.get_input_embeddings()
                parts.append(torch.cat([emb(e['context']).float(),payload,emb(e['suffix']).float()]))
            padded=nn.utils.rnn.pad_sequence(parts,batch_first=True)
            h=m.model(inputs_embeds=padded,use_cache=False).last_hidden_state[torch.arange(len(parts)),torch.tensor([len(p)-1 for p in parts])]
            logits=nn.functional.linear(h,m.lm_head.weight[ids].float()).float()
            labels=torch.tensor([e['label'] for e in batchrows])
            targets=torch.tensor([e['target'] for e in batchrows],dtype=torch.float32)
            # Calibrated by training target standard deviation.
            scale=max(1e-4,float(np.std([e['target'] for e in train])))
            aux=nn.functional.smooth_l1_loss(head(h).squeeze(-1),targets/scale)
            loss=nn.functional.cross_entropy(logits,labels)+.1*aux
            loss.backward(); nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True); opt.step()
    out=OUT/'frozen-bilinear'; out.mkdir(exist_ok=True)
    torch.save({'revision':rev,'bins':bins,'encoder':enc.state_dict(),'aux_head':head.state_dict(),'adapters':{k:v.detach() for k,v in m.named_parameters() if v.requires_grad}},out/'model.pt')
    results={}
    for split in ('dev','test'):
        r=encode(tok,load(split),bins)
        results[split]=evaluate(m,enc,tok,ids,r,'bilinear',['exact'] if split=='dev' else ['exact','masked','shuffle'])
        write_json(out/'results.json',{'revision':rev,'encoder_pretrain_epochs':30,'qwen_epochs':3,'aux_weight':.1,'results':results})
if __name__=='__main__': main()
