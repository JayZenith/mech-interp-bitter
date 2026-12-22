"""Sequential chain curriculum: advance only when held-out exact beats shuffled."""
import json,random,collections
import numpy as np,torch
from scale_train import setup,read,make,forward,donors,quantity,STAGES
from scale_corpus import OUT
from offline_papers import write_json

def main():
 torch.set_num_threads(4); rev,tok,m,enc=setup('small')
 s=torch.load(OUT.parent/'ops/frozen-bilinear/model.pt',map_location='cpu',weights_only=True);enc.load_state_dict(s['encoder']);enc.eval()
 for p in enc.parameters():p.requires_grad_(False)
 ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD'];params=[p for p in m.parameters() if p.requires_grad]
 train=read('train');test=read('test');rng=random.Random(681);results={}
 for stage in STAGES:
  rng.shuffle(train);cuts=[float(f'{x:.8g}') for x in np.quantile([quantity(e,stage) for _,e in train],[.25,.5,.75])]
  items=make(train if stage=='downstream' else train[:144],stage,cuts,tok);opt=torch.optim.AdamW(params,lr=1e-4);m.train()
  for i in range(0,len(items),8):
   b=items[i:i+8];opt.zero_grad(set_to_none=True);z=forward(m,enc,ids,b)
   loss=torch.nn.functional.cross_entropy(z,torch.tensor([e['label'] for e in b]));loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
  h=make(test,stage,cuts,tok);d=donors(h);pred={}
  with torch.inference_mode():
   for cond in ('exact','shuffled'):
    pred[cond]=[]
    for i in range(0,len(h),8):pred[cond]+=forward(m,enc,ids,h[i:i+8],cond,d[i:i+8]).argmax(-1).tolist()
  y=np.array([e['label'] for e in h]);a=np.array(pred['exact'])==y;b=np.array(pred['shuffled'])==y;delta=a.astype(float)-b
  # paired bootstrap by independent paper group
  groups=np.array([e['group'] for e in h]);uniq=np.unique(groups);rr=np.random.default_rng(19);means=[]
  for _ in range(5000):
   chosen=rr.choice(uniq,len(uniq),replace=True);ix=np.concatenate([np.where(groups==g)[0] for g in chosen]);means.append(delta[ix].mean())
  lo,hi=np.quantile(means,[.025,.975]);results[stage]={'n':len(y),'exact':int(a.sum()),'shuffled':int(b.sum()),'delta_pp':float(delta.mean()*100),'ci_pp':[float(lo*100),float(hi*100)]}
  print(stage,results[stage],flush=True)
  if lo<=0:break
 write_json(OUT/'chain-gate.json',{'encoder':'frozen bilinear pretrain','stages':results,'advanced_to_final_logits':'downstream' in results})
if __name__=='__main__':main()
