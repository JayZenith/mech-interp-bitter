"""Full intervention curriculum with frozen pretrained bilinear encoder + auxiliary margin regression."""
import json,random,hashlib
import numpy as np, torch
from torch import nn
from offline_papers import write_json
from scale_train import setup,read,make,forward,STAGES,quantity,MODELS
from scale_corpus import OUT

def main():
 torch.set_num_threads(4); rev,tok,m,enc=setup('small')
 state=torch.load(OUT.parent/'ops/frozen-bilinear/model.pt',map_location='cpu',weights_only=True)
 enc.load_state_dict(state['encoder']); enc.eval()
 for p in enc.parameters():p.requires_grad_(False)
 # Frozen numeric regressor from the encoder pretraining run.
 reg=nn.Linear(m.config.hidden_size,1); reg.load_state_dict(state['aux_head']); reg.eval()
 for p in reg.parameters():p.requires_grad_(False)
 ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD']; params=[p for p in m.parameters() if p.requires_grad]
 train=read('train'); manifest=json.loads((OUT/'manifest.json').read_text())['splits']; rng=random.Random(681); bins={}
 for stage in STAGES:
  rng.shuffle(train); selected=train if stage=='downstream' else train[:144]
  cuts=[float(f'{x:.8g}') for x in np.quantile([quantity(e,stage) for _,e in train],[.25,.5,.75])]; bins[stage]=cuts
  items=make(selected,stage,cuts,tok); opt=torch.optim.AdamW(params,lr=1e-4); m.train()
  scale=max(1e-4,float(np.std([quantity(e,stage) for _,e in train])))
  for i in range(0,len(items),8):
   b=items[i:i+8]; opt.zero_grad(set_to_none=True)
   logits=forward(m,enc,ids,b)
   # Auxiliary numerical loss on Qwen's bin logits, using expected bin value.
   centers=torch.tensor([min(cuts)]+[(cuts[j]+cuts[j+1])/2 for j in range(2)]+[max(cuts)],dtype=torch.float32)
   expected=(logits.softmax(-1)*centers).sum(-1)
   target=torch.tensor([quantity(e,stage) for _,e in selected[i:i+8]],dtype=torch.float32)
   loss=nn.functional.cross_entropy(logits,torch.tensor([e['label'] for e in b]))+.2*nn.functional.smooth_l1_loss(expected/scale,target/scale)
   loss.backward(); nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True); opt.step()
   if i%128==0:print(stage,i,len(items),float(loss.detach()),flush=True)
 out=OUT/'small-frozen-encoder';out.mkdir(exist_ok=True)
 torch.save({'revision':rev,'bins':bins,'encoder':enc.state_dict(),'adapters':{k:v.detach() for k,v in m.named_parameters() if v.requires_grad}},out/'model.pt')
 held={}
 from scale_train import evaluate
 for split in ('dev','test'):
  data=read(split)
  for task in STAGES:held[split+'/'+task]=evaluate(m,enc,ids,make(data,task,bins[task],tok),task)
 write_json(out/'results.json',{'model':MODELS['small'],'revision':rev,'encoder_source':'frozen-bilinear','aux_weight':.2,'heldout':held})
if __name__=='__main__':main()
