"""Additional full-vector logits control, with ridge strength selected on development only."""
import json
import numpy as np
import torch
from paired_corpus import DEST
from offline_metrics import measures
from offline_papers import write_json
from transformers import AutoTokenizer
from screen import MODEL,REV,ROOT

def dataset(split):
    ids=[]
    labels=[]
    x=[]
    for row in map(json.loads,(DEST/(split+".jsonl")).read_text().splitlines()):
        for item in row["records"]:
            ids.append(item["id"])
            labels.append(item["label"])
            with np.load(DEST/(item["id"]+".npz")) as data:
                x.append(data["logits"])
    return ids,np.asarray(labels),torch.from_numpy(np.stack(x))

if __name__=="__main__":
    torch.set_num_threads(4)
    _,labels,train=dataset("train")
    _,dev_y,dev=dataset("dev")
    mean=train.mean(0)
    train-=mean
    gram=train@train.T/train.shape[1]
    diag=torch.eye(len(train))
    dev_kernel=(dev-mean)@train.T/train.shape[1]
    options=[]
    for reg in [.01,.1,1,10,100]:
        beta=torch.linalg.solve(gram+reg*diag,torch.from_numpy(labels).float()-.5)
        scores=(dev_kernel@beta).numpy()
        options.append((measures(dev_y,scores,0)["auroc"],reg,beta,scores))
    _,reg,beta,scores=max(options,key=lambda x:(x[0],x[1]))
    cutoff=min((t for t in np.unique(np.r_[scores.astype(float),np.nextafter(float(scores.max()),np.inf)]) if (scores[dev_y==0].astype(float)>=t).mean()<=.05),key=lambda t:(-(scores[dev_y==1].astype(float)>=t).mean(),(scores[dev_y==0].astype(float)>=t).mean(),t))
    coef=train.T@beta/train.shape[1]
    transfer=json.loads((ROOT/"transfer.json").read_text())
    train_vocab=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True).get_vocab()
    test_vocab=AutoTokenizer.from_pretrained(transfer["target"],revision=transfer["revision"],local_files_only=True).get_vocab()
    if train_vocab!=test_vocab:
        aligned=torch.zeros_like(coef)
        offset=0.
        for token,i in train_vocab.items():
            if token in test_vocab:
                aligned[test_vocab[token]]=coef[i]
                offset+=float(mean[i]*coef[i])
    for split in ["test","transfer"]:
        ids,y,x=dataset(split)
        p=(x@aligned-offset if split=="transfer" and train_vocab!=test_vocab else (x-mean)@coef).numpy().astype(float)
        pairs=np.arange(len(y)).reshape(-1,2)
        diff=(p[pairs[:,0]]-p[pairs[:,1]])*(2*y[pairs[:,0]]-1)
        write_json(DEST/f"full-logits-{split}.json",dict(metrics=measures(y,p,cutoff),paired_accuracy=float(np.mean((diff>0)+.5*(diff==0))),regularization=reg,threshold=float(cutoff),scores=dict(zip(ids,map(float,p)))))
