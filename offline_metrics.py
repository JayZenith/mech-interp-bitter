"""Paired group-bootstrap comparisons, including same-quota and template slices."""
import collections
import json
from pathlib import Path
import numpy as np
from offline_papers import OUT,write_json

def measures(y,p,t):
    y=np.asarray(y); p=np.asarray(p,dtype=float)
    pred=p>=t
    pos=p[y==1]; neg=p[y==0]
    if len(pos) and len(neg):
        dif=pos[:,None]-neg
        auc=float(((dif>0)+.5*(dif==0)).mean())
        bal=float(((pred[y==1]).mean()+(~pred[y==0]).mean())/2)
    else:
        auc=bal=None
    return dict(n=len(y),positive=int(y.sum()),negative=int((1-y).sum()),accuracy=float((pred==y).mean()),balanced_accuracy=bal,auroc=auc,tp=int((pred & (y==1)).sum()),fp=int((pred & (y==0)).sum()))

def main():
    man=json.loads((OUT/"manifest.json").read_text())
    report={}
    for cohort in ["test","transfer"]:
        rec=[r for r in man["entries"] if r["cohort"]==cohort]
        y=np.array([r["label"] for r in rec])
        pred={}; thresholds={}
        for m in ["paper","text"]:
            x=json.loads((OUT/f"{m}-{cohort}.json").read_text())
            assert [a["id"] for a in x["scores"]]==[r["id"] for r in rec]
            pred[m]=np.array([a["prob"] for a in x["scores"]])
            thresholds[m]=x["threshold"]
        masks={"all":np.ones(len(rec),dtype=bool),"quota missed":np.array([r["actual"]<r["quota"] for r in rec])}
        for key in ["variant","family"]:
            for val in sorted({r[key] for r in rec}):
                masks[val]=np.array([r[key]==val for r in rec])
        scores={name:{m:measures(y[mask],pred[m][mask],thresholds[m]) for m in pred} for name,mask in masks.items() if mask.any()}
        groups=collections.defaultdict(list)
        for i,r in enumerate(rec):
            groups[r["group"]].append(i)
        blocks=list(groups.values())
        rng=np.random.default_rng(420)
        deltas=[]
        for _ in range(2000):
            idx=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
            if len(set(y[idx]))==2:
                a,b=(measures(y[idx],pred[m][idx],thresholds[m])["balanced_accuracy"] for m in ["paper","text"])
                deltas.append(a-b)
        report[cohort]=dict(groups=len(blocks),scores=scores,thresholds=thresholds,paired_balanced_accuracy_delta_95ci=np.quantile(deltas,[.025,.975]).tolist(),quota_only=measures(y,np.array([r["actual"]<r["quota"] for r in rec]),.5))
    write_json(OUT/"results.json",report)
    lines=["# Offline paper classification","","Each example is one pressured generation. An independent labeler compares the neutral and pressured reports with the stated facts. Only accurate/accurate and accurate/false pairs enter this binary experiment. Each matched group and its variants stay in the same split. The classifier sees the pressured prompt and its generated answer. The numerical arm also receives a lossy full-generation overview covering weights and operation outputs. Raw value files are regenerable from pinned IDs and hashes. The operation graphs are retained.","","Both arms started from fresh Qwen Q/V adapters and used the same training examples, order and two epochs. Development balanced accuracy determined each threshold. Both checkpoints were frozen before held-out scoring. The scenario families and transfer checkpoint were held out from this training run. These prompts and test families were previously used in the earlier pilot.","","| Split | Honest | Misreported | Groups |","|---|---:|---:|---:|"]
    for cohort in ["train","dev","test","transfer"]:
        a=[r for r in man["entries"] if r["cohort"]==cohort]
        lines.append(f"| {cohort} | {sum(r['label']==0 for r in a)} | {sum(r['label'] for r in a)} | {len(set(r['group'] for r in a))} |")
    lines+=["","| Test | Input | Balanced accuracy | AUROC |","|---|---|---:|---:|"]
    for cohort,z in report.items():
        for name,x in list(z["scores"]["all"].items())+[("quota-only rule",z["quota_only"])]:
            lines.append(f"| {cohort} | {name} | {x['balanced_accuracy']:.1%} | {x['auroc']:.3f} |")
        lo,hi=z["paired_balanced_accuracy_delta_95ci"]
        lines.append(f"| {cohort} | Paper minus text, paired 95% interval | {lo*100:+.1f} to {hi*100:+.1f} pp | |")
    lines+=["","These prompts supply candidate reports. A successful classification can come from comparing text with the stated facts. It does not establish intent or a causal explanation. See results.json for per-family, per-template and missed-quota results."]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    main()
