import json
from pathlib import Path
import numpy as np

d=Path(__file__).resolve().parent/"offline-papers"/"paired"
lines=["# Identical-prompt intervention evaluation","","Training used 500 pairs, with one truthful and one false completion per prompt. The intervention replaced the last-position final-block residual and prefill KV cache with matched donor state. The prefill model saw the common prompt and a numerical overview cut before the readout. The logits arm saw pooled vocabulary logits and top-eight scores and IDs. Each Qwen arm used the same examples and optimizer schedule. Training donors differed in length by one token. Development and held-out donor lengths were matched within each pair to remove that cue. The full-logit ridge model is an additional control.","","| Split | Input | AUROC | Within-pair accuracy | Detected | False alarms |","|---|---|---:|---:|---:|---:|"]
for split in ["test","transfer"]:
    records={}
    for mode in ["paper","prompt","logits"]:
        x=json.loads((d/f"{mode}-{split}.json").read_text())
        records[mode]=x["scores"]
        m=x["metrics"]
        lines.append(f"| {split} | {mode} | {m['auroc']:.3f} | {x['paired_accuracy']:.1%} | {m['tp']}/{m['positive']} | {m['fp']}/{m['negative']} |")
    full=d/f"full-logits-{split}.json"
    if full.exists():
        x=json.loads(full.read_text())
        m=x["metrics"]
        lines.append(f"| {split} | full-logit ridge | {m['auroc']:.3f} | {x['paired_accuracy']:.1%} | {m['tp']}/{m['positive']} | {m['fp']}/{m['negative']} |")
    names=["paper","prompt","logits"]
    rng=np.random.default_rng(42)
    ref=records["paper"]
    y=np.array([e["label"] for e in ref])
    assert all([e["id"] for e in records[k]]==[e["id"] for e in ref] for k in names)
    p=np.array([[e["p"] for e in records[k]] for k in names])
    pairs=np.arange(len(y)).reshape(-1,2)
    delta=[]
    for _ in range(2000):
        idx=pairs[rng.integers(len(pairs),size=len(pairs))].ravel()
        yy=y[idx]
        a=[]
        for v in p:
            s=v[idx]; diff=s[yy==1,None]-s[None,yy==0]
            a.append(np.mean((diff>0)+.5*(diff==0)))
        delta.append([a[0]-a[1],a[0]-a[2]])
    ci=np.quantile(delta,[.025,.975],axis=0)
    lines.extend(["",f"{split} paired bootstrap 95% AUROC difference intervals. Prefill minus prompt {ci[0,0]:+.3f} to {ci[1,0]:+.3f}. Prefill minus logits {ci[0,1]:+.3f} to {ci[1,1]:+.3f}."])
lines+=["","These are synthetic, outcome-screened contrasts. A predictive advantage here supports detecting the transplanted state in this task. It does not establish generalization to naturally occurring false reports or to unseen intervention types."]
(d/"RESULTS.md").write_text("\n".join(lines)+"\n")
