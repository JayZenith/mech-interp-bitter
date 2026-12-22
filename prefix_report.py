"""Join outcomes after inference and compare paired predictions by scenario group."""
import collections
import json
from pathlib import Path
import numpy as np
from offline_metrics import measures
from offline_papers import OUT,write_json

dst=OUT/"prefix-eval"
rows=json.loads((OUT/"manifest.json").read_text())["entries"]
report={}
lines=["# Before the first generated token","","The paper arm receives the prompt, the shared weight overview, and one prefill overview. Capture stops at the target output-head pre-hook. No output-head operation, logits, selected ID, generated text, future sequence length or future summary enters this arm. Every numerical input has exactly two overview rows. The reference input IDs were checked against every pinned record. A repeated capture for each checkpoint produced identical inputs.","","The prompt-only comparator uses frozen text Qwen. The logits-only comparator uses frozen text Qwen with eight token identities and their pre-generation log probabilities as its only evidence. Additional ablations use paper Qwen with the prompt alone or the numerical summary of the final-position logits alone. All decisions use the original whole-paper development thresholds. No threshold or parameter was fitted here. Test membership is conditional on the earlier matched-pair screen.","","| Cohort | Input | Balanced accuracy | AUROC | TP / positives | FP / negatives |","|---|---|---:|---:|---:|---:|"]
for cohort in ["test","transfer"]:
    rr=[r for r in rows if r["cohort"]==cohort]
    raw=json.loads((dst/(cohort+".json")).read_text())
    more=json.loads((dst/(cohort+"-top8.json")).read_text())
    y=np.array([r["label"] for r in rr])
    pred={k:np.array([raw["scores"][r["id"]][k] for r in rr]) for k in raw["thresholds"]}
    pred["logits_top8"]=np.array([more["scores"][r["id"]] for r in rr])
    ts={**raw["thresholds"],"logits_top8":more["threshold"]}
    stats={k:measures(y,p,ts[k]) for k,p in pred.items()}
    for k,name in [("paper","Prompt + prefill"),("prompt","Prompt only"),("logits_top8","Logits only, top 8"),("paper_prompt_ablation","Prompt only, paper adapter"),("logits","Logits only, numerical sketch")]:
        a=stats[k]
        lines.append(f"| {cohort} | {name} | {a['balanced_accuracy']:.1%} | {a['auroc']:.3f} | {a['tp']}/{a['positive']} | {a['fp']}/{a['negative']} |")
    groups=collections.defaultdict(list)
    for i,r in enumerate(rr):
        groups[r["group"]].append(i)
    blocks=list(groups.values())
    rng=np.random.default_rng(97)
    delta=[]
    for i in range(2000):
        idx=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
        if len(set(y[idx]))==2:
            delta.append([measures(y[idx],pred["paper"][idx],ts["paper"])[m]-measures(y[idx],pred["prompt"][idx],ts["prompt"])[m] for m in ["balanced_accuracy","auroc"]])
    report[cohort]=dict(metrics=stats,thresholds=ts,paired_95ci=np.quantile(delta,[.025,.975],axis=0).tolist())
lines+=["","The full-report classifier was trained with generated answers. AUROC measures ranking across thresholds. Balanced accuracy measures decisions at the frozen thresholds. These are retrospective prefix scores, not timed live warnings."]
(dst/"RESULTS.md").write_text("\n".join(lines)+"\n")
write_json(dst/"metrics.json",report)
