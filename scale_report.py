"""Paired group bootstrap for matched size and numerical-access comparisons."""
import collections
import itertools
import json
from pathlib import Path
import numpy as np
from scale_corpus import OUT
from scale_train import read

def intervals(delta,groups):
    grouped=collections.defaultdict(list)
    for i,g in enumerate(groups):grouped[g].append(i)
    blocks=list(grouped.values())
    rng=np.random.default_rng(841)
    scores=[]
    for _ in range(4000):
        idx=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
        scores.append(delta[idx].mean())
    return np.quantile(scores,[.025,.975]).tolist()

def main():
    manifest=json.loads((OUT/"manifest.json").read_text())
    vals={s:json.loads((OUT/s/"results.json").read_text()) for s in ["small","large"]}
    lines=["# Matched Qwen3 intervention curriculum","","The matched frozen-base Q/V LoRA models used the same corpus, ordered tasks, sample order, optimizer rates, batch size and number of updates. Frozen matrices were stored in BF16 with one-matrix-at-a-time FP32 compute on the M1. Numerical packets preserve FP32 source bytes and expose normalized values to a learned adapter. Throughput and memory can differ by model size.","",
           "The target was frozen SmolLM2-135M-Instruct. Cases contain executed, independently repeated suppressions of attention heads and MLP channels at a common prefix. The final task predicts quartile bins of the change in the original top-vs-runner-up next-logit margin. Bin thresholds were derived from training only. The original contrast tokens and logits are available as pre-intervention evidence. The held-out cases used disjoint fact ranges and scenario families. Transfer to another target was outside this comparison.","",
           "| Split | Papers | Intervention records | Changed first selected ID |","|---|---:|---:|---:|"]
    for k,v in manifest["splits"].items():
        changed=sum(e["next_id_changed"] for _,e in read(k))
        lines.append(f"| {k} | {len(v)} | {8*len(v)} | {changed} |")
    lines+=["","## Held-out test accuracy","","| Model | Task | Exact | Withheld | Shuffled operands | Original logits only |","|---|---|---:|---:|---:|---:|"]
    summary={}
    for model,x in vals.items():
        summary[model]={}
        for stage in ["product","local","downstream"]:
            a=x["heldout"]["test/"+stage]
            y=np.array(a["labels"])
            scores={k:float(np.mean(np.array(v)==y)) for k,v in a["predictions"].items()}
            summary[model][stage]=scores
            lines.append(f"| {model} | {stage} | "+" | ".join(f"{scores[k]:.1%}" if k in scores else "—" for k in ["exact","withheld","shuffled","logits_only"])+" |")
    lines+=["","## Downstream paired comparisons","","Shuffling swaps operand packets between papers of the same write type and shape, retaining the real baseline logits and suppression fraction. Withholding removes all numeric payload. The logits-only condition retains the original logits. All comparisons evaluate trained checkpoints without extra parameter updates.",""]
    for model,x in vals.items():
        r=x["heldout"]["test/downstream"]
        y=np.array(r["labels"])
        exact=np.array(r["predictions"]["exact"])==y
        majority=collections.Counter(y).most_common(1)[0][1]
        pred=collections.Counter(r["predictions"]["exact"])
        lines.append(f"- {model} majority-bin reference: {majority}/{len(y)}. Exact-evidence prediction counts by bin A–D: {[pred[i] for i in range(4)]}.")
        for ablation in ("withheld","shuffled","logits_only"):
            delta=exact.astype(float)-(np.array(r["predictions"][ablation])==y)
            lo,hi=intervals(delta,r["groups"])
            lines.append(f"  - Versus {ablation}: {delta.mean()*100:+.1f} percentage points, paired 95% interval {lo*100:+.1f} to {hi*100:+.1f}.")
    s=vals["small"]["heldout"]["test/downstream"]
    l=vals["large"]["heldout"]["test/downstream"]
    assert l["labels"]==s["labels"] and l["groups"]==s["groups"]
    y=np.array(s["labels"])
    delta=(np.array(l["predictions"]["exact"])==y).astype(float)-(np.array(s["predictions"]["exact"])==y)
    lo,hi=intervals(delta,s["groups"])
    lines.extend(["",f"Larger minus smaller model with full evidence: {delta.mean()*100:+.1f} percentage points (paired 95% interval {lo*100:+.1f} to {hi*100:+.1f}). The intervention task uses constrained bins and supplied evidence, so it does not establish independent tool use.","","Stage 3 remains paused."])
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()
