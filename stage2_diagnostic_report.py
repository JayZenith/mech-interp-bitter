import collections
import json
from pathlib import Path
import numpy as np

d=Path(__file__).resolve().parent/"stages"/"stage2"
runs=[json.loads((d/f"diagnostic-{seed}.json").read_text()) for seed in (5,17)]
audit=json.loads((d/"grader-audit.json").read_text())
tasks=("retrieval","dependency","intervention")
lines=["# Stage 2 diagnostic","","The prior free-form gate mixed action schema production with numerical skill. No prior response produced an accepted call. The revised diagnostic uses single-token A–D answers, balanced correct positions and exact match. It measures the isolated decisions. It is not a free-form tool-use test.","",f"The host grader returned exact bytes for {audit['exact_controls']}/{audit['exact_controls']} positive controls and distinguished all one-value-offset negative controls. The earlier pretraining and SFT model responses yielded {audit['formatting']['base']['parsed']} and {audit['formatting']['sft']['parsed']} parseable calls, respectively, and none passed the tool contract.","","## Simplified base controls","","| Control | Expected | Constrained | Free generation |","|---|---|---|---|"]
for i,r in enumerate(runs[0]["simplified"],1):
    lines.append(f"| {i} | {r['expected']} | {r['constrained']} | {r['parsed'] or 'unparseable'} |")
lines+=["","## Small-corpus overfit and held-out evaluation","","Two runs used the same 24 examples (8 per skill) and initialization, and different batch permutations. Each trained retrieval, then dependency tracing, then intervention prediction, with a fresh optimizer at each transition. The 60 held-out decisions per skill cover 12 papers and exclude the six papers used for the prior teacher-forced loss check. Paper-group bootstrap intervals account for multiple decisions per paper.","","| Seed | Skill | Train after skill SFT | Base held out | After skill SFT | After all skills | Held-out change, 95% bootstrap interval |","|---|---|---:|---:|---:|---:|---:|"]
for r in runs:
    for k in tasks:
        labels=np.array(r["labels"][k])
        base=np.array(r["stages"]["base"]["heldout"][k])==labels
        after=np.array(r["stages"][k]["heldout"][k])==labels
        final=np.array(r["stages"]["intervention"]["heldout"][k])==labels
        tr=np.array(r["stages"][k]["train"][k])==r["stages"][k]["train_labels"][k]
        grouped=collections.defaultdict(list)
        for j,g in enumerate(r["groups"][k]):grouped[g].append(j)
        blocks=list(grouped.values())
        rng=np.random.default_rng(614)
        dif=after.astype(float)-base
        b=[dif[np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])].mean() for _ in range(3000)]
        lo,hi=np.quantile(b,[.025,.975])
        lines.append(f"| {r['seed']} | {k} | {tr.sum()}/{len(tr)} | {base.sum()}/{len(base)} | {after.sum()}/{len(after)} | {final.sum()}/{len(final)} | {100*lo:+.1f} to {100*hi:+.1f} pp |")
lines+=["","Retrieval selects the request matching a specified range. Dependency tracing identifies the activation operand from recorded parents. Intervention prediction uses the same supplied exact activation values and INT8 weight blocks for both models. Open-ended evidence discovery and syntax generation need separate validation. Stage 3 remains paused."]
native=d/"grader-native-chat.json"
if native.exists():
    n=json.loads(native.read_text())
    lines+=["",f"Using Qwen3's native non-thinking chat template and rotating the answer order, the base model answered {n['correct']}/{len(n['rows'])} simplified controls correctly and produced {n['parseable']}/{len(n['rows'])} parseable responses. The plain prefix controls above used a five-token free generation limit."]
ablation=d/"diagnostic-ablation.json"
if ablation.exists():
    a=json.loads(ablation.read_text())
    lines+=["","## Intervention numerical-input ablation","","| Model | Split | Exact | Zeroed numeric tokens | Shuffled numeric lanes |","|---|---|---:|---:|---:|"]
    for model,v in a.items():
        for part,m in v.items():
            n=8 if part=="train" else 60
            lines.append(f"| {model} | {part} | {m['exact']}/{n} | {m['zero_numeric']}/{n} | {m['shuffle_numeric']}/{n} |")
    lines+=["","Only the numeric payload was changed in the shuffle. Both controls retain the prompt, addresses and tool framing. The fixed numerical bridge was not pretrained to express the reserved numeric lanes in terms Qwen already uses. Supplying the tested local operand slice and weight block does not provide a complete account of downstream computation. This result cannot distinguish an input coverage failure from a numerical encoding or learning failure."]
(d/"DIAGNOSTIC.md").write_text("\n".join(lines)+"\n")
