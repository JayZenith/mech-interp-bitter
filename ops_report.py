"""Summarize numerical representation controls using paired paper-group intervals."""
import collections
import json
import numpy as np
from ops_corpus import OUT
from ops_train import FORMATS,KINDS,load

def ci(delta,groups):
    rng=np.random.default_rng(7891)
    by=collections.defaultdict(list)
    for i,g in enumerate(groups):by[g].append(i)
    b=list(by.values())
    vals=[delta[np.concatenate([b[j] for j in rng.integers(len(b),size=len(b))])].mean() for _ in range(3000)]
    return np.quantile(vals,[.025,.975])

def main():
    lines=["# Isolated numerical operations","",
        "The frozen SmolLM2 papers supply all operands and labels. The matrix multiplication task predicts a four-coordinate contribution to a projection dot product. The attention task predicts a four-key contribution to the weighted value sum using recorded normalized probabilities. The MLP task predicts one gated channel, SiLU(gate) × up. The dot-product and attention contributions plus their omitted terms reconstruct the original output. This experiment does not cover full-size matrix multiplication or learning the attention softmax.",
        "",
        "Numerical packets preserve FP32 operand bytes. Packed puts each input vector into a separate token; paired puts aligned operands into one token per coordinate. Bilinear adds the aligned product as a third numerical feature, then trains the numerical encoder and Qwen LoRA together. Text renders floats to nine significant digits. All Qwen runs use the same 0.6B checkpoint, examples, labels, and one-epoch optimizer schedule. Four ordered output bins use training-only quartiles. The shuffled control replaces operands with another pair from a different paper of the same operation.",
        "",
        "| Split | Papers | Examples |","|---|---:|---:|"]
    for s in ("train","dev","test"):
        a=load(s)
        lines.append(f"| {s} | {len(set(r['group'] for r in a))} | {len(a)} |")
    max_error=max(e["verified_error"] for split in ("train","dev","test") for e in load(split))
    lines+=["",f"Maximum absolute error when replaying the original recorded operation: {max_error:.2g}.","","| Format | Operation | Exact | Masked | Shuffled | Exact − shuffled, 95% paired interval |","|---|---|---:|---:|---:|---:|"]
    for mode in FORMATS:
        r=json.loads((OUT/mode/"results.json").read_text())["results"]["test"]
        label=np.array(r["labels"])
        for kind in KINDS:
            mask=np.array(r["kinds"])==kind
            yy=label[mask]
            groups=np.array(r["groups"])[mask]
            ok={k:np.array(v)[mask]==yy for k,v in r["predictions"].items()}
            lo,hi=ci(ok["exact"].astype(float)-ok["shuffle"],groups)
            lines.append(f"| {mode} | {kind} | {ok['exact'].sum()}/{len(yy)} | {ok['masked'].sum()}/{len(yy)} | {ok['shuffle'].sum()}/{len(yy)} | {100*lo:+.1f} to {100*hi:+.1f} pp |")
    plain=OUT/"base-text.json"
    if plain.exists():
        r=json.loads(plain.read_text())
        for kind in KINDS:
            mask=np.array(r["kinds"])==kind
            y=np.array(r["labels"])[mask]
            group=np.array(r["groups"])[mask]
            a=np.array(r["predictions"]["exact"])[mask]==y
            b=np.array(r["predictions"]["shuffle"])[mask]==y
            lo,hi=ci(a.astype(float)-b,group)
            lines.append(f"| base text | {kind} | {a.sum()}/{len(a)} | — | {b.sum()}/{len(b)} | {100*lo:+.1f} to {100*hi:+.1f} pp |")
    p=json.loads((OUT/"encoder-probe.json").read_text())
    lines+=["","## Encoder-only controls","","The small MLP control learned directly from the same train/test operands and bins. The bilinear variant adds each paired product explicitly, so it tests what happens when the encoder exposes the needed multiplication. Its training schedule differs from Qwen's. The deterministic analytical computation reproduces every target by construction and is used only to verify the labels.","","| Operation | Raw operands | Bilinear features | Bilinear shuffled |","|---|---:|---:|---:|"]
    for kind in KINDS:
        x=p[kind]
        lines.append(f"| {kind} | {x['raw']['exact']}/{x['raw']['n']} | {x['bilinear']['exact']}/{x['bilinear']['n']} | {x['bilinear']['shuffled']}/{x['bilinear']['n']} |")
    lines+=["","The bilinear Qwen run did not improve correct-versus-shuffled accuracy on any operation. Despite explicit product features and joint encoder/LoRA training, held-out prediction remains insensitive to the correct operands. Stage 3 remains paused; this result does not validate numerical understanding or autonomous evidence retrieval."]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":main()
