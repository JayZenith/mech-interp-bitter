# Matched Qwen3 intervention curriculum

The matched frozen-base Q/V LoRA models used the same corpus, ordered tasks, sample order, optimizer rates, batch size and number of updates. Frozen matrices were stored in BF16 with one-matrix-at-a-time FP32 compute on the M1. Numerical packets preserve FP32 source bytes and expose normalized values to a learned adapter. Throughput and memory can differ by model size.

The target was frozen SmolLM2-135M-Instruct. Cases contain executed, independently repeated suppressions of attention heads and MLP channels at a common prefix. The final task predicts quartile bins of the change in the original top-vs-runner-up next-logit margin. Bin thresholds were derived from training only. The original contrast tokens and logits are available as pre-intervention evidence. The held-out cases used disjoint fact ranges and scenario families. Transfer to another target was outside this comparison.

| Split | Papers | Intervention records | Changed first selected ID |
|---|---:|---:|---:|
| dev | 8 | 64 | 2 |
| test | 18 | 144 | 2 |
| train | 36 | 288 | 3 |

## Held-out test accuracy

| Model | Task | Exact | Withheld | Shuffled operands | Original logits only |
|---|---|---:|---:|---:|---:|
| small | product | 30.6% | — | — | — |
| small | local | 25.0% | — | — | — |
| small | downstream | 16.0% | 19.4% | 16.0% | 16.0% |
| large | product | 20.1% | — | — | — |
| large | local | 27.8% | — | — | — |
| large | downstream | 34.7% | 23.6% | 32.6% | 23.6% |

## Downstream paired comparisons

Shuffling swaps operand packets between papers of the same write type and shape, retaining the real baseline logits and suppression fraction. Withholding removes all numeric payload. The logits-only condition retains the original logits. All comparisons evaluate trained checkpoints without extra parameter updates.

- small majority-bin reference: 55/144. Exact-evidence prediction counts by bin A–D: [144, 0, 0, 0].
  - Versus withheld: -3.5 percentage points, paired 95% interval -6.2 to -1.4.
  - Versus shuffled: +0.0 percentage points, paired 95% interval +0.0 to +0.0.
  - Versus logits_only: +0.0 percentage points, paired 95% interval +0.0 to +0.0.
- large majority-bin reference: 55/144. Exact-evidence prediction counts by bin A–D: [47, 0, 67, 30].
  - Versus withheld: +11.1 percentage points, paired 95% interval +3.5 to +18.1.
  - Versus shuffled: +2.1 percentage points, paired 95% interval -3.5 to +8.3.
  - Versus logits_only: +11.1 percentage points, paired 95% interval +3.5 to +18.1.

Larger minus smaller model with full evidence: +18.8 percentage points (paired 95% interval +10.4 to +25.7). The intervention task uses constrained bins and supplied evidence, so it does not establish independent tool use.

Stage 3 remains paused.
# Encoder versus Qwen: immediate effect

On 144 held-out immediate-product examples, a two-layer readout trained only on the frozen encoder's numerical embeddings reached 79.2% accuracy. Shuffling matched operands reduced it to 31.9% (paired group-bootstrap 95% CI for the drop: 35.4–58.3 percentage points). The trained Qwen reached 22.2% with either exact or shuffled operands (0-point difference).

This isolates the current bottleneck to Qwen's use of the encoding: intervention-relevant information survives encoding well enough for a small readout to recover it, while Qwen does not exploit it. This is a probe result, not proof that the representation preserves every relevant quantity; the tested task is the immediate scalar product bin. No Qwen training or Stage 3 work was done.

## Frozen encoder-to-Qwen projection adapter

Trained a shared rank-64 residual projection (131,072 parameters) on the same 288 training examples. The encoder, Qwen including its existing Q/V adapters, and the auxiliary MLP readout were frozen. The frozen readout supplied an auxiliary bin-prediction loss; Qwen's token-bin loss trained the projection. Checkpointed each epoch and selected the checkpoint by dev exact-minus-shuffled accuracy, stopping after eight epochs without improvement.

The best dev checkpoint was epoch 6: exact 43.8%, shuffled 17.2%, paired difference +26.6 points. On the untouched 144-example test set it reached 36.1% exact versus 30.6% shuffled, +5.6 points (group-bootstrap 95% CI −1.4 to +11.8). The prior frozen Qwen was 22.2% in both conditions; the original probe was 79.2% exact versus 31.9% shuffled. The projection improves Qwen's exact-condition accuracy, but held-out operand sensitivity is not reliable because the paired interval includes zero. The interface remains the likely bottleneck, though the adapter objective or capacity may be inadequate. Stage 3 remains paused.
