# Expanded stage 1 results

18 additional development papers passed byte-exact replay. The tests covered 108 Q-projection coordinates across six layers and 270 intervention sites across five layers. Every expanded paper remains on the Mac.

## Operation reconstruction

| Operation | Coordinates or slices | Exact MAE | INT8 MAE | Block mean MAE |
|---|---:|---:|---:|---:|
| Q projection | 108 | 1.4391e-07 | 0.0096278 | 0.26504 |
| aten.add.Tensor | 54 | 0 | 2.1098 | 57.247 |
| aten.cos.default | 54 | 0 | 0 | 0 |
| aten.mul.Tensor | 54 | 0 | 0.021413 | 0.86087 |
| aten.rsqrt.default | 54 | 0 | 0.0088124 (18 nonfinite) | 0.731 |
| aten.silu.default | 54 | 0 | 0.0058379 | 0.60665 |
| aten.sin.default | 54 | 0 | 0 | 0 |
| aten.softmax.int | 54 | 0 | 0.00021332 | 0.029562 |
| aten.softmax.int (masked row) | 54 | 0 | 0.028948 | NA (54 nonfinite) |

Across 54 masked attention rows, excluding mask sentinels from INT8 scale selection and restoring them exactly lowered softmax MAE to 0.000132. This tests mask-aware reconstruction. The stage 1 block-mean codec produced nonfinite outputs on these rows.

## Intervention fidelity

| Write type | Edits | Exact changed generated sequence | INT8 sequence mismatches | Block mean sequence mismatches | INT8 / block mean next-logit effect error |
|---|---:|---:|---:|---:|---:|
| head | 90 | 8 | 0 | 8 | 0.0079316 / 0.79638 |
| channel | 90 | 26 | 0 | 26 | 0 / 1.8121 |
| channel_nonmax | 90 | 0 | 0 | 0 | 0.0010872 / 0.032849 |

Effects are measured by executing reconstructed suppressions through the target. The logit error is the mean infinity norm versus exact suppression. Channel maxima align with INT8 block scales by construction. The nonmaximum channel control selects the 80th percentile by magnitude. The experiment does not validate arbitrary writes.

## Independent Qwen3 retrieval

The untrained checkpoint saw four candidate coordinates in randomized order. It had two attempts to issue its own dependency or read requests. The strongest candidate was determined in advance by exact intervention replay and hidden from Qwen. No logits or future operations were in the accessible prefix. The index-only control used the same tool access and candidate catalog.

| Input | Cases | Cases with an accepted call | Strongest site touched | Exact edited slice retrieved |
|---|---:|---:|---:|---:|
| overview | 12 | 0 | 0 | 0 |
| index_only | 12 | 0 | 0 | 0 |

This measures constrained evidence acquisition on a known candidate set. A single random candidate would hit the strongest site 25% of the time. Touching a site can be a dependency query and does not imply retrieving its operand. No SFT was performed.

A constrained four-way menu removes tool syntax as a source of failure. The selected option was executed as a real exact read.

| Menu input | Strongest operand selected |
|---|---:|
| overview | 2/18 |
| index_only | 2/18 |
