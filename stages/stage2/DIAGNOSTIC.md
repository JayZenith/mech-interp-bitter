# Stage 2 diagnostic

The prior free-form gate mixed action schema production with numerical skill. No prior response produced an accepted call. The revised diagnostic uses single-token A–D answers, balanced correct positions and exact match. It measures the isolated decisions. It is not a free-form tool-use test.

The host grader returned exact bytes for 72/72 positive controls and distinguished all one-value-offset negative controls. The earlier pretraining and SFT model responses yielded 0 and 1 parseable calls, respectively, and none passed the tool contract.

## Simplified base controls

| Control | Expected | Constrained | Free generation |
|---|---|---|---|
| 1 | B | D | unparseable |
| 2 | A | A | unparseable |
| 3 | D | A | unparseable |
| 4 | C | A | unparseable |
| 5 | C | D | unparseable |

## Small-corpus overfit and held-out evaluation

Two runs used the same 24 examples (8 per skill) and initialization, and different batch permutations. Each trained retrieval, then dependency tracing, then intervention prediction, with a fresh optimizer at each transition. The 60 held-out decisions per skill cover 12 papers and exclude the six papers used for the prior teacher-forced loss check. Paper-group bootstrap intervals account for multiple decisions per paper.

| Seed | Skill | Train after skill SFT | Base held out | After skill SFT | After all skills | Held-out change, 95% bootstrap interval |
|---|---|---:|---:|---:|---:|---:|
| 5 | retrieval | 8/8 | 45/60 | 60/60 | 60/60 | +20.0 to +30.0 pp |
| 5 | dependency | 8/8 | 18/60 | 60/60 | 60/60 | +61.7 to +78.3 pp |
| 5 | intervention | 8/8 | 14/60 | 14/60 | 14/60 | -18.3 to +21.7 pp |
| 17 | retrieval | 8/8 | 45/60 | 60/60 | 60/60 | +20.0 to +30.0 pp |
| 17 | dependency | 8/8 | 18/60 | 60/60 | 60/60 | +61.7 to +78.3 pp |
| 17 | intervention | 8/8 | 14/60 | 14/60 | 14/60 | -18.3 to +21.7 pp |

Retrieval selects the request matching a specified range. Dependency tracing identifies the activation operand from recorded parents. Intervention prediction uses the same supplied exact activation values and INT8 weight blocks for both models. Open-ended evidence discovery and syntax generation need separate validation. Stage 3 remains paused.

Using Qwen3's native non-thinking chat template and rotating the answer order, the base model answered 14/20 simplified controls correctly and produced 16/20 parseable responses. The plain prefix controls above used a five-token free generation limit.

## Intervention numerical-input ablation

| Model | Split | Exact | Zeroed numeric tokens | Shuffled numeric lanes |
|---|---|---:|---:|---:|
| 17 | heldout | 14/60 | 20/60 | 21/60 |
| 17 | train | 8/8 | 4/8 | 5/8 |
| 5 | heldout | 14/60 | 20/60 | 21/60 |
| 5 | train | 8/8 | 4/8 | 5/8 |
| base | heldout | 14/60 | 12/60 | 15/60 |
| base | train | 2/8 | 1/8 | 0/8 |

Only the numeric payload was changed in the shuffle. Both controls retain the prompt, addresses and tool framing. The fixed numerical bridge was not pretrained to express the reserved numeric lanes in terms Qwen already uses. Supplying the tested local operand slice and weight block does not provide a complete account of downstream computation. This result cannot distinguish an input coverage failure from a numerical encoding or learning failure.
