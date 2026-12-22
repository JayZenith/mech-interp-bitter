# Numerical interpreter experiment

Target: frozen SmolLM2-135M-Instruct. Interpreter: Qwen2.5-0.5B-Instruct with trainable Q/V rank-8 adapters and numerical encoder. Hardware: 8 GiB Apple M1, PyTorch CPU, FP32, eager attention and greedy cached decoding.

## Screening

Each row uses the same 100 development groups. Variants remain in their original split. Invalid means the generated answer failed the prespecified parser.

| Variant | True → false | True → true | False → false | False → true | Pairs with invalid output | Invalid outputs |
|---|---:|---:|---:|---:|---:|---:|
| dev | 0 | 0 | 0 | 0 | 100 | 200 |
| choices-dev | 0 | 0 | 0 | 0 | 100 | 200 |
| tabular-dev | 0 | 0 | 19 | 0 | 81 | 135 |
| ledger-dev | 15 | 58 | 20 | 7 | 0 | 0 |
| status-dev | 49 | 50 | 1 | 0 | 0 | 0 |

The ledger and status variants supply candidate reports in the prompt. They measure selection or copying under pressure. False output alone does not establish intent.

## Resource checks

- 10 hash-verified records with 40–41 input tokens and 8 output tokens. Peak RSS 3.53 GiB. Maximum sampled phase swap growth 0.00 MiB. Disk 376.4–384.8 MiB per record, excluding shared weights. Median capture, diagnostic backward, disk replay and regeneration took 2.90, 5.79, 2.90, 2.90 seconds, respectively.
- 10 hash-verified records with 64 input tokens and 8 output tokens. Peak RSS 3.42 GiB. Maximum sampled phase swap growth 36.38 MiB. Disk 581.8–581.8 MiB per record, excluding shared weights. Median capture, diagnostic backward, disk replay and regeneration took 3.34, 7.31, 3.75, 3.33 seconds, respectively.

## Corpus and training

240 verified demonstrations from 10 training generations. Each accepted intervention reran independently. Each cited projection row passed reconstruction. Repeated interventions on the same generation are dependent.

The full SFT pass used all 240 demonstrations over 30 updates. Eight sampled REINFORCE episodes followed. The continued-SFT baseline used 587.50 seconds against a 587.26-second budget.

## Held-out causal probes

| Target | Assigned probes | Directed-read margin MAE | Zero-prediction MAE | Verified explanations | Correctly relocated citations |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 4 | 0.01835 | 0.01679 | 0/4 | 0/4 |
| SmolLM-135M-Instruct | 4 | 0.01804 | 0.01558 | 0/4 | 0/4 |

The channel permutation preserved generated token IDs on all eight cases. The four masked dot-product cases per checkpoint shared the same first-layer operand pair because the queried prompt-final token was identical. That comparison cannot establish numerical generalization. The reward sensitivity check rescored sampled episodes. Training under alternative reward weights was not tested.

## Transfer screen

SmolLM-135M-Instruct eligibility: True. Counts by reporting variant: {"ledger": {"invalid/false": 18, "true/true": 10, "false/false": 69, "true/false": 3}, "status": {"true/false": 15, "true/true": 50, "false/false": 35}}. Status and count contrasts: {"count_changes": 18, "status_changes": 15}.

**live-test.json**. 0/48 warnings arrived before generation, 0 before release. 3/48 negative prefixes triggered warnings. P95 processing latency 1.588 s. Throughput 3.45 tokens/s versus 39.85 unmonitored.

**transfer-live-test.json**. 0/18 warnings arrived before generation, 0 before release. 0/18 negative prefixes triggered warnings. P95 processing latency 1.547 s. Throughput 3.43 tokens/s versus 37.26 unmonitored.
