# Numerical interpreter restart

## Audit

- Retain the eager ATen recorder and disk replay in `paper.py`, address reads in `inspect_paper.py`, checkpoint export in `weights.py`, and the independently executed intervention hooks. The recorder operates at the ATen boundary. It does not expose scalar instructions inside kernels or all Python-level cache mutations as graph nodes.
- The prior offline runs used Qwen2.5 and reduced papers to layer statistics. Their classification scores do not validate compression or mechanisms. The paired state-transplant run used a lossy overview and found no predictive advantage. Its synthetic contrasts and previously evaluated splits remain historical artifacts.
- The original raw capture is CPU FP32. Exact preservation refers to the actual FP32 execution, including stored dtype, shape, values and strides. Raw papers and shared weights are retained here. Any codec is a separate, reversible-by-fetch view.

## Stage boundaries

1. Validate trace fidelity, compression, dependency-directed reads, and replay under exact and approximate operands. Scope every claim to measured probes.
2. Freeze new scenario and checkpoint splits, collect pressure and matched intervention examples, then train Qwen3-0.6B on replay-verified mechanisms, reads and predictions.
3. Freeze the interpreter, train and test pre-generation prediction with strict cutoff and matched baselines. Report transfer separately.

Stage 1 uses development pilot cases only. Existing exploratory splits and checkpoints are not final evaluation inputs. The new Qwen3 environment is separate from the historical one.
