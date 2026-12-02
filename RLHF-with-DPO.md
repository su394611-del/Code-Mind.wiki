# RLHF with DPO

Aligning the SFT model to prefer code that **passes unit tests**, with Direct Preference
Optimization. Code: the `codemind_rlhf` package in the separate `codemind-rlhf` project.
Internals: [[Low-Level Design]] (section 3); diagrams: [[Flow Diagrams]] (sections 4–6).

## Why this design

- **Objective reward.** Pass/fail from unit tests needs no reward model and no human labels.
  Strictly, this is reinforcement learning from *execution* feedback.
- **DPO, not PPO.** DPO is a supervised loss on fixed (prompt, chosen, rejected) pairs: no
  online rollouts, stable, and small enough for one TPU chip.
- **Auditable.** Every pair is a JSON Lines row with both completions and their rewards.

## Three phases, then training

| Phase | Module | What it does |
|---|---|---|
| A. Sample | `generate.py`, `xla_gen.py` | 8 completions per problem (temperature 0.9, top-p 0.95, ≤256 tokens) |
| B. Score | `reward.py` | static check, then compile and run each completion against its tests |
| C. Pair | `pairs.py` | best vs worst completion per problem, only when one passes |
| Train | `train_dpo.py` | TRL `DPOTrainer`, fp32 policy vs frozen bf16 SFT reference |

Phases A–C run per language with `pairs_8chip.sh` (one process per TPU chip). The four
languages' pairs are concatenated and DPO trains **one model** for all of them.

## Package layout

```
codemind_rlhf/
  __main__.py   CLI: data | pairs | train | eval | all | train-all
  config.py     PipelineConfig = device + data + gen + reward + dpo
  data.py       FimRecord, loaders, FIM tokens and stop tokens
  multipl_e.py  Java / JavaScript / TypeScript problems from MultiPL-E
  generate.py   CandidateGenerator (CPU / CUDA / XLA)
  xla_gen.py    fixed-shape sampling for TPU
  pipeline.py   phase_a → phase_b → phase_c, --shard / --num-shards
  reward.py     ExecutionReward (exec and fast modes), per-language test drivers
  pairs.py      PreferencePair, build_pairs
  train_dpo.py  run_dpo()
  eval.py       held-out FIM pass rate + perplexity proxy
pairs_8chip.sh, config-<lang>-mple-tpu.json, config-all-tpu.json, requirements-tpu.txt
```

## Commands (Cloud TPU v6e-8)

```bash
pip install --user -r requirements-tpu.txt -f https://storage.googleapis.com/libtpu-releases/index.html
# test runners: Node 22 + TypeScript, OpenJDK 17, third_party/javatuples-1.2.jar (see TPU Operations)
python3 -m codemind_rlhf.multipl_e --out-dir data
for L in python javascript typescript java; do
  bash pairs_8chip.sh config-$L-mple-tpu.json runs/dpo_pairs-$L-mple.jsonl
done
cat runs/dpo_pairs-*-mple.jsonl > runs/dpo_pairs-all.jsonl
TPU_VISIBLE_CHIPS=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
TPU_PROCESS_PORT=8476 TPU_PROCESS_ADDRESSES=localhost:8476 PJRT_DEVICE=TPU \
  python3 -m codemind_rlhf train --config config-all-tpu.json --pairs-out runs/dpo_pairs-all.jsonl
```

## Training settings

| Setting | Value |
|---|---|
| β · learning rate · optimiser | 0.1 · 5e-6 · Adafactor |
| Policy · reference | fp32 trainable · bf16 frozen (both from SFT `base/`) |
| Batch | 1 pair × 16 accumulation steps |
| Length | 768 tokens, fixed padding on TPU |
| Data | 381 training pairs, 21 held out, 1 epoch |

## Limitations

- The SFT MoE adapters (`moe.safetensors`) are not loaded, so DPO trains the dense model.
- Pairs are sampled once from the SFT model (offline DPO), not refreshed during training.
- Only problems with runnable tests contribute; Python covers HumanEval only.
- Java produced the fewest pairs (68 of 500), most likely from compile errors.

Results: [[Results]].
