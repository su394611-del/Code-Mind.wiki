# Low-Level Design

Module-level design of CodeMind: the model, the SFT trainer, the RLHF package, data schemas,
configuration and the TPU-specific mechanics. See [[High-Level Design]] for the overview.

## 1. Model

| Item | Value |
|---|---|
| Architecture | `Qwen2ForCausalLM`, 28 decoder layers, hidden 1,536, MLP 8,960, 12 attention heads, 2 key-value heads |
| Vocabulary | 151,936 tokens; input and output embeddings tied |
| Attention | `layer_types`: `sliding_attention` (window 96) in layers 0–2, 4–6, …; `full_attention` in layers 3, 7, …, 27 |
| Experts | Layers 26 and 27: router + 4 rank-8 low-rank adapters, top-2 per token |
| Precision | SFT compute bf16 with fp32 masters; SFT export bf16; DPO policy fp32; release bf16 |

### 1.1 Sparse adapter MLP

```mermaid
classDiagram
    class Qwen2MLP {
        gate_proj: Linear 1536→8960
        up_proj: Linear 1536→8960
        down_proj: Linear 8960→1536
        act_fn: SiLU
    }
    class SparseQwenAdapterMLP {
        base: Qwen2MLP
        router: Linear 1536→4
        adapters: 4 × [Linear 8960→8, Linear 8→1536]
        top_k = 2
        forward(hidden_states)
    }
    class XlaFriendlyAdapterMLP {
        forward(hidden_states)  explicit bf16/fp32 casts under FSDP
    }
    SparseQwenAdapterMLP *-- Qwen2MLP : base
    XlaFriendlyAdapterMLP --|> SparseQwenAdapterMLP
```

For each token `x`:

```
h      = act(gate(x)) * up(x)                 # the base MLP's intermediate activation
y      = down(h)                              # base output
s, idx = topk(router(x), k=2)                 # router scores, fp32
w      = softmax(s)                           # weights of the 2 chosen experts
y'     = y + Σ_{e in idx} w_e · B_e(A_e(h))   # A_e: 8960→8, B_e: 8→1536 (B_e initialised to 0)
```

All 4 adapters run on every token and unselected experts get weight 0, which avoids
data-dependent shapes on XLA. A load-balancing loss (weight 0.01) keeps the experts in use.
The adapters live in `moe.safetensors`; `run_moe_fim.py` installs them on top of `base/`.

## 2. SFT trainer (`offline/sft_tpu.py`)

```mermaid
classDiagram
    class FIMShards {
        paths: list of part-*.jsonl
        identity: list of (path, size, mtime)
        rows(cursor) iterator of (path, line, raw, cursor)
    }
    class worker {
        build_model(args, checkpoint)
        FSDP wrap per Qwen2DecoderLayer
        AdamW groups: decay / no_decay / moe
        forward_loss(inputs, labels, real)
        evaluate()
        save_checkpoint()  per-chip shard
        export_final()  base/ + moe.safetensors
    }
    class encode {
        prompt = PRE prefix SUF suffix MID middle EOS
        labels only on middle + EOS
        fit_context() when longer than max_length
    }
    worker --> FIMShards : streams rows from cursor
    worker --> encode : per row
```

| Step | Detail |
|---|---|
| Launch | `xmp.spawn(worker)`: one process per TPU chip; rank `r` takes rows `r·B … (r+1)·B` of each global micro-batch |
| Batching | right-padded to `--max-length` (512) so the step compiles once; label `-100` outside the middle |
| Loss | cross-entropy on middle + EOS, plus `0.01 × balance_loss` from the routers |
| Optimiser | AdamW β (0.9, 0.95), ε 1e-8; groups: decayed matrices (wd 0.1), no-decay params, MoE (lr 1e-4) |
| Schedule | linear warm-up over 500 steps, cosine decay to 10% of peak |
| Step | `backward()` → `xm.mark_step()` per micro-batch; `clip_grad_norm_(1.0)`; `optimizer.step()`; `xm.mark_step()` |
| Checkpoint | every 2,000 steps each chip writes `rank-<r>.pt` (model + optimizer shard + shard metadata); chip 0 writes `meta.json` with step, data cursor and run identity |
| Resume | `--resume` restores model, optimizer and cursor when the run identity matches (base, data, chip count, batch, length, adapter rank, window) |
| Export | shards consolidated on chip 0 → plain Qwen2 `base/` in bf16 + `moe.safetensors` |

## 3. RLHF package (`codemind_rlhf`)

```mermaid
classDiagram
    class PipelineConfig {
        language
        device: DeviceConfig
        data: DataConfig
        gen: GenerationConfig
        reward: RewardConfig
        dpo: DPOConfig
        load(path)
        language_output_dir(lang)
    }
    class FimRecord {
        id
        language
        prefix
        suffix
        tests: list
        completion
        prompt()
    }
    class CandidateGenerator {
        cfg: GenerationConfig
        samples_per_prompt
        generate_batch(records) CandidateSet[]
        _sample_batch()  XLA → xla_gen.sample_batch
    }
    class CandidateSet {
        record: FimRecord
        candidates: list of str
        ids()
    }
    class ExecutionReward {
        cfg: RewardConfig
        test_timeout_s
        score(cset) Reward[]
        _driver_for(rec, candidate)
        _native_driver()  JS / TS / Java / MultiPL-E
    }
    class Reward {
        static_ok
        tests_ok
        reward
        passing()
    }
    class PreferencePair {
        record
        preferred
        rejected
        preferred_reward
        rejected_reward
        to_dict()
    }
    class Pipeline {
        phase_a(records)
        phase_b(csets)
        phase_c(scored)
        run(max_pairs, out_name, shard, num_shards)
    }
    Pipeline --> CandidateGenerator
    Pipeline --> ExecutionReward
    Pipeline ..> PreferencePair : build_pairs()
    CandidateGenerator ..> CandidateSet
    CandidateSet --> FimRecord
    ExecutionReward ..> Reward
    Pipeline --> PipelineConfig
```

### 3.1 Fixed-shape sampling on XLA (`xla_gen.py`)

Hugging Face `generate()` appends one column to the attention mask per token, so XLA sees a new
shape and recompiles every step. `fixed_shape_generate()` keeps every shape constant:

```
ids  = [prompt (left-padded to a 256-token bucket) | max_new_tokens of pad]   # [B, L+N]
mask = [prompt mask                                 | zeros            ]
cur  = tensor([L])                                  # device-side write index
for t in range(N):
    h      = decoder(ids, mask, position_ids = cumsum(mask) - 1)   # full buffer, no KV cache
    logits = lm_head(h.index_select(1, cur - 1))
    next   = gumbel_argmax(top_p(top_k(logits / T, 512), 0.95))
    ids, mask, out = index_copy(..., cur, next)      # same graph every step
    cur += 1; xm.mark_step()
    every 32 steps: stop if every row has produced a stop token
```

Rows run in fixed chunks of 32 (short chunks are padded), attention is `eager` so fully padded
rows stay finite, and each prompt bucket compiles once (about 4 compiles per run).

### 3.2 Execution reward (`reward.py`, `mode = "exec"`)

| Language | Program | Commands |
|---|---|---|
| Python (MultiPL-E style) | `prefix + fill + "\n" + tests` | `python f.py` |
| Python (EvalPlus) | `prefix + fill + suffix`, then tests exec'd in its namespace; `check(<entry point>)` appended | `python run_tests.py` |
| JavaScript | `prefix + fill + suffix + "\n" + tests` | `node f.js` |
| TypeScript | same as JavaScript | `node tsc --target esnext --skipLibCheck f.ts`, then `node f.js` |
| Java | `prefix + fill + "\n" + tests` (tests close the method and class) | `javac -d out` then `java -ea -cp out:javatuples-1.2.jar Problem` |

- One temporary directory per problem, reused across its candidates; timeout `data.test_timeout_s`.
- Static check first (Python `ast.parse`; brace balance for JS/TS/Java).
- Reward: 0.0 static fail · 0.1 tests fail · 1.0 tests pass.
- `mode = "fast"` instead runs only the reference once and ranks by similarity (1.0 exact, 0.8 similar control tokens, 0.4 other).

### 3.3 Pair rule (`pairs.py`)

```
if fewer than 2 distinct texts or no passing candidate: no pair
best, worst = max(reward), min(reward)
if best.text == worst.text or best.reward <= worst.reward: no pair
pair = (prompt, chosen = best.text, rejected = worst.text)
```

### 3.4 DPO trainer (`train_dpo.py`)

| Setting | Value |
|---|---|
| Library | TRL 1.14.2 `DPOTrainer`, transformers 5.20.2, torch / torch_xla 2.9.0 |
| Policy / reference | SFT `base/` loaded twice: policy fp32 (trainable), reference bf16 (frozen) |
| Loss | sigmoid DPO, β = 0.1 |
| Optimiser | Adafactor, lr 5e-6 |
| Batch | `per_device_batch` 1 × `gradient_accum` 16 |
| Sequence | `max_length` 768, `pad_to_multiple_of` = 768 on TPU (one compiled shape) |
| Split | `train_test_split(test_size=0.05)` → 381 train / 21 held out |
| TPU patches | `bf16=False`; `gradient_checkpointing=False`; `accelerator.gather/gather_for_metrics/reduce` = identity on one process; `xm.mark_step()` after each `training_step` |

## 4. Data schemas

**SFT row** (`data/fim-stack/train/part-*.jsonl`):

```json
{"language": "python", "prefix": "...", "middle": "...", "suffix": "...",
 "source_excerpt_start_line": 12, "source_gap_start_line": 20, "source_gap_end_line": 21,
 "source_repo": "owner/name", "source_path": "pkg/module.py", "source_commit": "<sha>",
 "source_blob": "<sha>", "source_licenses": ["MIT"],
 "source_dataset": "bigcode/the-stack-dedup", "source_dataset_revision": "<revision>"}
```

**RLHF record** (`data/fim-<lang>.jsonl`):

```json
{"id": "mple-humaneval-java-HumanEval_0_has_close_elements", "language": "java",
 "prefix": "import java.util.*; ... public static boolean hasCloseElements(...) {\n",
 "suffix": "\n    }\n}\n", "tests": ["    }\n    public static void main(String[] args) { ... }\n}\n"],
 "completion": ""}
```

**Preference pair** (`runs/dpo_pairs-*.jsonl`) → mapped to TRL as `prompt`, `chosen`, `rejected`:

```json
{"id": "...", "language": "typescript", "prompt": "<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>",
 "preferred": "...", "rejected": "...", "preferred_reward": 1.0, "rejected_reward": 0.1}
```

## 5. Configuration

| Key | Meaning | Value used |
|---|---|---|
| `device.device` | `cpu` / `cuda` / `tpu` | `tpu` |
| `data.jsonl_path` | problem file | `data/fim-<lang>.jsonl` (Python: `fim-python-he.jsonl`) |
| `data.samples_per_prompt` | completions per problem | 8 |
| `data.test_timeout_s` | per-run test timeout | 20 |
| `data.max_train_records` | cap per language | 500 |
| `gen.batch_size` · `gen.max_new_tokens` · `gen.prompt_bucket` | sampling batch, length, bucket | 16 · 256 · 256 |
| `gen.temperature` · `gen.top_p` | sampling | 0.9 · 0.95 |
| `reward.mode` | `fast` or `exec` | `exec` |
| `dpo.beta` · `dpo.lr` · `dpo.optim` · `dpo.epochs` | DPO | 0.1 · 5e-6 · `adafactor` · 1 |
| `dpo.per_device_batch` · `dpo.gradient_accum` · `dpo.max_length` | DPO batching | 1 · 16 · 768 |
| `dpo.output_dir` | output | `checkpoints/codemind-all` |

## 6. Command-line interface

```text
python -m codemind_rlhf data   --config CFG                       # count records by language
python -m codemind_rlhf pairs  --config CFG --pairs-out OUT [--shard i --num-shards n]
python -m codemind_rlhf train  --config CFG --pairs-out PAIRS
python -m codemind_rlhf eval   --config CFG [--eval-model DIR]
python -m codemind_rlhf.multipl_e --out-dir data                  # build Java/JS/TS problems
bash pairs_8chip.sh CFG OUT                                       # pairs on all 8 chips
python3 offline/sft_tpu.py --data ... --output-dir ... --steps ...  # SFT
python offline/eval_codegen.py [--limit N] [--summary]            # benchmarks
```
