# Flow Diagrams

Every CodeMind flow as a Mermaid diagram. The design behind them is in [[High-Level Design]]
and [[Low-Level Design]].

## 1. End-to-end lifecycle

```mermaid
flowchart TD
    A[(The Stack Dedup<br/>permissive licences)] --> B[prepare_fim_corpus.py<br/>FIM windows, 2% repo-level validation]
    B --> C[(40 FIM shards<br/>2M training examples)]
    Q[Qwen2.5-Coder-1.5B Base] --> D
    C --> D[SFT on 8 TPU chips<br/>sft_tpu.py]
    D --> E[SFT model<br/>base/ + moe.safetensors]
    E --> F[eval_codegen.py<br/>HumanEval, MBPP, FIM]
    P[(HumanEval+ and MultiPL-E<br/>problems with unit tests)] --> G
    E --> G[Sample 8 completions per problem<br/>8 chips]
    G --> H[Run unit tests]
    H --> I[(402 preference pairs)]
    I --> J[DPO on 1 chip<br/>frozen SFT reference]
    E -.-> J
    J --> K[CodeMind + DPO<br/>fp32]
    K --> L[(Cloud Storage)]
    L --> M[Convert to 16-bit<br/>shrink_model.py]
    L --> N[(Hugging Face<br/>codemind-1.5b-fp32)]
    M --> O[Laptop runtime<br/>VS Code inline completion]
```

## 2. SFT data preparation

```mermaid
flowchart TD
    S[(bigcode/the-stack-dedup<br/>streamed per language)] --> L{Licence in<br/>MIT, Apache-2.0, BSD-2/3, ISC?}
    L -- no --> X1[skip]
    L -- yes --> E{Right extension?<br/>not .min.js / .d.ts}
    E -- no --> X1
    E -- yes --> K{Private key or<br/>GitHub/AWS token?}
    K -- yes --> X1
    K -- no --> W[Pick a gap of 1–4 real code lines<br/>with context before and after]
    W --> T{Fits the token budget?}
    T -- no --> X1
    T -- yes --> SP[Split by repository hash<br/>~2% validation]
    SP --> DD[Deduplicate by blob and excerpt<br/>SQLite]
    DD --> Q[Balance per language quota]
    Q --> O[(part-*.jsonl shards<br/>+ manifest)]
```

## 3. One SFT optimizer step

```mermaid
sequenceDiagram
    autonumber
    participant DS as FIMShards
    participant W as Worker on chip r (×8)
    participant M as FSDP model
    participant O as AdamW
    DS->>W: next 8×8 rows from the saved cursor
    W->>W: take rows r·8 … r·8+7, encode PRE prefix SUF suffix MID middle EOS
    W->>W: right-pad to 512, labels only on middle + EOS
    W->>M: forward in bf16 (one decoder layer gathered at a time)
    M-->>W: FIM loss + router balance loss
    W->>M: backward((fim + 0.01·balance) / grad_accum)
    W->>W: xm.mark_step()
    W->>M: clip_grad_norm_(1.0)
    W->>O: step() with warm-up + cosine learning rate
    W->>W: xm.mark_step()
    alt every 2,000 steps
        W->>W: write rank-r.pt shard, chip 0 writes meta.json and latest
    end
```

## 4. Preference pair generation (8 chips)

```mermaid
sequenceDiagram
    autonumber
    participant SH as pairs_8chip.sh
    participant P as Shard process i (one per chip)
    participant G as xla_gen sampler
    participant R as ExecutionReward
    participant T as node / tsc / javac / python
    SH->>P: start 8 processes, TPU_VISIBLE_CHIPS=i
    P->>P: load problems, keep records i, i+8, i+16, …
    loop batches of 16 problems
        P->>G: 16 prompts × 8 samples = 128 rows, 4 chunks of 32
        G-->>P: 8 completions per problem
        loop each completion
            P->>R: static check
            R->>T: compile and run prompt + completion + tests
            T-->>R: exit code (0 = pass)
            R-->>P: reward 1.0 / 0.1 / 0.0
        end
    end
    P->>P: one pair per problem: best vs worst, needs a pass
    P-->>SH: dpo_pairs-<lang>.shard<i>.jsonl
    SH->>SH: wait for all shards, merge into dpo_pairs-<lang>.jsonl
```

## 5. Reward decision for one completion

```mermaid
flowchart TD
    C[Completion] --> S{Static check passes?<br/>Python ast / brace balance}
    S -- no --> R0[reward 0.0]
    S -- yes --> M{reward.mode}
    M -- exec --> RUN[Build program for the language<br/>compile and run tests]
    RUN --> OK{exit code 0<br/>within timeout?}
    OK -- yes --> R1[reward 1.0 · pass]
    OK -- no --> R2[reward 0.1 · fail]
    M -- fast --> REF{Same as reference?}
    REF -- yes --> F1[1.0]
    REF -- no --> SIM{Shares ≥60% of<br/>control keywords?}
    SIM -- yes --> F2[0.8]
    SIM -- no --> F3[0.4]
```

## 6. DPO training (1 chip)

```mermaid
flowchart TD
    A[(runs/dpo_pairs-all.jsonl<br/>402 pairs)] --> B[prompt, chosen, rejected]
    B --> C[95 / 5 split<br/>381 train · 21 held out]
    D[SFT base/] --> E[Policy: fp32, trainable]
    D --> F[Reference: bf16, frozen]
    C --> G[TRL DPOTrainer on chip 0<br/>β 0.1 · Adafactor 5e-6]
    E --> G
    F --> G
    G --> H{per micro-batch:<br/>1 pair padded to 768}
    H --> I[forward policy + reference<br/>sigmoid DPO loss, backward]
    I --> J[xm.mark_step]
    J --> K{16 micro-batches done?}
    K -- no --> H
    K -- yes --> L[optimizer step]
    L --> M{epoch done?}
    M -- no --> H
    M -- yes --> N[evaluate held-out pairs<br/>save checkpoints/codemind-all]
    N --> O[(gsutil cp to Cloud Storage)]
```

## 7. Offline inline completion

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant VS as VS Code extension
    participant WK as Local Python worker
    participant LM as CodeMind (on the laptop)
    Dev->>VS: pauses typing / runs "Suggest at Cursor"
    VS->>WK: JSON line: code before and after the cursor
    WK->>LM: PRE prefix SUF suffix MID
    LM-->>WK: middle tokens until a stop token
    WK-->>VS: completion text
    VS-->>Dev: inline suggestion
    Note over VS,LM: Nothing leaves the laptop
```

## 8. Release

```mermaid
flowchart LR
    A[TPU: checkpoints/codemind-all<br/>fp32 · 6.6 GB] -->|gsutil cp| B[(Cloud Storage)]
    B -->|gcloud storage rsync| C[Laptop D:\codemind-bucket]
    C --> D[shrink_model.py<br/>bf16 · ~3.5 GB]
    C -->|hf upload + model card| E[(Hugging Face model repo)]
    E --> F[Static Space<br/>overview page]
    C --> G[Delete TPU<br/>stop billing]
```
