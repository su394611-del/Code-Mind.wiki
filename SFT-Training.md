# SFT Training

Full-parameter fill-in-the-middle fine-tuning of Qwen2.5-Coder-1.5B Base plus the sparse adapter
MoE, on Cloud TPU with PyTorch/XLA FSDP. Code: `offline/sft_tpu.py` (launched by `tpu/launch_tpu.ps1`).
Internals: [[Low-Level Design]] (section 2); step diagram: [[Flow Diagrams]] (section 3).

## Files

| File | Purpose |
|---|---|
| `offline/sft_tpu.py` | The trainer: FSDP, MoE, loss, schedule, checkpoints, export |
| `offline/qwen_sparse_mlp.py` | `SparseQwenAdapterMLP` and `install_sparse_mlps()` |
| `offline/run_moe_fim.py` | FIM tokens, `hybrid_attention_config()`, `load_moe_model()`, local runner |
| `offline/fim_training_state.py` | `FIMShards` (byte-offset reader with a resumable cursor), run identity |
| `offline/train_moe_router.py` | `fit_context()` (trims long examples around the middle); earlier adapter-only trainer |
| `offline/export_tpu_checkpoint.py` | Merge per-chip shards into `base/`, `moe.safetensors`, `progress.json` |
| `tpu/launch_tpu.ps1` · `tpu/setup_tpu.sh` · `tpu/download_results.ps1` | TPU lifecycle from Windows |

## Hyperparameters

| Setting | Code default | Published run |
|---|---|---|
| Chips | all visible | 8 (v6e-8) |
| Examples per chip per step | 4 | **8** (64 per step) |
| Gradient accumulation | 1 | 1 |
| Max length | 512 | 512 |
| Steps | — | 31,250 (2,000,000 examples) |
| Learning rate (base / MoE) | 2e-5 / 1e-4 | code defaults unless changed at launch |
| Weight decay | 0.1 (matrices only, not embeddings or MoE) | |
| Warm-up / decay | 500 steps linear, cosine to 10% | |
| Gradient clipping | 1.0 | |
| Balance-loss weight | 0.01 | |
| Adapter rank / experts / top-k | 8 / 4 / 2 | 8 / 4 / 2 |
| Attention window | full attention unless `--attention-window` | **96** |
| Evaluation / checkpoint interval | 2,000 / 2,000 steps | |

## Run it

```powershell
# from Windows, in the repository root
# The script defaults to a v5e (v5litepod-4); for a v6e-8 pass the type, its runtime version and a name, e.g.
.\tpu\launch_tpu.ps1 -Name codemind-v6e8 -Type v6e-8 -Version v2-alpha-tpuv6e -Steps 31250 -BatchSize 8 -AttentionWindow 96
.\tpu\launch_tpu.ps1 -Name codemind-v6e8 -Action logs
.\tpu\download_results.ps1
.\tpu\launch_tpu.ps1 -Name codemind-v6e8 -Action delete   # stop billing
```

```bash
# what runs on the TPU VM
python3 offline/sft_tpu.py --data data/fim-stack/train --eval-data data/fim-stack/validation \
    --output-dir checkpoints/codemind_sft --steps 31250 --batch-size 8 --max-length 512 \
    --attention-window 96
```

The first steps compile for a few minutes. Logs are JSON lines with `fim_loss`, `balance_loss`,
`grad_norm`, `lr` and `examples_per_second`; evaluation lines carry `eval_fim_loss`.

## Outputs

```
checkpoints/codemind_sft/
  ckpt/step-NNNNNNN/rank-<r>.pt   one shard per chip (model + optimizer), meta.json on chip 0
  ckpt/latest
  final/base/                     plain Qwen2 checkpoint, bf16 safetensors + tokenizer (~3.1 GB)
  final/moe.safetensors           routers and adapters (~2.7 MB)
```

`final/base` is the starting point for [[RLHF with DPO]] and the "codemind" model in [[Evaluation]].

## Results

Held-out FIM loss 2.571 → 2.370, perplexity **10.7** (13.1 at step 2,000); about 122 examples/s;
about 4.6 hours.
