# TPU Operations

How both training stages were run on Google Cloud TPU (project `codemind-516306`), and the problems
met along the way. Cost note: a v6e-8 bills by the hour while it exists, so delete it after each run.

## 1. Getting capacity

- v6e capacity is often exhausted; creation fails with a stockout. A **queued resource**
  (`gcloud compute tpus queued-resources create …`) waits for capacity instead of failing.
- The runs used a v6e-8 in `asia-northeast1-b`, queued resource `cm-v6e-8-tokyo-q`, node `cm-v6e-8-tokyo`.
- The TPU VM image runs Ubuntu 22.04 with **Python 3.10**, which pins `transformers==5.20.2` and `trl==1.14.2`.

## 2. Setup on the VM

```bash
# Python stack
pip install --user torch==2.9.0 "torch_xla[tpu]==2.9.0" transformers==5.20.2 trl==1.14.2 datasets accelerate \
    -f https://storage.googleapis.com/libtpu-releases/index.html
# test runners for the execution reward (RLHF only)
curl -fsSL https://nodejs.org/dist/v22.11.0/node-v22.11.0-linux-x64.tar.xz | tar -xJ -C ~ && mv ~/node-v22.11.0-linux-x64 ~/node
export PATH=~/node/bin:$PATH && npm install -g typescript
sudo apt-get install -y openjdk-17-jdk-headless
mkdir -p third_party && curl -fsSL -o third_party/javatuples-1.2.jar \
    https://repo1.maven.org/maven2/org/javatuples/javatuples/1.2/javatuples-1.2.jar
```

## 3. Running jobs

- Start long jobs with `nohup … > log 2>&1 &`; closing the browser SSH window does not stop them.
- **Start a launcher once.** A second copy finds the chips busy (`open(/dev/vfio/0): Device or resource busy`).
- Pin a single-chip job: `TPU_VISIBLE_CHIPS=i TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1
  TPU_PROCESS_PORT=8476+i TPU_PROCESS_ADDRESSES=localhost:8476+i PJRT_DEVICE=TPU`.
- Watch: shard logs in `runs/logs/pairs-shard*.log` (`A: 16/63 records`), the trainer's progress bar,
  `top` (several cores busy = compiling), `py-spy dump --pid …` to see where a process waits.

## 4. Problems met, and fixes

| Symptom | Cause | Fix |
|---|---|---|
| Sampling: no batch finishes after 15+ minutes, one core at 100% | HF `generate()` grows the mask every token → XLA recompiles per token | `xla_gen.py` fixed-shape decoding: one compile per prompt bucket; a batch of 16×4 then took 67 s including compile |
| `inference_mode` error on XLA (`Cannot set version_counter for inference tensor`) | `torch.inference_mode` is not supported by lazy XLA tensors | use `torch.no_grad()` |
| DPO hangs at start, 0% CPU, stack in `xla_rendezvous` | one process saw all 8 chips; Accelerate waited for 8 processes | pin DPO to one chip |
| Warning `XLA_USE_BF16 will be deprecated` | `bf16=True` makes Accelerate cast all fp32 tensors to bf16 | `bf16=False` on TPU (policy stays fp32) |
| `AttributeError: module 'torch' has no attribute 'xla'` | `torch.utils.checkpoint` looks up `torch.xla` | gradient checkpointing off on TPU |
| Crash in `gather_for_metrics` | Accelerate's XLA collectives with a single process | identity gather/reduce on one process |
| `RESOURCE_EXHAUSTED`, 10-minute compiles | all 16 accumulation micro-batches traced into one graph | `xm.mark_step()` after every micro-batch; fixed 768-token padding |
| Every candidate "passes" its Python tests | EvalPlus HumanEval tests define `check()` without calling it | the driver calls `check(<entry point>)` |
| No Java/JS/TS pairs | placeholder data without tests | MultiPL-E problems + native runners |

## 5. Saving results and shutting down

```bash
gsutil -m cp -r checkpoints/codemind-all gs://codemind-516306-rlhf/checkpoints/
tar czf codemind-rlhf-run.tgz --exclude=codemind-rlhf/models --exclude=codemind-rlhf/checkpoints codemind-rlhf
gsutil cp codemind-rlhf-run.tgz gs://codemind-516306-rlhf/
```

Then, from Cloud Shell (deleting the TPU also deletes its disk):

```bash
gcloud compute tpus queued-resources delete cm-v6e-8-tokyo-q --zone=asia-northeast1-b --project=codemind-516306 --force
```
