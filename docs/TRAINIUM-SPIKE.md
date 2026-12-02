# Trainium feasibility spike (design)

Status: spike run on 2026-11-30. Path B works (see "Results"). The sections after "Results"
are the original plan, kept as written except where marked. Costs use SageMaker on-demand
training prices in us-east-1 from the AWS price list published 2026-11-30: $0.736/h for
`ml.g4dn.xlarge` and $1.54/h for `ml.trn1.2xlarge`.

## Results

Short version: Geneformer V1-10M fine-tunes on Trainium with our `transformers` 5.x pin and
no model changes, once attention is set to `eager`. Accuracy matches the T4 run to within one
validation cell. On one NeuronCore a step is 1.9x faster than on a T4, but it costs about
1.12x more per cell trained. With both NeuronCores (data parallel) throughput is 3.4x the T4
and cost per cell about 0.61x the T4. With as many optimizer steps as the T4 run,
the 2-core run reaches 92.78% (it sees twice the cells per step). Each job also pays about six
minutes of compile.

All runs use the same tokenized PBMC3k smoke data (2,638 cells, 8 cell types, one donor), the
same 80/10/10 split (train 2,110, valid 263, test 265), padding to 2048, fp32, batch 8 per
device, seed 42 and AdamW at 5e-5. Accuracy is on the validation split, which is disjoint from
train. One cell is 0.38 percentage point.

| Job | Hardware, stack | Untrained acc. | Acc. after 200 steps | Loss step 1 / 200 | Steady step | Cells/s | First step | Billable |
|---|---|---|---|---|---|---|---|---|
| `trn-spike-ref-02` | `ml.g4dn.xlarge` T4, `geneformer-ft` image | 9.13% | **91.25%** | 2.070 / 0.760 | 0.526 s | 15.2 | 0.7 s | 345 s |
| `trn-spike-ref-03` | same as `ref-02` (repeat, same seed) | 9.13% | **90.87%** | 2.070 / 0.756 | 0.537 s | 14.9 | 0.7 s | 340 s |
| `trn-spike-b-04` | `ml.trn1.2xlarge`, 1 NeuronCore, SDK 2.30, `transformers` 5.x, eager attention | 9.13% | **90.87%** | 2.087 / 0.736 | 0.281 s | 28.5 | 194 s | 776 s |
| `trn-spike-b-05` | as `b-04`, 2 NeuronCores data parallel, global batch 16, **100 steps** (same 1,600 cells) | 9.13% | 85.55% | 2.087 / 0.460 | 0.307 s | 52.2 | 214 s | 822 s |

| `trn-spike-b-06` | as `b-05`, **200 steps** (3,200 cells, about 1.5 epochs) | 9.13% | **92.78%** | 2.087 / 0.431 | 0.306 s | 52.2 | 216 s | 933 s |

`b-05` saw the same 1,600 training cells as the 200-step runs but took 100 optimizer steps at
global batch 16 with the same learning rate, so its accuracy is not comparable: half the
updates. `b-06` takes the same 200 optimizer steps as the T4 runs, at global batch 16, so it
trains on twice as many cells (3,200, about 1.5 epochs of the 2,110 training cells) in about
the same steady-state time as one core spends on 1,600. Its 92.78% is 1.5 to 1.9 points above
the T4 runs, which is expected from the extra data, not a sign that Trainium trains better.
Loss values for both 2-core runs are rank 0's shard only.

Noise floor: two identical T4 runs (same image, data and seed) differ by one validation cell
(91.25% vs 90.87%), because CUDA kernels are not bit-deterministic. The Trainium result equals
the second T4 run, so the T4-to-Trainium gap is within T4's own run-to-run variation. Two runs
is a small sample; a different seed would vary more.

Cost per 1,000 cells at steady state: T4 $0.0135, Trainium on one core $0.0150, Trainium on
two cores $0.0082. Including each job's fixed start-up (about 4 minutes billable on the T4 and
15 minutes on Trainium with two cores), Trainium finishes sooner beyond about 14,000 cells per
job and costs less beyond about 62,000; the README's Trainium section has the worked figures.
Two cores give 1.83x the throughput of one (52.2 vs 28.5 cells/s; the per-step all-reduce costs
about 0.03 s). Compile time is not counted here and does not shrink with two cores: one process
compiles each graph and the other reuses it from the local compile cache.

Against the success criteria:

| Criterion | Result |
|---|---|
| Trains without model changes | Met: only device, fixed padding and `attn_implementation="eager"` |
| Accuracy within 1 point of T4 | Met: 0.38 point (one cell), the same as T4's own run-to-run gap; loss curves track |
| Steady cost per cell no worse than T4 | Not met on one core (about 1.12x). Met on two cores (about 0.61x), with accuracy at equal optimizer steps of 92.78% |

### What we found on the way

- **SDPA attention gives NaN on Neuron.** With `transformers` 5's default attention (SDPA),
  the forward pass was NaN before any training (`trn-spike-b-01`: accuracy 0.0, every loss
  NaN). With `--attn eager` the device logits match CPU to 6.9e-7 and a trace of all 113
  modules found no non-finite output (`trn-spike-b-03`). Whether this is a Neuron SDPA lowering
  bug or a mask-handling issue was not narrowed down. A Neuron backend must force eager
  attention.
- **Path A is not needed.** Path B works on our `transformers` 5.x pin, so the 4.57.x stack and
  the AR-5 draft below are not needed. Path A was attempted once (`trn-spike-a-01`) and never
  reached training (next point).
- **datasets versions.** The tokenized dataset was written by `datasets` 5.x. `datasets` 4.x
  and older cannot parse its metadata (`List` feature type), and `datasets` 5.x cannot be
  installed beside `transformers` 4.57 (it needs `huggingface-hub>=1.31`). `spike_train.py`
  falls back to reading the Arrow files directly.
- **SageMaker restarts deterministic crashes.** When the Path A script crashed at start-up,
  SageMaker reported "Repairing training cluster due to hardware failure" and restarted the job
  four times before it was stopped (654 billable seconds). A crash that SageMaker misreads as a
  hardware fault can repeat until the runtime cap. Watch `SecondaryStatusTransitions` for
  `Interrupted` and stop the job.
- **Compile cost.** The first step takes about 190 s and the job compiles four graphs in all
  (train step, eval step and their first-call variants), about six minutes per job. Neuron
  recompiles on every new input shape, so fixed padding is required. This only pays off on runs
  much longer than the smoke test.
- **Host-side checks force recompiles.** Reading a value back to the host inside the forward
  (as a first version of the NaN trace did) compiles one graph per read, about 45 s each.
- **Script mode does not work on `geneformer-ft`.** The training toolkit skips the source
  archive when `/opt/ml/code` already exists and runs the image's own `sm_entry.py`
  (`trn-spike-ref-01`). The spike stages the code as an input channel and overrides the
  entrypoint; each entrypoint element is limited to 256 characters.
- **Memory.** The Neuron runs report 12.25 GB peak against 1.95 GB on the T4. The Neuron figure
  comes from `xm.get_memory_info` and was not checked; it is probably not comparable.

### Spend

About 130 billable minutes across all spike jobs, including the failed and stopped ones: 26
minutes of T4 (about $0.32) and 104 minutes of Trainium (about $2.67), roughly $3.00 in all.
The design budget was $25.

### Account changes made for the spike (reverted 2026-12-01)

Both were applied for the spike and removed afterwards:

- `ml.trn1.2xlarge` was added to the `DenyUnapprovedInstanceTypes` allowlist of the launcher
  policy. It is removed again; the allowlist is back to `ml.g4dn.xlarge`, `ml.g5.xlarge` and
  `ml.g5.2xlarge`.
- An inline policy `ScfmNeuronImagePullSpike` on the SageMaker execution role allowed image
  pulls from the AWS-owned `pytorch-training-neuronx` repository. It is deleted.

To run the spike again, reapply both. Until then `launch_spike.py` jobs on `ml.trn1.2xlarge`
are refused at `CreateTrainingJob` by the launcher policy's explicit deny.

## Question

Can Geneformer fine-tuning run on AWS Trainium (`ml.trn1`) and match the NVIDIA T4 run
closely enough to justify a Neuron backend?

Out of scope: scGPT (see "Deferred"), Inferentia, and any change to the shipped GPU images.
Inferentia (`inf2`) is inference-only. It matters only if we later add a serving endpoint,
which would add a new threat-model surface.

## Why two paths

Optimum Neuron (v0.4.5, and `main` as read on the date below) pins
`transformers ~= 4.57.1`. This repo requires `transformers>=5.10,<6`, because 4.46 carried
CVE-2026-5241 and most of the advisories once accepted as AR-1. The two ranges cannot
resolve in one environment. The one attempt to move Optimum Neuron to transformers 5
(huggingface/optimum-neuron PR 1127) was closed unmerged on 2026-10-12.

| Path | Stack | Needs a risk acceptance? |
|---|---|---|
| A | Optimum Neuron trainer, `transformers` 4.57.x, `torch` 2.9.1, `torch-neuronx` | Yes (AR-5 draft below) |
| B | Plain PyTorch loop with `torch-neuronx`, `transformers` 5.x (our pin) | No, if it works |

Path B is preferred. Path A is the fallback and also a reference for whether the model
compiles at all.

Facts read live on 2026-11-30 (re-check before running): Optimum Neuron `main` pins
`torch==2.9.1.*`, `torch-neuronx==2.9.0.2.15.*`, `neuronx-cc==2.26.*`, Python `>=3.11,<3.13`.
Neuron SDK 2.31 supports torch up to 2.9.1 (per PR 1127).

## Hardware and cost

- `ml.trn1.2xlarge`: 1 Trainium chip, 2 NeuronCores, 32 GB accelerator memory
  (16 GB per core), 8 vCPU. SageMaker on-demand training is $1.54/h in us-east-1 (price list
  of 2026-11-30); EC2 on-demand is about $1.34/h.
- Account quota for `ml.trn1.2xlarge` training jobs is 1. Spikes run one at a time.
- Budget: the existing `scfm-budget` ($500/month SageMaker) applies. Spike target: under
  $25 total, stop at $40.

## Model and data

- Model: Geneformer V1-10M first. V2-104M only after V1-10M passes (fit in 16 GB per core
  is an estimate).
- Data: `train/smoke/` split, same seed as the T4 reference run. Record the T4 run's
  job name, loss curve and final accuracy before starting, so the comparison is on the same
  split.
- Padding: fixed length 2048 for every cell. Neuron compiles one graph per input shape, and
  Geneformer's default pads to the longest cell in each batch, which would recompile on
  most steps.
- Evaluation: held-out validation split only, disjoint from train (donor-aware if the
  smoke data has a donor column). Report the baseline (untrained head) accuracy as well as
  the final one.

## Plan

0. **Pre-flight (no spend).**
   - Re-read both `pyproject.toml` pins and Neuron SDK release notes.
   - Confirm the Neuron DLC image tag for SageMaker and the SDK version inside it.
   - Check `transformers` 5.x import against `torch-neuronx` on a CPU-only build, to catch
     import-time failures cheaply.
1. **Standalone script**, no `Classifier`, no repo backend code. Lives under
   `spikes/trainium/` (not packaged). One script per path.
   - Load Geneformer V1-10M with `BertForSequenceClassification`.
   - Move to the Neuron device, fixed 2048 padding, bf16, batch size chosen to fit 16 GB.
   - Train N steps on `train/smoke/`, then evaluate on the validation split.
2. **Run A and B** on `ml.trn1.2xlarge`, one core, same data and seed. One job each.
3. **Record** for each run (table below).
4. **Decide** against the success criteria.

## Measurements to record

| Metric | T4 reference | Path A | Path B |
|---|---|---|---|
| Time to first step (includes compile) | | | |
| Steady-state step time | | | |
| Samples per second | | | |
| Peak accelerator memory | | | |
| Loss at step N | | | |
| Validation accuracy (and untrained baseline) | | | |
| Job cost (billable seconds x price) | | | |

## Success criteria

The spike passes for a path when all hold:

- It trains without code changes to the model itself (only device, padding and dtype).
- Validation accuracy is within 1 percentage point of the T4 run on the same split and
  seed. Loss curves track the T4 curve. Run-to-run noise on T4 is unmeasured, so run the
  T4 reference twice if the gap is near the threshold.
- Steady-state cost per sample is no worse than T4. The compile cost is reported
  separately and amortized over a realistic run length.

Fail fast: if neither path compiles Geneformer V1-10M after the pre-flight and one
debug iteration each, stop and write up what blocked it.

## Known repo problems if the spike passes

Not part of the spike. Listed so the follow-up is scoped:

- Geneformer `Classifier` hard-codes CUDA: `evaluation_utils.classifier_predict` uses
  `.to("cuda")` and `perturber_utils.load_model` calls `move_to_cuda`. Needs a patch in the
  style of `sagemaker/patches/`.
- `src/scfm_ft/backends/scgpt/_train.py` (`torch.cuda.*`, `GradScaler`), `sagemaker/launch.py`
  (QLoRA and flash flags) and `sagemaker/Dockerfile` (CUDA base image) are CUDA-specific.
- QLoRA stays off: `bitsandbytes` is CUDA-only.
- A Neuron image needs its own Dockerfile and a pass through the scan gate.

## Deferred

- **scGPT.** Its image pins `torch` 2.0.1, `flash-attn` is CUDA-only (the repo already falls
  back to vanilla attention) and the model code is custom. Planned separately in
  [`SCGPT-TRAINIUM-SPIKE.md`](SCGPT-TRAINIUM-SPIKE.md).
- **Compiled-graph (NEFF) cache in S3.** Loading a cached compiled graph is loading code,
  which T005 is meant to prevent. Do not add a shared cache. Each run compiles fresh.
- **Inferentia serving.** Separate design and threat-model update if wanted.

## Security gate

Nothing from the spike ships without these:

1. **Scratch only.** Spike code and images are not merged into the shipped backends and do
   not touch the `geneformer-ft` / `scgpt-ft` tags.
2. **Launcher policy.** Add `ml.trn1.2xlarge` to the `sagemaker:InstanceTypes` allowlist in
   `docs/iam/sagemaker-launcher-policy.json`. This is an account change an account admin applies.
   Remove it again if the spike is dropped.
3. **Network and storage.** A shipped Neuron backend must use the same VPC-only,
   KMS-encrypted, no-internet configuration as GPU jobs, with packages pinned by hash and
   installed during the image build. The throwaway spike jobs are the exception: they run a
   stock AWS Neuron image, receive `spikes/trainium/` as a source archive staged as an input channel, and
   pip-install unpinned requirements and download the pinned Geneformer revision at job
   start, so network isolation is off. This is acceptable only because the jobs are
   time-boxed (one hour), use public or synthetic data, ship nothing, and are launched by
   `spikes/trainium/launch_spike.py`, which requires a digest-pinned image and caps
   runtime.
4. **Scan gate.** The Neuron image goes through the same scan as the GPU images with no CRITICAL
   findings. Path A will carry the `transformers` 4.57.x advisories below, so it cannot pass
   unless AR-5 is accepted.
5. **Inputs.** Manifest-pinned weights only. `trust_remote_code=False`. No resume from a
   checkpoint outside the manifest. No generation APIs.
6. **Threat model.** If the spike leads to a shipped Neuron backend, update the threat
   model: new image, new instance family, the pip index as a supply-chain input.

### Draft AR-5: transformers 4.57.x on the Neuron image (Path A only)

Not needed after the spike: Path B works on `transformers` 5.x. Kept for the record.

Not accepted. Draft for review, to be added to `docs/security/accepted-risks.md` only if
Path A is the only route that works.

OSV lists these open advisories for 4.57.6, the last 4.57 release. Read 2026-11-30.

| Advisory | Fixed in | Why it should not be reachable here |
|---|---|---|
| CVE-2026-4372 (malicious `config.json`) | 5.3.0 | Only pinned, manifest-listed weights and configs load |
| CVE-2026-1839 (`Trainer` resume `torch.load`) | 5.0.0 | No resume from untrusted checkpoints; torch 2.9.1 is above the 2.6 floor |
| CVE-2026-5241 (LightGlue loading) | 5.5.0 | LightGlue is not used |
| CVE-2026-80047 (`load_custom_generate`) | none listed | No generation |
| CVE-2026-9856 (`save_pretrained` chat templates) | 5.10.0 | No chat templates or HF tokenizer |

Also listed without details: PYSEC-2025-217 (CVE-2025-14929); read it before accepting.

Conditions that must stay true: the inputs rule above, no `trust_remote_code`, no generation
use. The risk closes when Optimum Neuron supports `transformers` 5.x. 4.57 is the last 4.x
line, so no further fixes will arrive.

## Open questions

- ~~Does Geneformer's BERT compile on Neuron with `transformers` 5.x (Path B)?~~ Yes, with
  eager attention (see "Results").
- Why does SDPA attention give NaN on Neuron?
- Does fixed 2048 padding change accuracy versus per-batch padding on the same data? (Both spike
  runs used fixed padding; the shipped GPU pipeline pads per batch.)
- ~~What are the SageMaker prices for `ml.trn1.2xlarge` and `ml.g4dn.xlarge`?~~ $1.54/h and
  $0.736/h in us-east-1 (price list of 2026-11-30). (Also answered: the Neuron DLC is
  `pytorch-training-neuronx:2.9.0-neuronx-py312-sdk2.30.0-ubuntu24.04`, Neuron SDK 2.30.0.)
- ~~Does a 2-core data-parallel run scale?~~ Yes: 1.83x one core, and 92.78% after 200 steps
  at global batch 16. Equal-cells accuracy at a learning rate tuned for batch 16 was not run.
- Is V2-104M within 16 GB per core, and does it show the same speed-up? Not run.
- Does bf16 keep accuracy and speed up further? Not run.
