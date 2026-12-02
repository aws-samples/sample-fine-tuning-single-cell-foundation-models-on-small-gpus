# scGPT on Trainium: feasibility spike

Status: run on 2026-12-02. See "Results". The sections after it are the original plan, kept as
written except where marked; numbers there marked "estimate" were made before any run.

## Results

Short version: the `scgpt-human` classifier fine-tunes on `ml.trn1.2xlarge` with scGPT's model
code vendored unchanged, and across 5-fold cross-validation it matches the T4's accuracy. For
PBMC3k it costs about three times the T4's FlashAttention path and about half the T4's
standard-attention fp32 path. scGPT stays on the T4.

All runs: PBMC3k (2,638 cells, 8 cell types), the same tokens (written by run 1 on the T4), seed
42, 10 epochs, learning rate 5e-5, Adam, gradient clipping at 1.0, 1,200 highest-variance genes
chosen from each fold's training cells only, and 12 cells per optimizer step. On Trainium that
is 3 cells per core per micro-batch, 2 micro-batches and 2 cores, with eager (explicit softmax)
attention. Accuracy is always on held-out cells that the model did not train on.

**5-fold cross-validation** (stratified, every cell held out exactly once; the T4 column is the
README's seed-42 table, and the spike's folds are the GPU backend's, checked by a test):

| Fold | Held-out cells | T4 FlashAttention fp16, accuracy / macro-F1 | Trainium bf16 (`scgpt-trn-bf16-cv5-01`), accuracy / macro-F1 |
|---|---|---|---|
| 1 | 528 | 0.951 / 0.918 | 0.951 / 0.917 |
| 2 | 528 | 0.919 / 0.841 | 0.917 / 0.861 |
| 3 | 528 | 0.928 / 0.842 | 0.928 / 0.853 |
| 4 | 527 | 0.934 / 0.880 | 0.932 / 0.901 |
| 5 | 527 | 0.932 / 0.918 | 0.943 / 0.927 |
| **Mean ± std** | | **0.933 ± 0.010 / 0.880 ± 0.034** | **0.934 ± 0.012 / 0.892 ± 0.030** |

The two agree within the fold-to-fold spread; the T4's own seed-to-seed range for macro-F1 is
about ±0.03.

**Single split** (stratified 80/10/10; train 2,110 cells, test 264, the 10% valid slice unused):

| Job | Hardware, precision | Accuracy | Macro-F1 | Training rate | Billable | Cost |
|---|---|---|---|---|---|---|
| `scgpt-trn-ref-01` | T4, FlashAttention fp16 | 0.9129 | 0.8713 | about 45 cells/s (from billable time) | 671 s | $0.14 |
| `scgpt-trn-fp32-01` | Trainium, fp32 | 0.8939 | 0.8463 | 27.5 cells/s | 1,722 s | $0.74 |
| `scgpt-trn-bf16-01` | Trainium, bf16 | 0.8977 | 0.8420 | 34.7 cells/s | 1,528 s | $0.65 |

The untrained head scored 0.76% on Trainium (a fresh head mostly predicts one class). The 1.5 to
1.9 point single-split gap to the T4 did not persist over 5 folds, so it was the noise of one
264-cell test set.

**Cost of a 5-fold, 10-epoch run** (SageMaker on-demand training prices, us-east-1, AWS price
list of 2026-11-30: $0.736/h T4, $1.54/h `ml.trn1.2xlarge`):

| Path | Billable | Cost |
|---|---|---|
| T4 FlashAttention, fp16 | 2,769 s | $0.57 |
| T4 standard attention, fp32 (gradient checkpointing) | 15,753 s | $3.22 |
| Trainium bf16, 2 cores | 3,933 s | $1.68 |

Against the success criteria: training without changing the model's maths, met; accuracy, met
(5-fold mean accuracy 0.934 and macro-F1 0.892, above the 0.921 and 0.856 thresholds); cost,
the minimum (beat the T4 fp32 path) met, the bar for recommending Trainium (beat the T4
FlashAttention path) not met.

### What we found on the way

- **Correctness on Neuron.** The weights channel matched its pinned manifest, 159 of 169
  checkpoint tensors loaded (the other 10 are the new classifier head, as on the GPU), and with
  eager attention the NeuronCore logits for one batch matched CPU to 7e-7 to 1.5e-6, with no
  non-finite output in any of 132 modules. PyTorch's attention did not produce the NaN that
  `transformers`' SDPA did for Geneformer, but eager attention was used throughout.
- **NeuronCore memory.** At 6 cells per core in fp32 the training step needs 16.70 GB against
  the 16 GB per core (`NCC_EOOM001`, job `scgpt-trn-dbg-01`, 893 billable seconds). Gradient
  accumulation (`--grad-accum 2` at 3 cells per core) fits at 7.8 GB in fp32 and 6.2 GB in bf16,
  and a CPU test checks that it gives the same update as one batch.
- **Instance memory.** At 6 cells per core in bf16 the compiler was killed for lack of the
  instance's 32 GiB of RAM (`[F137]`, job `scgpt-trn-bf16-b6-01`, 823 billable seconds). On this
  instance 3 cells per core is the largest micro-batch.
- **bf16 helps little.** bf16 trains 1.26 times as fast as fp32 here, not the 2 to 4 times
  estimated; with 3 cells per micro-batch and a device sync after each, the step is probably
  bound by overheads rather than arithmetic (not measured).
- **Compile once.** About 8 minutes of compiling at the start; the five folds reuse the same
  graphs, so later folds take about 10 minutes each.
- **SageMaker restarts.** Both memory failures were reported as "Repairing training cluster due
  to hardware failure" and restarted; each job was stopped after its first attempt's log showed
  the real error.

### Spend

Seven jobs, about $4.41 in all, against a $15 budget: $0.14 (run 1, T4), $0.38 and $0.47 (the
two debug runs), $0.74 (fp32), $0.65 (bf16), $0.35 (bf16 at 6 cells per core, stopped) and
$1.68 (5-fold bf16).

This follows the Geneformer spike in [`TRAINIUM-SPIKE.md`](TRAINIUM-SPIKE.md), which found that
Geneformer V1-10M fine-tunes on `ml.trn1.2xlarge` with the same accuracy as a T4, once attention
runs as `eager`. This plan reuses that spike's launcher, images, account set-up and lessons.

## Question

Can the `scgpt-human` classifier fine-tune on Trainium (`ml.trn1.2xlarge`, both NeuronCores)
with the same accuracy as on a T4, and what does a run cost compared with the T4's two
attention paths?

Out of scope: Trainium 2 and 3 (see "Why Trainium 1 only"), the `scgpt-blood` and `scgpt-cp`
presets, gene classification, inference, and any change to the shipped `scgpt-ft` image or the
`scfm-ft` CLI.

## Baselines (already measured, T4)

From the README's scGPT section: PBMC3k, `scgpt-human` (about 51M parameters, 12 layers,
`d_model` 512, 8 heads), 10 epochs, batch 12, learning rate 5e-5, `max_seq_len` 1200, seed 42,
stratified 5-fold cross-validation over all 2,638 cells on `ml.g4dn.xlarge`.

| T4 path | Precision | Accuracy | Macro-F1 | Billable | Cost at $0.736/h |
|---|---|---|---|---|---|
| FlashAttention (default) | fp16 mixed | 0.933 ± 0.010 | 0.880 ± 0.034 | 2,769 s | $0.57 |
| Standard PyTorch attention, gradient checkpointing | fp32 | 0.934 ± 0.011 | 0.894 ± 0.036 | 15,753 s | $3.22 |

Across 4 seeds × 5 folds the FlashAttention path gives accuracy 0.933 ± 0.012; differences
under about 0.02 between two single-seed runs are not meaningful. A single-split run takes about
11 minutes on the T4. The standard fp32 row is the closest numerical match to what Trainium will
run (no FlashAttention), and the FlashAttention row is the cost to beat.

## Why scGPT cannot simply be installed on the Neuron image

| Blocker | Where | Plan |
|---|---|---|
| `scgpt` 0.2.1 requires `torch<2.2` and Python `<3.11`; the Neuron image has torch 2.9 and Python 3.12 | `scgpt` package metadata | Do not install `scgpt`. Vendor the model code |
| scGPT's `GeneVocab` subclasses `torchtext.vocab.Vocab`; torchtext is discontinued and has no torch 2.9 build | `scgpt/tokenizer/gene_tokenizer.py` | Replace it with a small vocabulary class read from `vocab.json`. The model only needs the vocabulary size and the `<pad>` index |
| `flash-attn` is CUDA-only | `scgpt/model/model.py` import, our `_resolve_use_flash_attn` | Run standard attention (`use_fast_transformer=False`). The backend already renames the checkpoint's `Wqkv.*` tensors to `in_proj_*` for this path |
| fp16 autocast and `torch.cuda.amp.GradScaler` | `src/scfm_ft/backends/scgpt/_train.py` (`_amp`, `scaler`) | fp32, or bf16 without a scaler |
| `torch.cuda.*` calls and a device choice that falls back to CPU | `_train.py` (`device`, `manual_seed_all`, `empty_cache`) | Pick the XLA device; drop the CUDA calls |
| `scgpt/__init__.py` imports its trainer, `scib`, `datasets` and `wandb` paths | `scgpt` package | Vendored files are imported directly, never through `scgpt/__init__.py` |
| Value binning (`scgpt.preprocess.binning`) needs the `scgpt` package | `backend.py` `tokenize` | Tokenize on the existing `scgpt-ft` GPU image, as the Geneformer spike did |

What already suits Neuron:

- **Fixed shapes.** Every cell in a fold uses the same gene list (the fold's 1,200
  highest-variance training genes; the GPU backend's tokens carry no separate CLS token), so
  every batch is 1,200 tokens. Only the last batch needs filling. Folds choose different genes but the same number of them, so all
  five folds should reuse one compiled graph.
- **Ordinary operations.** The classifier path is embeddings, `nn.TransformerEncoder`, layer
  norm and linear heads. The parts not used by classification (`explicit_zero_prob`,
  `do_mvc`, domain batch norm, adversarial head) stay off, as they are in the GPU backend.
- **Memory (estimate).** The standard path keeps an fp32 score matrix of 8 heads × 1,200 ×
  1,200 per cell per layer, about 44 MiB. At 6 cells per NeuronCore that is about 260 MiB per
  layer, or about 3 GiB for 12 layers before softmax and dropout copies, plus about 0.8 GiB of
  weights and Adam state. This estimate was too low. The first Neuron run's training step at 6
  cells per core needed 16.70 GB against the 16 GB per core: 0.79 GB of inputs and weights and
  15.92 GB of compiler scratch, 10.76 GB of it spills from on-chip memory (see run 2 below). The
  forward pass alone compiled and ran at 6 cells per core.

## What to vendor

From the `scgpt` 0.2.1 wheel (`scgpt-0.2.1-py3-none-any.whl`, sha256
`a0b819c60c39bc96b35c529f527afaf538b4c7eb350fe7593bd09760c6d5cc57`, MIT licence):

- `scgpt/model/model.py` (`TransformerModel`, `GeneEncoder`, `ContinuousValueEncoder`,
  `ClsDecoder` and the other heads), `scgpt/model/dsbn.py`, `scgpt/model/grad_reverse.py`:
  about 1,150 lines, copied unchanged except for import paths, with the licence notice and a
  record of the wheel's sha256.
- No tokenizer, preprocessing, trainer or utility code.

They go under `spikes/trainium/scgpt_vendor/`, not under `src/`, so the shipped package and
image do not change. A test asserts the vendored files match the recorded wheel byte for byte
apart from the import lines.

## Code (step 0, done)

All under `spikes/trainium/`, and tested on CPU only:

1. **`scgpt_vendor/`**: `model.py`, `dsbn.py` and `grad_reverse.py` from the wheel, byte for
   byte (they import only torch, numpy and tqdm, so no edits were needed), with scGPT's
   `LICENSE` and a `SOURCE.json` that records the wheel's and each file's sha256. Ruff skips the
   directory so the files stay identical.
2. **`spike_scgpt.py`**, the training script:
   - reads the `<name>_scgpt.npz` that the GPU backend's tokenize stage writes (gene ids, binned
     values, labels, pad id), from anywhere under the `train` channel;
   - verifies the `weights` channel with the repository's own `verify_channel` (a `SHA256SUMS`
     that lists every file is required, and `--weights-manifest-sha256` pins it), shipped in the
     archive as `scfm_integrity.py`;
   - reproduces the GPU backend's folds, per-fold gene choice, model arguments and checkpoint
     rename and load rule; tests compare the folds and the loaded weights with the GPU
     backend's own functions;
   - replaces scGPT's torchtext `GeneVocab` with a small class read from `vocab.json`;
   - turns off the encoder's nested-tensor and fused paths and, with `--attn eager` (the
     default), swaps each attention module's class so it computes softmax attention instead of
     calling SDPA; a test checks the logits match the default path;
   - trains with Adam and gradient clipping at 1.0, fixed-shape batches (drop the last partial
     training batch, fill the last evaluation batch), `--dtype fp32|bf16`,
     `--num-crossval-splits 1|5`, and data parallel over NeuronCores under `torchrun`;
   - reports untrained (fold 1) and trained accuracy and macro-F1 per fold, the mean and
     standard deviation, step times and cells per second as `SPIKE_RESULT`;
   - keeps `--debug-forward`: CPU against device logits for one batch, and the first module
     that outputs NaN.
3. **`launch_spike.py`**: `--path scgpt` packages `spike_scgpt.py`, `spike_train.py` (shared
   helpers), `scfm_integrity.py` and `scgpt_vendor/`; `--weights-s3` adds the `weights` channel
   (required for this path and refused for the others); `--num-crossval-splits`, `--dtype`,
   `--preset-dir` and `--weights-manifest-sha256` pass through; `--cores 2` is allowed. The path
   runs on `ml.trn1.2xlarge` only.
4. **`tests/test_scgpt_trainium_spike.py`**: the vendored files against `SOURCE.json`, the
   vocabulary class, fold and checkpoint-loading parity with the GPU backend, eager against
   default attention, refusal of tampered or unpinned weights, the launcher options, and the
   packaged archive extracted and run on its own (single split and 5-fold, fp32 and bf16) on a
   tiny random scGPT-shaped checkpoint.

No new code is needed for run 1. The existing `sagemaker/launch.py --backend scgpt` job with
`--num-crossval-splits 1` writes `tokenized/<name>_scgpt.npz` into its model output and reports
the T4 single-split result, with the main launcher's controls (network isolation, manifest
pins, bucket checks) on.

Found while building it: the first version of the eager-attention switch wrapped each module's
bound `forward`. A `deepcopy` of the model, which `--debug-forward` uses as its CPU reference,
then still called the original module, in training mode. The CPU test caught it (logits
differed by 0.26), and the switch now changes the module's class instead.

## Runs

Each step runs only after the previous one passes. All jobs use seed 42, 10 epochs, learning
rate 5e-5 and `max_seq_len` 1200. On Trainium each optimizer step covers 12 cells, as on the
T4: 3 cells per core per micro-batch, 2 micro-batches (`--grad-accum 2`) and 2 cores, so the
number and size of optimizer steps match the T4 runs. (Planned as 6 cells per core without
accumulation, which does not fit; see "Results".) All five runs were done; their outcomes are in
"Results".

| # | Job | Instance | Purpose | Estimated cost |
|---|---|---|---|---|
| 0 | Local CPU tests (done) | none | Vendored code, shim and script run end to end on a tiny model | $0 |
| 1 | `sagemaker/launch.py --backend scgpt`, single split | `ml.g4dn.xlarge`, `scgpt-ft` image, FlashAttention | Tokens for the Neuron runs, and a T4 single-split baseline on the identical split | $0.15 |
| 2 | Neuron debug | `ml.trn1.2xlarge`, fp32, 2 steps, `--debug-forward` | Checkpoint loads; logits match CPU; no NaN | $0.40 |
| 3 | Neuron fp32, single split | `ml.trn1.2xlarge`, 2 cores | Accuracy against run 1; throughput | $0.80 |
| 4 | Neuron bf16, single split | `ml.trn1.2xlarge`, 2 cores | Whether bf16 keeps accuracy and how much faster it is | $0.60 |
| 5 | Neuron 5-fold, best of 3 and 4 | `ml.trn1.2xlarge`, 2 cores | Full comparison with the T4 5-fold table | $1.00 to $2.70 |

Run 5 happens only if run 3 or 4 meets the accuracy criterion. Total estimate: under $6.
Budget: $15. Stop and report at $25.

## Expected cost (estimate, to be replaced by measurements)

From rough operation counts, a scGPT training step costs about 2.3 times a Geneformer V1-10M step
per cell (12 layers at width 512 over 1,200 tokens, against 6 layers at width 256 over 2,048).
Geneformer trained 52 cells per second on both cores in fp32, so scGPT might reach about 20 to
25. A 5-fold run trains about 105,000 cells (5 folds × 10 epochs × 2,110 training cells):

| Path | Estimated billable time | Estimated cost |
|---|---|---|
| T4 FlashAttention, fp16 (measured) | 46 min | $0.57 |
| T4 standard attention, fp32 (measured) | 4 h 23 min | $3.22 |
| Trainium fp32, 2 cores | 85 to 105 min | $2.20 to $2.70 |
| Trainium bf16, 2 cores, if bf16 runs 2 to 4 times faster | 35 to 50 min | $0.90 to $1.30 |

On these estimates Trainium beats the T4's fp32 standard-attention path, and its bf16 run may
approach but probably not beat the T4's FlashAttention path. To match $0.57, a 5-fold run on
Trainium would have to finish in about 22 billable minutes, which means about 250 cells per
second after the fixed start-up of about 15 minutes. Treat this as the spike's main open
question, not as an expected outcome.

## Success criteria

- **Trains without changing the model's maths**: only device, precision and attention
  implementation change. The checkpoint loads the same tensors as on the GPU.
- **Accuracy**: single split within 2 points of run 1 on the same held-out cells (about 5 of the
  264). 5-fold within the T4's seed-to-seed range: mean accuracy at least 0.921 and mean macro-F1
  at least 0.856 (the pooled means minus one standard deviation).
- **Cost**: a 5-fold run cheaper than the T4 standard fp32 path ($3.22) is the minimum for scGPT
  on Trainium to be worth keeping. Cheaper than the T4 FlashAttention path ($0.57) is the bar for
  recommending it.
- **Fail fast**: stop if run 2 shows NaN after one debug iteration, or if the checkpoint does not
  load.

## Risks

- **SDPA NaN.** On Neuron, `transformers`' SDPA attention returned NaN for Geneformer. PyTorch's
  `nn.MultiheadAttention`, which `nn.TransformerEncoderLayer` uses, also calls
  `scaled_dot_product_attention` when it does not return attention weights. Run 2 checks this
  with `--debug-forward`. If it fails, replace the encoder layer's attention call with explicit
  softmax attention in the spike script (a small patch outside the vendored files) and rerun.
- **Encoder fast path.** In evaluation, `nn.TransformerEncoder` may take a fused or
  nested-tensor path. Build it with `enable_nested_tensor=False`. The fused path is written for
  CPU and CUDA; whether it is skipped on XLA is unverified.
- **Compile time.** Twelve layers over 1,200 tokens will compile for longer than Geneformer V1-10M.
  Compiling counts against the job's runtime cap. `launch_spike.py` caps jobs at one hour; run 5
  in fp32 may need two, which means raising that constant (the launcher policy allows up to 12
  hours).
- **bf16 accuracy.** The T4 runs use fp16 or fp32, never bf16. If bf16 loses accuracy, the fp32
  numbers stand.
- **SageMaker restart loop.** A crash that SageMaker reports as a hardware failure restarts the
  job until its cap. Watch for `Interrupted` and stop the job.

## Security

The Geneformer spike's security gate applies unchanged: spike-only code and jobs, digest-pinned
images, a one-hour runtime cap by default, public PBMC3k data only, and network access on during
the job. In addition:

- **Weights are third-party input.** The scGPT checkpoint comes from the weights bucket as a
  `weights` channel. The spike script verifies the channel's `SHA256SUMS` before loading, using
  the repository's existing check, and loads with `weights_only=True`.
- **Vendored code is pinned.** The vendored files are checked against the recorded wheel hash,
  and nothing else from `scgpt` is installed or imported.
- **Execution role.** It already reads the weights bucket for the GPU backend. It needs the same
  temporary Neuron image-pull statement as the Geneformer spike.

## Account changes (temporary, made by an account admin)

The same two changes the Geneformer spike used, applied for these runs and to be removed when
the spike ends:

1. `ml.trn1.2xlarge` in the launcher policy's `DenyUnapprovedInstanceTypes` allowlist.
2. The Neuron image-pull statement on the SageMaker execution role (see the README's Trainium
   section).

## Why Trainium 1 only

Per chip, AWS's published figures put Trainium 2 at about 4 times Trainium 1's performance and
Trainium 3 at about twice Trainium 2's, at roughly 4 and 7 to 8 times the hourly price, so
price/performance per chip is about level. Their advantage is scale (more memory, faster
interconnect, FP8) for models far larger than scGPT. SageMaker training jobs also offer no
single-chip Trainium 2 or 3 instance: the only Trainium 2 training instance is
`ml.trn2.48xlarge` (16 chips, $97.52/h, us-east-2), `ml.trn2.3xlarge` is offered only on
SageMaker HyperPod, and Trainium 3 only on EC2. Prices are from the AWS price list of
2026-11-30. Revisit for much larger models or datasets.

## Open questions

- ~~Does `nn.MultiheadAttention` return NaN on Neuron the way `transformers`' SDPA did?~~ Not
  tested directly: the runs used eager attention, which matched CPU.
- ~~Does one compiled graph serve all five folds?~~ Yes.
- ~~How fast is bf16 against fp32, and does it keep accuracy?~~ 1.26 times as fast; accuracy kept.
- ~~Is the estimated 20 to 25 cells per second in fp32 close?~~ Yes: 27.5.
- Would larger micro-batches (an instance with more RAM, or a smaller compiled graph) make bf16
  fast enough to beat the T4's FlashAttention path? Untested.
