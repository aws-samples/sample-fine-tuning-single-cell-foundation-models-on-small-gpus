# Trainium spike scripts

Throwaway code for [`docs/TRAINIUM-SPIKE.md`](../../docs/TRAINIUM-SPIKE.md). Not packaged, not
run by CI, and not run on Neuron hardware yet. Read the design doc first.

| Run | `--path` | Image | Instance |
|---|---|---|---|
| T4 reference | `ref` | the existing `geneformer-ft` image, by digest | `ml.g4dn.xlarge` |
| Path B (transformers 5.x) | `b` | AWS Neuron training image, by digest | `ml.trn1.2xlarge` |
| Path A (Optimum Neuron) | `a` | AWS Neuron training image, by digest | `ml.trn1.2xlarge` |

All three run `spike_train.py` on the same tokenized dataset, the same seed and the same
split (80/10/10, optionally grouped by `--group-column`), padded to 2048, so the numbers
compare. Run the reference first and record it. Results land in `spike_result.json` in the
job's model output and in the log after `SPIKE_RESULT`.

## Steps

1. Package (no AWS calls): `python spikes/trainium/launch_spike.py package --path b --out spike-b.tar.gz`
2. Upload the archive to S3 and note the printed sha256.
3. Dry run (prints the request, submits nothing):
   `python spikes/trainium/launch_spike.py run --path b --job-name ... --role ... --image-uri <repo>@sha256:... --source-s3 ... --data-s3 ... --output-s3 ...`
4. Add `--submit` to create the job. This starts billing; the cap is one hour.

## Inputs you must supply

- **Neuron training image URI, pinned by digest.** Not chosen here: the tag and the Neuron SDK
  inside it are unverified. The launcher policy does not need `ecr:DescribeImages` for it,
  because a digest-pinned URI is used as given. The execution role must be able to pull it
  (unverified).
- **Tokenized dataset in S3** (the same `train/smoke/` data as the reference run), public or
  synthetic only. This helper turns network isolation off.

## Known limits

- Each job downloads the pinned Geneformer revision from Hugging Face and pip-installs the
  requirements at start, so it needs internet. This is a spike-only exception to the repo's
  network-isolation default (see the design doc's security gate).
- The entrypoint-override delivery (archive as an input channel) and the Optimum Neuron trainer
  API names are untested on the Neuron images. The first attempt used script mode, which failed on
  the geneformer-ft image: its toolkit skips the archive when /opt/ml/code already exists.
- Step times include a device sync per step, which is slower than a free-running loop.

## Images (resolved from the registries on 2026-11-30; re-check before use)

Pass these to `--image-uri` exactly as digest-pinned URIs, with your account's own ID for the
private repo. The DLC rows come from the AWS-owned registry `763104351884`.

| Run | Image | Digest |
|---|---|---|
| T4 reference | your `geneformer-ft` image, built from this repository | its digest (`aws ecr describe-images --repository-name geneformer-ft`) |
| Path B | `763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training-neuronx:2.9.0-neuronx-py312-sdk2.30.0-ubuntu24.04` (Neuron SDK 2.30.0, torch 2.9.0, Python 3.12) | `sha256:4259ae3ba891f2d9a0dbd6a45f5941c7202ab0eca010f10feee3e987eaf648a5` |
| Path A | `763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training-neuronx:2.8.0-neuronx-py311-sdk2.26.1-ubuntu22.04` (Neuron SDK 2.26.1, torch 2.8.0, Python 3.11) | `sha256:0de7a995f17e0ef82a633210e22411abcbb2198798bb95aabe96d1cecdc362b7` |

Path A uses the older image on purpose: `optimum-neuron` 0.4.5 pins `torch-neuronx` 2.8.0, so
`requirements-a.txt` pins `optimum-neuron==0.4.5` to match. That pairing is inferred from the
pins, not tested. Both DLC images are about 15 GB.

## T4 reference run

Purpose: produce the accuracy and speed baseline the Neuron runs are compared with, and
shake out the script, the archive delivery and the dataset before any Trainium spend. It runs
on the existing `geneformer-ft` image, so it needs no new image, and the weights are already
in it (`--model-dir /Geneformer/Geneformer-V1-10M`, the same pinned revision the Neuron runs
download).

Inputs the job role can actually read (from `docs/iam/sagemaker-execution-policy.json`):

- the source archive and the tokenized dataset must sit under the data bucket and prefix the
  execution role may read (`s3:GetObject` on `<DATA_BUCKET>/<DATA_PREFIX>/*`). This plan assumes
  that prefix covers `train/`, which is unverified; an `AccessDenied` at job start means it does
  not;
- `--output-s3` must be under `s3://sagemaker-<region>-<account>/scfm-ft/output/`, the only
  place that role may write.

```sh
python spikes/trainium/launch_spike.py package --path ref --out spike-ref.tar.gz
# upload spike-ref.tar.gz to s3://<data bucket>/train/spike/, then:
python spikes/trainium/launch_spike.py run --path ref --instance-type ml.g4dn.xlarge \
  --job-name trn-spike-ref-01 --role <execution role ARN> \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/geneformer-ft@sha256:<digest> \
  --model-dir /Geneformer/Geneformer-V1-10M \
  --source-s3 s3://<data bucket>/train/spike/spike-ref.tar.gz \
  --data-s3 s3://<data bucket>/train/smoke/ \
  --output-s3 s3://sagemaker-us-east-1-<account>/scfm-ft/output/ \
  --label-column cell_type --max-steps 200 --batch-size 8
# read the request, then add --submit
```

The smoke data in `s3://<data bucket>/train/smoke/` is a raw `pbmc3k.loom` (about 2,600 cells,
8 cell types, one donor, so no `--group-column`). This job tokenizes it itself with the same
Geneformer tokenizer settings as `scfm_ft.tokenize` (V1, 2048) and writes the result to
`tokenized/spike.dataset` in the job output. The Neuron images have no Geneformer package, so
the Neuron runs take that tokenized dataset as input, which also guarantees all three runs see
identical tokens. After the reference run, extract `model.tar.gz` from the job
output, find `tokenized/spike.dataset` inside it, upload that directory to
`s3://<data bucket>/train/spike/tokenized/spike.dataset/`, and pass
`--data-s3 s3://<data bucket>/train/spike/tokenized/` for Paths A and B. Skipped on purpose for
the spike: the manifest hash check (`SHA256SUMS`) that `sm_entry.py` performs; public PBMC3k
data only.

Run it twice with different `--job-name` and the same seed. The gap between the two runs is
the noise floor the Neuron results are judged against. Use the same `--max-steps`,
`--batch-size`, `--seed`, `--label-column` and `--group-column` for every run.

Checks while it runs: the log shows `SPIKE_RESULT`; `data.valid` is large enough that one
cell is not a whole percentage point; accuracy rises above the printed untrained baseline;
the loop did not recompile (steady step time is flat).

Cost: one `ml.g4dn.xlarge` job, capped at one hour by `launch_spike.py`. The SageMaker hourly
price is unverified; check it before submitting.

## Before the Neuron runs

- The execution role's `PullTrainingImages` statement covers only `geneformer-ft` and
  `scgpt-ft`. Pulling from `763104351884` needs an added statement allowing
  `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer` and `ecr:BatchCheckLayerAvailability` on
  that registry's `pytorch-training-neuronx` repository. This is an account change an
  account admin makes, and it is the first thing to check if a Neuron job fails to start. Whether the AWS
  registry's own repository policy admits your account is unverified.
- The launcher policy must allow `ml.trn1.2xlarge` (see the design doc's security gate).

## scGPT (`--path scgpt`)

The plan, baselines and success criteria are in
[`docs/SCGPT-TRAINIUM-SPIKE.md`](../../docs/SCGPT-TRAINIUM-SPIKE.md). The scGPT script,
`spike_scgpt.py`, runs scGPT's model code from `scgpt_vendor/` (copied unchanged from the scgpt
0.2.1 wheel) on the Neuron image, where the `scgpt` package cannot be installed.

1. **Tokens and a T4 baseline.** Run the normal scGPT job with `sagemaker/launch.py --backend
   scgpt --num-crossval-splits 1` (see the README's scGPT section). Its model archive holds
   `tokenized/<name>_scgpt.npz`; upload that file under your data prefix.
2. **Package and run on Trainium.** The weights channel is the weights bucket root, as for the GPU
   job (it holds `SHA256SUMS` and `scGPT_human/`); pin the manifest with its sha256:

   ```bash
   python spikes/trainium/launch_spike.py package --path scgpt --out spike-scgpt.tar.gz
   python spikes/trainium/launch_spike.py run --path scgpt --cores 2 --job-name scgpt-trn-01 \
     --role <execution role ARN> \
     --image-uri 763104351884.dkr.ecr.<region>.amazonaws.com/pytorch-training-neuronx@sha256:<digest> \
     --source-s3 s3://<data bucket>/<prefix>/spike-scgpt.tar.gz \
     --data-s3 s3://<data bucket>/<prefix>/scgpt/ \
     --weights-s3 s3://<weights bucket>/ --weights-manifest-sha256 <sha256 of SHA256SUMS> \
     --output-s3 s3://<output bucket>/<output prefix>/ \
     --batch-size 3 --grad-accum 2 --epochs 10 --max-steps 0 --num-crossval-splits 5 \
     --dtype bf16 --max-runtime 7200
   ```

   `--batch-size 3 --grad-accum 2` on 2 cores gives 12 cells per optimizer step, the same as the
   GPU backend's batch of 12. Start with `--max-steps 2 --debug-forward` to check the checkpoint
   loads and the logits match CPU before a full run. A 5-fold run takes about 65 minutes.

### scGPT troubleshooting

- **`NCC_EOOM001 Maximum peak HBM usage ... exceeds HBM limit of 16.00GB` while compiling.** The
  training step does not fit in one NeuronCore's memory. At `max_seq_len` 1200, 6 cells per core
  in fp32 needs 16.7 GB. Use `--batch-size 3 --grad-accum 2`, which peaks at about 8 GB.
- **`[F137] neuronx-cc was forcibly killed ... insufficient system memory`.** The compiler ran
  out of the instance's 32 GiB of RAM, which both training processes share with it. This
  happens at 6 cells per core in bf16. Use `--batch-size 3 --grad-accum 2`.
- **The job restarts with "Repairing training cluster due to hardware failure".** Both errors
  above are reported this way, and the job restarts until its cap. Stop it and read the first
  log stream.
