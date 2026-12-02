# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Package and (optionally) submit one Trainium-spike SageMaker training job.

Throwaway helper for docs/TRAINIUM-SPIKE.md. It is NOT sagemaker/launch.py and does not
carry that launcher's controls (bucket baseline check, network isolation, manifest pins).
It exists because the spike runs a stock AWS image with the code delivered as a source archive input channel, which sagemaker/launch.py deliberately does not do.

By default it prints the job request and submits nothing. ``--submit`` creates the job and
starts billing. Use it only with public or synthetic data.

  1. package   python launch_spike.py package --path b --out spike-b.tar.gz
               (prints the sha256; upload the file to S3)
  2. dry run   python launch_spike.py run --path b ... (prints the request)
  3. submit    the same command with --submit
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Only these instance types: the spike target, and the T4 for the reference run. The
# account's launcher policy enforces the same list.
INSTANCE_TYPES = ("ml.trn1.2xlarge", "ml.g4dn.xlarge")
# Default runtime cap per job, and the most --max-runtime may ask for. Two hours covers a
# 10-epoch scGPT single split on Trainium (compile included); the launcher policy allows 12.
DEFAULT_RUNTIME_SECONDS = 3600
MAX_RUNTIME_SECONDS = 7200
_DIGEST_URI = re.compile(r"^\d{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com(?:\.cn)?/[^:@]+@sha256:[0-9a-f]{64}$")
_PATHS = {
    "a": "requirements-a.txt",
    "b": "requirements-b.txt",
    "ref": "requirements-ref.txt",
    "scgpt": "requirements-scgpt.txt",
}
_SCRIPTS = {"a": "spike_train.py", "b": "spike_train.py", "ref": "spike_train.py", "scgpt": "spike_scgpt.py"}
_VENDOR = ("__init__.py", "model.py", "dsbn.py", "grad_reverse.py", "LICENSE", "SOURCE.json")
# The repository's own manifest check (standard library only), shipped beside the scGPT script.
_INTEGRITY = HERE.parent.parent / "src" / "scfm_ft" / "integrity.py"


def archive_members(path: str) -> list[tuple[Path, str]]:
    """(source file, name in the archive) for one path's source archive."""
    if path not in _PATHS:
        raise ValueError(f"path must be one of {sorted(_PATHS)}")
    members = [(HERE / "spike_train.py", "spike_train.py"), (HERE / _PATHS[path], "requirements.txt")]
    if path == "scgpt":
        members.append((HERE / "spike_scgpt.py", "spike_scgpt.py"))
        members.append((_INTEGRITY, "scfm_integrity.py"))
        members += [(HERE / "scgpt_vendor" / f, f"scgpt_vendor/{f}") for f in _VENDOR]
    return members


def package(path: str, out: str) -> str:
    """Write the source archive (scripts, requirements.txt, vendored code); return its sha256."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for src, name in archive_members(path):
            data = src.read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0  # reproducible archive
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    Path(out).write_bytes(buf.getvalue())
    return hashlib.sha256(buf.getvalue()).hexdigest()


def build_request(a: argparse.Namespace) -> dict:
    if a.instance_type not in INSTANCE_TYPES:
        raise SystemExit(f"--instance-type must be one of {INSTANCE_TYPES}")
    if not _DIGEST_URI.match(a.image_uri):
        raise SystemExit("--image-uri must be an ECR URI pinned by digest (<registry>/<repo>@sha256:<64 hex>)")
    if not a.source_s3.startswith("s3://") or not a.data_s3.startswith("s3://") or not a.output_s3.startswith("s3://"):
        raise SystemExit("--source-s3, --data-s3 and --output-s3 must be s3:// URIs")
    if a.cores != 1 and (a.path not in ("b", "scgpt") or a.instance_type != "ml.trn1.2xlarge"):
        raise SystemExit("--cores 2 is only for Path B or scGPT on ml.trn1.2xlarge (two NeuronCores)")
    if (a.path == "scgpt") != bool(a.weights_s3):
        raise SystemExit("--weights-s3 is required for --path scgpt and only accepted there")
    if a.weights_s3 and not a.weights_s3.startswith("s3://"):
        raise SystemExit("--weights-s3 must be an s3:// URI")
    if a.path == "scgpt" and a.instance_type != "ml.trn1.2xlarge":
        raise SystemExit("--path scgpt runs on ml.trn1.2xlarge; the T4 baseline uses sagemaker/launch.py")
    if a.max_runtime > MAX_RUNTIME_SECONDS:
        raise SystemExit(f"--max-runtime is capped at {MAX_RUNTIME_SECONDS} seconds for the spike")
    if bool(a.subnets) != bool(a.security_group_ids):
        raise SystemExit("pass --subnets and --security-group-ids together, or neither")

    if a.path == "scgpt":
        args = {
            "device": "xla",
            "batch-size": a.batch_size,
            "epochs": a.epochs,
            "max-steps": a.max_steps,
            "seed": a.seed,
            "num-crossval-splits": a.num_crossval_splits,
            "dtype": a.dtype,
            "preset-dir": a.preset_dir,
            "grad-accum": a.grad_accum,
        }
        if a.attn != "default":
            args["attn"] = a.attn
        if a.weights_manifest_sha256:
            args["weights-manifest-sha256"] = a.weights_manifest_sha256
        return _request(a, args)
    args = {
        "runner": "optimum" if a.path == "a" else "plain",
        "device": "cuda" if a.path == "ref" else "xla",
        "batch-size": a.batch_size,
        "max-steps": a.max_steps,
        "epochs": a.epochs,
        "label-column": a.label_column,
        "model-subdir": a.model_subdir,
        "seed": a.seed,
    }
    if a.attn != "default":
        args["attn"] = a.attn
    if a.group_column:
        args["group-column"] = a.group_column
    if a.model_dir:
        args["model-dir"] = a.model_dir
    return _request(a, args)


def _request(a: argparse.Namespace, args: dict) -> dict:
    container_args = [x for k, v in args.items() for x in (f"--{k}", str(v))]
    if a.debug_forward:
        container_args.append("--debug-forward")
    archive = a.source_s3.rsplit("/", 1)[-1]
    # The archive arrives as an ordinary input channel (SageMaker stages it under
    # /opt/ml/input/data/code/), and the entrypoint is overridden to unpack and run it. Script
    # mode is not used: the training toolkit skips the source archive when the image already
    # has /opt/ml/code (geneformer-ft does) and runs the image's own entry script instead.
    # Each entrypoint element is limited to 256 characters by the API, so keep this compact.
    # The geneformer-ft venv has no pip and its requirements file is only a comment, so pip
    # runs only when the file has an entry.
    run = "python3" if a.cores == 1 else f"torchrun --nproc_per_node={a.cores}"
    script = (
        f"mkdir -p /tmp/s;tar xzf /opt/ml/input/data/code/{archive} -C /tmp/s;"
        "grep -q '^[^#[:space:]]' /tmp/s/requirements.txt&&python3 -m pip install -q -r /tmp/s/requirements.txt;"
        f'exec {run} /tmp/s/{_SCRIPTS[a.path]} "$@"'
    )
    if len(script) > 256:
        raise SystemExit("archive file name is too long for the 256-character entrypoint limit")
    entrypoint = ["/bin/sh", "-c", script, "spike"]
    req = {
        "TrainingJobName": a.job_name,
        "RoleArn": a.role,
        "AlgorithmSpecification": {
            "TrainingImage": a.image_uri,
            "TrainingInputMode": "File",
            "ContainerEntrypoint": entrypoint,
            "ContainerArguments": container_args,
        },
        "InputDataConfig": [
            {
                "ChannelName": "train",
                "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": a.data_s3, "S3DataDistributionType": "FullyReplicated"}},
            },
            {
                "ChannelName": "code",
                "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": a.source_s3, "S3DataDistributionType": "FullyReplicated"}},
            },
        ],
        "OutputDataConfig": {"S3OutputPath": a.output_s3, **({"KmsKeyId": a.kms_key} if a.kms_key else {})},
        "ResourceConfig": {"InstanceType": a.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 100},
        "StoppingCondition": {"MaxRuntimeInSeconds": a.max_runtime},
        # Network is ON: the job pip-installs and downloads the pinned Geneformer revision.
        # Spike-only exception to the repo's network-isolation default; public/synthetic data only.
        "EnableNetworkIsolation": False,
        # No Tags: the launcher policy does not grant sagemaker:AddTags, and a tagged request
        # is refused as a whole. The job name carries the purpose instead.
    }
    if a.weights_s3:
        req["InputDataConfig"].append(
            {
                "ChannelName": "weights",
                "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": a.weights_s3, "S3DataDistributionType": "FullyReplicated"}},
            }
        )
    if a.subnets:
        req["VpcConfig"] = {"SecurityGroupIds": a.security_group_ids, "Subnets": a.subnets}
    return req


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("package", help="build the source archive")
    pk.add_argument("--path", choices=sorted(_PATHS), required=True)
    pk.add_argument("--out", required=True)
    r = sub.add_parser("run", help="print (or submit) the training job request")
    r.add_argument("--path", choices=sorted(_PATHS), required=True)
    r.add_argument("--job-name", required=True)
    r.add_argument("--role", required=True, help="SageMaker execution role ARN")
    r.add_argument("--image-uri", required=True, help="digest-pinned ECR URI of the training image")
    r.add_argument("--source-s3", required=True, help="s3:// URI of the archive from `package`")
    r.add_argument("--data-s3", required=True, help="s3:// prefix of the tokenized dataset (public/synthetic only)")
    r.add_argument("--output-s3", required=True)
    r.add_argument("--region", default="us-east-1")
    r.add_argument("--instance-type", default="ml.trn1.2xlarge", choices=INSTANCE_TYPES)
    r.add_argument(
        "--max-runtime",
        type=int,
        default=DEFAULT_RUNTIME_SECONDS,
        help=f"seconds before SageMaker stops the job (default {DEFAULT_RUNTIME_SECONDS}, at most {MAX_RUNTIME_SECONDS})",
    )
    r.add_argument("--kms-key", default=None)
    r.add_argument("--subnets", nargs="*", default=None)
    r.add_argument("--security-group-ids", nargs="*", default=None)
    r.add_argument("--label-column", default="cell_type")
    r.add_argument("--group-column", default=None)
    r.add_argument("--model-subdir", default="Geneformer-V1-10M")
    r.add_argument(
        "--model-dir",
        default=None,
        help="Weights already in the image (e.g. /Geneformer/Geneformer-V1-10M on geneformer-ft); "
        "default downloads the pinned revision from Hugging Face.",
    )
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--max-steps", type=int, default=200)
    r.add_argument("--epochs", type=int, default=1)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--attn", choices=["default", "eager", "sdpa"], default="default")
    r.add_argument("--cores", type=int, choices=[1, 2], default=1, help="NeuronCores to train on (data parallel)")
    r.add_argument("--debug-forward", action="store_true", help="log CPU-vs-device logits and the first NaN module")
    g = r.add_argument_group("scGPT (--path scgpt)")
    g.add_argument("--weights-s3", default=None, help="s3:// prefix of the scGPT weights (holds SHA256SUMS and scGPT_human/)")
    g.add_argument("--weights-manifest-sha256", default="", help="expected sha256 of the weights SHA256SUMS")
    g.add_argument("--preset-dir", default="scGPT_human")
    g.add_argument("--num-crossval-splits", type=int, choices=[1, 5], default=1)
    g.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    g.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    r.add_argument("--submit", action="store_true", help="create the job (starts billing)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    if a.cmd == "package":
        print(f"{a.out} sha256={package(a.path, a.out)}")
        return
    req = build_request(a)
    print(json.dumps(req, indent=2))
    if not a.submit:
        print("\nDry run: nothing submitted. Add --submit to create the job.")
        return
    import boto3

    boto3.client("sagemaker", region_name=a.region).create_training_job(**req)
    print(f"Submitted {a.job_name}")


if __name__ == "__main__":
    main()
