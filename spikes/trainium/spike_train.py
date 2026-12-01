# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Trainium feasibility spike: fine-tune Geneformer on one device and report numbers.

Throwaway code for docs/TRAINIUM-SPIKE.md. It is not part of the shipped package and is
not run by CI. It has not been run on Neuron hardware; every device call below is
unverified until the spike runs.

One script covers the three runs the design compares, so they share data loading, the
split, fixed padding and the metrics:

  --runner plain    --device xla    Path B: plain PyTorch loop on Neuron (transformers 5.x)
  --runner optimum  --device xla    Path A: Optimum Neuron trainer (transformers 4.57.x)
  --runner plain    --device cuda   T4 reference run on the same split and seed

Fixed shapes: every batch is padded or truncated to --max-length, and the last short
batch is filled with copies of its first row (those rows are ignored in the metrics).
Neuron compiles one graph per input shape, so a changing shape means a recompile.

Writes spike_result.json under --out-dir and prints it after "SPIKE_RESULT ".
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path

# Geneformer's token dictionaries put <pad> at 0 for both V1 and V2.
DEFAULT_PAD_ID = 0
# Pinned Geneformer revision, the same one sagemaker/Dockerfile clones.
GENEFORMER_REVISION = "1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5"
WARMUP_STEPS = 3  # steps excluded from the steady-state step time


# --- pure helpers (unit tested, no torch) ---------------------------------------------------


def label_map(values) -> dict:
    """Stable label -> integer id map: sorted distinct values."""
    return {v: i for i, v in enumerate(sorted(set(values), key=str))}


def split_indices(n: int, seed: int, fractions=(0.8, 0.1, 0.1), groups=None) -> dict:
    """Deterministic train/valid/test index split.

    With ``groups`` (one value per row, e.g. donor) whole groups go to one split, so no
    group appears on both sides. Without it rows are shuffled individually.
    """
    rng = random.Random(seed)
    names = ("train", "valid", "test")
    if groups is None:
        order = list(range(n))
        rng.shuffle(order)
        cut1 = int(n * fractions[0])
        cut2 = cut1 + int(n * fractions[1])
        return {"train": order[:cut1], "valid": order[cut1:cut2], "test": order[cut2:]}
    by_group: dict = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    keys = sorted(by_group, key=str)
    rng.shuffle(keys)
    out: dict = {k: [] for k in names}
    targets = [f * n for f in fractions]
    for key in keys:
        # Fill the split that is furthest below its target share.
        gaps = [targets[j] - len(out[names[j]]) for j in range(3)]
        out[names[gaps.index(max(gaps))]].extend(by_group[key])
    return out


def pad_row(ids, length: int, pad_id: int) -> tuple[list[int], list[int]]:
    """Truncate or pad one token list to ``length``; return (input_ids, attention_mask)."""
    ids = list(ids)[:length]
    n = len(ids)
    return ids + [pad_id] * (length - n), [1] * n + [0] * (length - n)


def fixed_batches(indices, batch_size: int):
    """Yield (batch_indices, n_real). The last batch is filled up to ``batch_size``."""
    for start in range(0, len(indices), batch_size):
        chunk = list(indices[start : start + batch_size])
        n_real = len(chunk)
        chunk += [chunk[0]] * (batch_size - n_real)
        yield chunk, n_real


def rank_batches(order, batch_size: int, rank: int, world: int):
    """Full batches of ``order`` for one data-parallel rank.

    Global step k uses batches k*world .. k*world+world-1; rank r takes the r-th of them,
    so ranks see disjoint cells and one global step covers batch_size*world cells.
    """
    full = len(order) // (batch_size * world) * (batch_size * world)
    for start in range(rank * batch_size, full, batch_size * world):
        yield order[start : start + batch_size]


def summarize_steps(step_seconds: list[float], batch_size: int, warmup: int = WARMUP_STEPS) -> dict:
    """First-step time (includes compile) and steady-state step time and throughput."""
    if not step_seconds:
        return {"first_step_s": None, "steady_step_s": None, "samples_per_s": None, "steps": 0}
    steady = step_seconds[warmup:] or step_seconds[-1:]
    med = statistics.median(steady)
    return {
        "first_step_s": round(step_seconds[0], 3),
        "steady_step_s": round(med, 4),
        "samples_per_s": round(batch_size / med, 2) if med > 0 else None,
        "steps": len(step_seconds),
    }


# --- data and model --------------------------------------------------------------------------


def find_input(channel_dir: str) -> tuple[str, Path]:
    """Return ("dataset", path) for a tokenized ``*.dataset`` dir, else ("loom", path)."""
    root = Path(channel_dir)
    datasets_found = sorted(p for p in root.rglob("*.dataset") if p.is_dir())
    if datasets_found:
        return "dataset", datasets_found[0]
    looms = sorted(root.rglob("*.loom"))
    if looms:
        return "loom", looms[0]
    raise FileNotFoundError(f"No *.dataset directory or *.loom file under {channel_dir}")


def tokenize_loom(loom: Path, args) -> Path:
    """Tokenize a loom like scfm_ft.tokenize.tokenize does (needs the geneformer package).

    The result goes under --out-dir so it comes back in the job output and can be reused,
    unchanged, as the input of the Neuron runs.
    """
    import shutil
    import tempfile

    from geneformer import TranscriptomeTokenizer

    out = Path(args.out_dir) / "tokenized"
    out.mkdir(parents=True, exist_ok=True)
    tk = TranscriptomeTokenizer(
        custom_attr_name_dict={args.label_column: args.label_column},
        model_input_size=args.max_length,
        model_version=args.model_version,
        nproc=args.nproc,
    )
    with tempfile.TemporaryDirectory() as scan:
        shutil.copy(loom, Path(scan) / loom.name)
        tk.tokenize_data(scan, str(out), "spike", file_format="loom")
    return out / "spike.dataset"


def load_arrow_dir(dataset_dir: str):
    """Read a saved dataset's ``data-*.arrow`` files, ignoring its Hugging Face metadata."""
    import pyarrow as pa
    from datasets import Dataset

    files = sorted(Path(dataset_dir).glob("data-*.arrow"))
    if not files:
        raise FileNotFoundError(f"No data-*.arrow files in {dataset_dir}")
    tables = []
    for f in files:
        with pa.memory_map(str(f)) as src:
            tables.append(pa.ipc.open_stream(src).read_all())
    table = pa.concat_tables(tables).replace_schema_metadata(None)
    return Dataset(table)


def load_rows(dataset_dir: str, label_column: str, group_column: str | None):
    from datasets import DatasetDict, load_from_disk

    try:
        ds = load_from_disk(dataset_dir)
    except (TypeError, ValueError, KeyError) as e:
        # A dataset saved by datasets 5.x carries feature metadata 4.x cannot parse.
        print(f"load_from_disk failed ({type(e).__name__}: {e}); reading the Arrow files directly")
        ds = load_arrow_dir(dataset_dir)
    if isinstance(ds, DatasetDict):
        ds = ds["train"]
    labels = ds[label_column]
    lmap = label_map(labels)
    groups = list(ds[group_column]) if group_column else None
    return ds, [lmap[v] for v in labels], lmap, groups


def resolve_model_dir(args) -> str:
    if args.model_dir:
        return args.model_dir
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        "ctheodoris/Geneformer",
        revision=GENEFORMER_REVISION,
        allow_patterns=[f"{args.model_subdir}/*"],
    )
    return str(Path(root) / args.model_subdir)


def init_distributed(device_name: str) -> tuple[int, int]:
    """Join the XLA process group when launched by torchrun with WORLD_SIZE > 1."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return 0, 1
    if device_name not in ("xla", "auto"):
        raise SystemExit("data parallel is only wired up for the xla device")
    import torch.distributed as dist
    import torch_xla.distributed.xla_backend  # noqa: F401  registers the "xla" backend

    dist.init_process_group("xla", init_method="xla://")
    return dist.get_rank(), dist.get_world_size()


def pick_device(name: str):
    import torch

    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda"), "cuda"
    if name in ("xla", "auto"):
        try:
            import torch_xla.core.xla_model as xm

            return xm.xla_device(), "xla"
        except ImportError:
            if name == "xla":
                raise
    return torch.device("cpu"), "cpu"


def sync(kind: str) -> None:
    """Flush queued device work so timings are real."""
    if kind == "xla":
        try:
            import torch_xla

            torch_xla.sync()
        except (ImportError, AttributeError):
            import torch_xla.core.xla_model as xm

            xm.mark_step()
    elif kind == "cuda":
        import torch

        torch.cuda.synchronize()


def device_memory_gb(kind: str, device) -> float | None:
    try:
        if kind == "cuda":
            import torch

            return round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if kind == "xla":
            import torch_xla.core.xla_model as xm

            info = xm.get_memory_info(device)
            used = info.get("bytes_used")
            if used is None and "kb_total" in info:
                used = (info["kb_total"] - info["kb_free"]) * 1024
            return round(used / 2**30, 2) if used else None
    except (ImportError, AttributeError, KeyError, RuntimeError, TypeError):  # Neuron API unverified
        return None
    return None


def make_batch(ds, rows, label_ids, args, torch, device):
    ids, mask = zip(*(pad_row(ds[i]["input_ids"], args.max_length, args.pad_id) for i in rows))
    return (
        torch.tensor(ids, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.long, device=device),
        torch.tensor([label_ids[i] for i in rows], dtype=torch.long, device=device),
    )


def evaluate(model, ds, label_ids, indices, args, torch, device, kind) -> dict:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for rows, n_real in fixed_batches(indices, args.batch_size):
            x, m, y = make_batch(ds, rows, label_ids, args, torch, device)
            pred = model(input_ids=x, attention_mask=m).logits.argmax(-1)
            sync(kind)
            pred, y = pred.cpu()[:n_real], y.cpu()[:n_real]
            correct += int((pred == y).sum())
            total += n_real
    model.train()
    return {"accuracy": round(correct / total, 4) if total else None, "n": total}


def load_model(model_dir: str, num_labels: int, attn: str):
    """Load the classifier; ``attn`` is eager, sdpa, or default (let transformers choose)."""
    from transformers import BertForSequenceClassification

    kwargs = {} if attn == "default" else {"attn_implementation": attn}
    return BertForSequenceClassification.from_pretrained(model_dir, num_labels=num_labels, **kwargs)


def compare_logits(cpu, dev) -> dict:
    """Compare CPU and device logits for the same batch (both torch tensors on CPU)."""
    import torch

    finite = torch.isfinite(dev)
    both = finite & torch.isfinite(cpu)
    diff = (cpu - dev).abs()[both]
    return {
        "cpu_all_finite": bool(torch.isfinite(cpu).all()),
        "device_finite_fraction": round(float(finite.float().mean()), 4),
        "max_abs_diff": float(diff.max()) if diff.numel() else None,
        "cpu_first_row": [round(float(v), 4) for v in cpu[0].tolist()],
        "device_first_row": [float(v) for v in dev[0].tolist()],
    }


def first_nonfinite_module(model, inputs: dict) -> dict:
    """Run one forward and name the first submodule (in execution order) whose output holds NaN/inf.

    The hooks only record each output's non-finite fraction as a device tensor; nothing is
    read back until the forward ends, so on XLA the whole trace compiles as one graph instead
    of one graph per module.
    """
    import torch

    names: list[str] = []
    fractions: list = []
    handles = []

    def hook(name):
        def fn(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                names.append(name)
                fractions.append((~torch.isfinite(t)).float().mean())
        return fn

    for name, mod in model.named_modules():
        if name:
            handles.append(mod.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            model(**inputs)
    finally:
        for h in handles:
            h.remove()
    if not fractions:
        return {"module": None, "nonfinite_fraction": 0.0, "modules_checked": 0}
    values = torch.stack(fractions).cpu().tolist()  # one read-back for the whole trace
    for name, v in zip(names, values):
        if v > 0:
            return {"module": name, "nonfinite_fraction": round(v, 4), "modules_checked": len(values)}
    return {"module": None, "nonfinite_fraction": 0.0, "modules_checked": len(values)}


def debug_forward(model, ds, label_ids, indices, args, torch, device, kind) -> dict:
    """First valid batch: CPU vs device logits, input sanity, and the first NaN-producing module."""
    import copy

    rows = list(indices[: args.batch_size])
    x, m, _y = make_batch(ds, rows, label_ids, args, torch, torch.device("cpu"))
    out = {
        "input_ids_min": int(x.min()),
        "input_ids_max": int(x.max()),
        "mask_row_sums": [int(v) for v in m.sum(-1).tolist()],
        "vocab_size": int(model.config.vocab_size),
        "attn_implementation": str(getattr(model.config, "_attn_implementation", None)),
    }
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    with torch.no_grad():
        cpu_logits = cpu_model(input_ids=x, attention_mask=m).logits.float()
    model.eval()
    xd, md = x.to(device), m.to(device)
    with torch.no_grad():
        dev_logits = model(input_ids=xd, attention_mask=md).logits
    sync(kind)
    out["compare"] = compare_logits(cpu_logits, dev_logits.float().cpu())
    # Print the comparison now, so it survives even if the trace below is slow or fails.
    print("DEBUG_COMPARE " + json.dumps(out), flush=True)
    out["first_nonfinite_module"] = first_nonfinite_module(model, {"input_ids": xd, "attention_mask": md})
    sync(kind)
    model.train()
    return out


# --- runners ---------------------------------------------------------------------------------


def run_plain(args, ds, label_ids, splits, num_labels, model_dir) -> dict:
    import torch

    rank, world = init_distributed(args.device)
    device, kind = pick_device(args.device)
    model = load_model(model_dir, num_labels, args.attn)
    if args.dtype == "bf16":
        model = model.to(torch.bfloat16)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    result = {}
    if args.debug_forward:
        result["debug_forward"] = debug_forward(model, ds, label_ids, splits["valid"], args, torch, device, kind)
        print("DEBUG_FORWARD " + json.dumps(result["debug_forward"]), flush=True)
    result["baseline_valid"] = evaluate(model, ds, label_ids, splits["valid"], args, torch, device, kind)
    rng = random.Random(args.seed)  # same seed on every rank: same global order
    step_seconds: list[float] = []
    losses: list[float] = []
    t_train = time.perf_counter()
    done = False
    for _epoch in range(args.epochs):
        order = list(splits["train"])
        rng.shuffle(order)
        for rows in rank_batches(order, args.batch_size, rank, world):  # fixed shape: drops the tail
            t0 = time.perf_counter()
            x, m, y = make_batch(ds, rows, label_ids, args, torch, device)
            loss = model(input_ids=x, attention_mask=m, labels=y).loss
            loss.backward()
            if world > 1:
                import torch_xla.core.xla_model as xm

                xm.optimizer_step(opt)  # all-reduces (averages) gradients across ranks, then steps
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            sync(kind)
            losses.append(float(loss.detach().cpu()))  # also forces the step to finish
            step_seconds.append(time.perf_counter() - t0)
            if args.max_steps and len(step_seconds) >= args.max_steps:
                done = True
                break
        if done:
            break
    result["train_wall_s"] = round(time.perf_counter() - t_train, 2)
    result.update(summarize_steps(step_seconds, args.batch_size * world))
    result["world_size"] = world
    result["global_batch"] = args.batch_size * world
    result["samples_seen"] = len(step_seconds) * args.batch_size * world
    # Losses are rank 0's own shard (not averaged across ranks).
    result["loss_first"], result["loss_last"] = (losses[0], losses[-1]) if losses else (None, None)
    result["loss_every_10"] = [round(v, 4) for v in losses[::10]]
    result["final_valid"] = evaluate(model, ds, label_ids, splits["valid"], args, torch, device, kind)
    result["peak_memory_gb"] = device_memory_gb(kind, device)
    result["device"] = kind
    return result


def run_optimum(args, ds, label_ids, splits, num_labels, model_dir) -> dict:
    """Path A. Uses Optimum Neuron's trainer; API names unverified against the DLC's version."""
    import numpy as np
    from datasets import Dataset
    from optimum.neuron import NeuronTrainer, NeuronTrainingArguments
    from transformers import TrainerCallback

    def build(indices):
        rows = [pad_row(ds[i]["input_ids"], args.max_length, args.pad_id) for i in indices]
        return Dataset.from_dict(
            {
                "input_ids": [r[0] for r in rows],
                "attention_mask": [r[1] for r in rows],
                "labels": [label_ids[i] for i in indices],
            }
        )

    # Trainer batches must be full too: keep only whole batches of the valid split.
    valid_idx = splits["valid"][: len(splits["valid"]) // args.batch_size * args.batch_size]

    class StepClock(TrainerCallback):
        def __init__(self):
            self.stamps = [time.perf_counter()]

        def on_step_end(self, *_a, **_k):
            self.stamps.append(time.perf_counter())

    clock = StepClock()
    model = load_model(model_dir, num_labels, args.attn)
    targs = NeuronTrainingArguments(
        output_dir=str(Path(args.out_dir) / "trainer"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps or -1,
        learning_rate=args.learning_rate,
        bf16=args.dtype == "bf16",
        seed=args.seed,
        dataloader_drop_last=True,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
    )

    def accuracy(p):
        return {"accuracy": float((np.argmax(p.predictions, -1) == p.label_ids).mean())}

    trainer = NeuronTrainer(
        model=model,
        args=targs,
        train_dataset=build(splits["train"]),
        eval_dataset=build(valid_idx),
        compute_metrics=accuracy,
        callbacks=[clock],
    )
    result = {"baseline_valid": {"accuracy": trainer.evaluate().get("eval_accuracy"), "n": len(valid_idx)}}
    clock.stamps = [time.perf_counter()]
    t_train = time.perf_counter()
    trainer.train()
    result["train_wall_s"] = round(time.perf_counter() - t_train, 2)
    step_seconds = [b - a for a, b in zip(clock.stamps, clock.stamps[1:])]
    result.update(summarize_steps(step_seconds, args.batch_size))
    logs = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    result["loss_first"], result["loss_last"] = (logs[0], logs[-1]) if logs else (None, None)
    result["final_valid"] = {"accuracy": trainer.evaluate().get("eval_accuracy"), "n": len(valid_idx)}
    result["peak_memory_gb"] = None
    result["device"] = "xla"
    return result


# --- entry -----------------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runner", choices=["plain", "optimum"], default="plain")
    p.add_argument("--device", choices=["auto", "xla", "cuda", "cpu"], default="auto")
    p.add_argument("--dataset-dir", default=env("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--out-dir", default=env("SM_MODEL_DIR", "/opt/ml/model"))
    p.add_argument("--model-dir", default="", help="Local Geneformer model dir; default downloads the pinned revision.")
    p.add_argument("--model-subdir", default="Geneformer-V1-10M")
    p.add_argument("--model-version", default="V1", help="Geneformer version for tokenizing a loom (V1 or V2).")
    p.add_argument("--nproc", type=int, default=4, help="Tokenizer processes (loom input only).")
    p.add_argument("--label-column", default="cell_type")
    p.add_argument("--group-column", default=None, help="Keep each group (e.g. donor) in one split.")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--pad-id", type=int, default=DEFAULT_PAD_ID)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0, help="Stop after N steps (0 = run the epochs).")
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--attn", choices=["default", "eager", "sdpa"], default="default", help="Attention implementation.")
    p.add_argument(
        "--debug-forward",
        action="store_true",
        help="Before training, compare CPU and device logits on one batch and name the first module that emits NaN.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    kind, found = find_input(args.dataset_dir)
    dataset_path = tokenize_loom(found, args) if kind == "loom" else found
    ds, label_ids, lmap, groups = load_rows(str(dataset_path), args.label_column, args.group_column)
    splits = split_indices(len(label_ids), args.seed, groups=groups)
    model_dir = resolve_model_dir(args)
    runner = run_optimum if args.runner == "optimum" else run_plain
    import torch

    torch.manual_seed(args.seed)
    result = runner(args, ds, label_ids, splits, len(lmap), model_dir)
    result["config"] = {
        k: getattr(args, k)
        for k in ("runner", "device", "max_length", "batch_size", "epochs", "max_steps", "dtype", "attn", "seed", "model_subdir")
    }
    result["data"] = {"rows": len(label_ids), "classes": len(lmap), **{k: len(v) for k, v in splits.items()}}
    if int(os.environ.get("RANK", "0")) != 0:
        return result
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "spike_result.json").write_text(json.dumps(result, indent=2))
    print("SPIKE_RESULT " + json.dumps(result))
    return result


if __name__ == "__main__":
    main()
