# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Trainium feasibility spike for scGPT: fine-tune the cell-type classifier, report numbers.

Throwaway code for docs/SCGPT-TRAINIUM-SPIKE.md. It is not part of the shipped package and is
not run by CI on Neuron. It has run on CPU only; every Neuron call is unverified until the
spike runs.

It mirrors the GPU backend (``scfm_ft.backends.scgpt._train``) so results compare:

- input is the ``<name>_scgpt.npz`` the GPU backend's tokenize stage writes (gene ids, binned
  values, string labels, pad id), found anywhere under ``--dataset-dir``;
- the same folds for the same seed (``--num-crossval-splits`` 1 or 5), the same per-fold
  gene choice (the ``--max-seq-len`` highest-variance genes over that fold's training cells),
  the same model arguments, the same checkpoint rename and load rule, Adam, gradient clipping
  at 1.0, and a per-fold seed of ``seed + fold``. The batch order within an epoch is drawn
  differently (Python's ``random`` instead of a ``DataLoader``), so runs are comparable, not
  identical.

What differs, because Neuron needs it:

- standard attention only (no FlashAttention); ``--attn eager`` (the default) computes it with
  explicit softmax instead of PyTorch's SDPA call, which returned NaN on Neuron for Geneformer;
- fixed batch shapes: training drops each epoch's last partial optimizer step (the order is
  reshuffled every epoch), evaluation fills the last batch and ignores the filler rows;
- optional gradient accumulation (``--grad-accum``), so one optimizer step can cover more cells
  than fit in a NeuronCore's memory at once;
- fp32 or bf16 (``--dtype``) instead of fp16 with a gradient scaler;
- optional data parallel over NeuronCores when launched by ``torchrun`` (``WORLD_SIZE > 1``):
  each rank trains on its own share of each global batch and gradients are averaged.

The weights channel (``--weights-dir``) must hold a ``SHA256SUMS`` that lists every file, and
``--weights-manifest-sha256`` can pin it; the check is the repository's own
``scfm_ft.integrity.verify_channel``, shipped in the job archive as ``scfm_integrity.py``.

Writes ``spike_result.json`` under ``--out-dir`` (rank 0) and prints it after ``SPIKE_RESULT``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import statistics
import time
from pathlib import Path

import spike_train as st  # shared device, batching, timing and NaN-trace helpers

SPECIAL_TOKENS = ("<pad>", "<cls>", "<eoc>")  # the same specials the GPU backend appends
PAD_TOKEN = "<pad>"  # nosec B105 - tokenizer padding token, not a credential


# --- pure helpers (unit tested) --------------------------------------------------------------


class GeneVocab:
    """The part of scGPT's torchtext-based ``GeneVocab`` the model needs.

    ``TransformerModel`` only reads ``vocab[pad_token]``; ``len()`` sizes the embedding table.
    Tokens missing from ``vocab.json`` are appended in order, as ``GeneVocab.append_token``
    does, so indices match the GPU backend.
    """

    def __init__(self, stoi: dict[str, int]):
        self._stoi = dict(stoi)
        self._default: int | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> GeneVocab:
        vocab = cls({str(k): int(v) for k, v in json.loads(Path(path).read_text()).items()})
        for tok in SPECIAL_TOKENS:
            if tok not in vocab:
                vocab.append_token(tok)
        return vocab

    def append_token(self, token: str) -> None:
        if token not in self._stoi:
            self._stoi[token] = max(self._stoi.values(), default=-1) + 1

    def set_default_index(self, index: int) -> None:
        self._default = index

    def __contains__(self, token) -> bool:
        return token in self._stoi

    def __getitem__(self, token) -> int:
        if token in self._stoi:
            return self._stoi[token]
        if self._default is None:
            raise KeyError(token)
        return self._default

    def __len__(self) -> int:
        return max(self._stoi.values(), default=-1) + 1


def fold_indices(y, num_crossval_splits: int, split_sizes: dict, seed: int):
    """Same folds as ``scfm_ft.backends.scgpt._train._fold_indices`` (no donor groups)."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, train_test_split

    idx = np.arange(len(y))
    if num_crossval_splits == 1:
        test_frac = split_sizes.get("test", 0.0)
        valid_frac = split_sizes.get("valid", 0.0)
        if test_frac > 0:
            rest, test = train_test_split(idx, test_size=test_frac, random_state=seed, stratify=y)
        else:
            rest, test = idx, np.array([], dtype=int)
        if valid_frac > 0:
            rel = valid_frac / (1.0 - test_frac) if test_frac < 1.0 else 0.0
            train, _valid = train_test_split(rest, test_size=rel, random_state=seed, stratify=y[rest])
        else:
            train = rest
        return [(train, test)]
    if num_crossval_splits == 5:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in skf.split(idx, y)]
    raise ValueError("--num-crossval-splits must be 1 or 5")


def select_genes(values, gene_ids, train_idx, max_seq_len: int):
    """The fold's ``max_seq_len`` highest-variance genes over its training cells, in gene order."""
    import numpy as np

    if max_seq_len <= 0 or values.shape[1] <= max_seq_len:
        return values, gene_ids
    keep = np.sort(np.argsort(values[train_idx].var(axis=0))[::-1][:max_seq_len])
    return values[:, keep], gene_ids[keep]


def load_pretrained(model, state: dict) -> dict:
    """Load a FlashAttention-era scGPT checkpoint into the standard-attention model.

    Same rule as ``scfm_ft.backends.scgpt._train._load_pretrained_weights(use_fast=False)``:
    rename ``Wqkv.`` to ``in_proj_``, load tensors whose name and shape match, and fail if any
    ``transformer_encoder`` parameter is left at its initial value.
    """
    state = {k.replace("Wqkv.", "in_proj_"): v for k, v in state.items()}
    model_state = model.state_dict()
    matched = {k: v for k, v in state.items() if k in model_state and v.shape == model_state[k].shape}
    model.load_state_dict(matched, strict=False)
    missing = sorted(k for k in model_state if k not in matched)
    encoder_missing = [k for k in missing if k.startswith("transformer_encoder.")]
    if encoder_missing:
        raise RuntimeError(
            f"{len(encoder_missing)} pretrained transformer_encoder parameters did not load "
            f"(e.g. {', '.join(encoder_missing[:6])})."
        )
    unused = sorted(k for k in state if k not in matched)
    print(f"[scgpt] loaded {len(matched)}/{len(model_state)} pretrained tensors; "
          f"{len(missing)} left at init; {len(unused)} checkpoint tensors unused.", flush=True)
    return {"loaded": len(matched), "total": len(model_state), "left_at_init": missing, "unused": unused}


def use_eager_attention(model) -> int:
    """Make every encoder layer compute attention with explicit softmax, not SDPA.

    ``nn.TransformerEncoderLayer`` calls ``self_attn(..., need_weights=False)``, which routes to
    ``scaled_dot_product_attention``; with ``need_weights=True`` PyTorch computes the softmax
    explicitly instead. Returns the number of layers changed.

    The change swaps each attention module's class rather than wrapping its bound method, so a
    ``copy.deepcopy`` of the model (the CPU reference in ``--debug-forward``) calls its own
    weights and training mode, not the original module's.
    """
    n = 0
    for layer in getattr(model.transformer_encoder, "layers", []):
        attn = layer.self_attn
        if getattr(type(attn), "_spike_eager", False):
            continue
        attn.__class__ = _eager_class(type(attn))
        n += 1
    return n


_EAGER_CLASSES: dict[type, type] = {}


def _eager_class(base: type) -> type:
    """A subclass of ``base`` (``nn.MultiheadAttention``) that always asks for the weights."""
    if getattr(base, "_spike_eager", False):
        return base
    if base not in _EAGER_CLASSES:

        def forward(self, *a, **k):
            k["need_weights"] = True
            k["average_attn_weights"] = True
            return base.forward(self, *a, **k)

        _EAGER_CLASSES[base] = type(f"Eager{base.__name__}", (base,), {"forward": forward, "_spike_eager": True})
    return _EAGER_CLASSES[base]


def disable_fast_paths(model, torch) -> None:
    """Keep the encoder on its plain path: no nested tensors, no fused inference kernel."""
    enc = model.transformer_encoder
    for attr in ("enable_nested_tensor", "use_nested_tensor"):
        if hasattr(enc, attr):
            setattr(enc, attr, False)
    mha = getattr(torch.backends, "mha", None)
    if mha is not None and hasattr(mha, "set_fastpath_enabled"):
        mha.set_fastpath_enabled(False)


def find_npz(dataset_dir: str) -> Path:
    found = sorted(Path(dataset_dir).rglob("*_scgpt.npz"))
    if not found:
        raise FileNotFoundError(f"No *_scgpt.npz under {dataset_dir}")
    return found[0]


def mean_std(xs: list[float]) -> dict:
    if not xs:
        return {"mean": None, "std": None}
    return {"mean": round(statistics.fmean(xs), 4), "std": round(statistics.pstdev(xs), 4) if len(xs) > 1 else 0.0}


# --- model and training ----------------------------------------------------------------------


def seed_everything(seed: int, torch) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def build_model(ckpt_dir: Path, vocab: GeneVocab, n_classes: int, pad_value: int, args, torch):
    from scgpt_vendor.model import TransformerModel

    margs = json.loads((ckpt_dir / "args.json").read_text())
    model = TransformerModel(
        ntoken=len(vocab),
        d_model=margs.get("embsize", 512),
        nhead=margs.get("nheads", 8),
        d_hid=margs.get("d_hid", 512),
        nlayers=margs.get("nlayers", 12),
        nlayers_cls=3,
        n_cls=n_classes,
        vocab=vocab,
        dropout=0.2,
        pad_token=PAD_TOKEN,
        pad_value=pad_value,
        do_mvc=False,
        do_dab=False,
        use_batch_labels=False,
        input_emb_style="continuous",
        n_input_bins=args.n_input_bins,
        use_fast_transformer=False,
    )
    state = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
    summary = load_pretrained(model, state)
    disable_fast_paths(model, torch)
    if args.attn == "eager":
        use_eager_attention(model)
    return model, summary


def forward_logits(model, gids, vals, pad_id: int):
    return model(gids, vals, src_key_padding_mask=gids.eq(pad_id), CLS=True)["cls_output"]


def autocast(torch, kind: str, dtype: str):
    import contextlib

    if dtype != "bf16":
        return contextlib.nullcontext()
    return torch.autocast(device_type=kind, dtype=torch.bfloat16)


def evaluate(model, fold_values, gene_ids_t, y, indices, args, torch, device, kind, pad_id: int) -> dict:
    """Accuracy and macro-F1 on ``indices``; the last batch is filled to a fixed shape."""
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    if len(indices) == 0:
        return {"accuracy": None, "macro_f1": None, "n": 0}
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for rows, n_real in st.fixed_batches(list(indices), args.batch_size):
            vals = torch.as_tensor(fold_values[rows], dtype=torch.float32, device=device)
            gids = gene_ids_t.unsqueeze(0).expand(len(rows), -1).to(device)
            with autocast(torch, kind, args.dtype):
                logits = forward_logits(model, gids, vals, pad_id)
            st.sync(kind)
            preds.append(logits.argmax(-1).cpu().numpy()[:n_real])
            trues.append(y[rows][:n_real])
    model.train()
    p, t = np.concatenate(preds), np.concatenate(trues)
    return {
        "accuracy": round(float(accuracy_score(t, p)), 4),
        "macro_f1": round(float(f1_score(t, p, average="macro")), 4),
        "n": len(t),
    }


def debug_first_batch(model, fold_values, gene_ids_t, indices, args, torch, device, kind, pad_id) -> dict:
    """CPU against device logits for one batch, and the first module that outputs NaN/inf."""
    rows = list(indices[: args.batch_size])
    vals = torch.as_tensor(fold_values[rows], dtype=torch.float32)
    gids = gene_ids_t.unsqueeze(0).expand(len(rows), -1)
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    with torch.no_grad():
        cpu_logits = forward_logits(cpu_model, gids, vals, pad_id).float()
    model.eval()
    dv, dg = vals.to(device), gids.to(device)
    with torch.no_grad():
        dev_logits = forward_logits(model, dg, dv, pad_id)
    st.sync(kind)
    out = {
        "values_min": float(vals.min()),
        "values_max": float(vals.max()),
        "gene_ids_max": int(gids.max()),
        "compare": st.compare_logits(cpu_logits, dev_logits.float().cpu()),
    }
    print("DEBUG_COMPARE " + json.dumps(out), flush=True)
    out["first_nonfinite_module"] = st.first_nonfinite_module(
        model, {"src": dg, "values": dv, "src_key_padding_mask": dg.eq(pad_id), "CLS": True}
    )
    st.sync(kind)
    model.train()
    return out


def optimizer_step(model, optimizer, criterion, batches, pad_id: int, args, torch, kind: str, world: int) -> float:
    """One optimizer step over ``batches`` (micro-batches); returns their mean loss.

    Each micro-batch's loss is divided by the number of micro-batches, so the summed gradient
    equals the gradient of one batch made of all of them. On XLA the device is synced after each
    backward, so each micro-batch is its own compiled graph and peak memory follows the
    micro-batch size, not the optimizer batch.
    """
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    n = len(batches)
    for gids, vals, ys in batches:
        with autocast(torch, kind, args.dtype):
            loss = criterion(forward_logits(model, gids, vals, pad_id).float(), ys)
        (loss / n).backward()
        if n > 1:
            st.sync(kind)
        total += float(loss.detach().cpu())
    if world > 1:
        import torch_xla.core.xla_model as xm

        xm.reduce_gradients(optimizer)  # average gradients across ranks
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    st.sync(kind)
    return total / n


def run(args) -> dict:
    import numpy as np
    import torch
    from torch import nn

    rank, world = st.init_distributed(args.device)
    device, kind = st.pick_device(args.device)

    weights_dir = Path(args.weights_dir)
    try:
        import scfm_integrity  # shipped in the job archive
    except ImportError:  # a development checkout: the same module from the package
        from scfm_ft import integrity as scfm_integrity

    scfm_integrity.verify_channel(weights_dir, require=True, manifest_sha256=args.weights_manifest_sha256 or None)
    ckpt_dir = weights_dir / args.preset_dir
    vocab = GeneVocab.from_file(ckpt_dir / "vocab.json")
    vocab.set_default_index(vocab[PAD_TOKEN])

    npz = find_npz(args.dataset_dir)
    data = np.load(npz, allow_pickle=False)
    gene_ids, values = data["gene_ids"], data["values"]
    labels, pad_id = data["labels"], int(data["pad_token_id"])
    classes = sorted(set(labels.tolist()))
    y = np.array([classes.index(c) for c in labels], dtype=np.int64)

    folds = fold_indices(y, args.num_crossval_splits, parse_split_sizes(args.split_sizes), args.seed)
    result: dict = {
        "folds": [],
        "world_size": world,
        "grad_accum": args.grad_accum,
        "global_batch": args.batch_size * world * args.grad_accum,
    }
    step_seconds: list[float] = []
    t_all = time.perf_counter()
    for k, (train_idx, test_idx) in enumerate(folds):
        seed_everything(args.seed + k, torch)
        model, load_summary = build_model(ckpt_dir, vocab, len(classes), pad_id, args, torch)
        model.to(device).train()
        fold_values, fold_genes = select_genes(values, gene_ids, train_idx, args.max_seq_len)
        gene_ids_t = torch.as_tensor(fold_genes, dtype=torch.long)
        fold = {"fold": k + 1, "train": len(train_idx), "test": len(test_idx), "genes": len(fold_genes)}
        if k == 0:
            result["load"] = {kk: v for kk, v in load_summary.items() if kk != "left_at_init"}
            result["load"]["left_at_init_prefixes"] = sorted({n.split(".")[0] for n in load_summary["left_at_init"]})
            if args.debug_forward:
                result["debug_forward"] = debug_first_batch(
                    model, fold_values, gene_ids_t, test_idx if len(test_idx) else train_idx,
                    args, torch, device, kind, pad_id,
                )
                print("DEBUG_FORWARD " + json.dumps(result["debug_forward"]), flush=True)
            fold["untrained"] = evaluate(model, fold_values, gene_ids_t, y, test_idx, args, torch, device, kind, pad_id)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
        criterion = nn.CrossEntropyLoss()
        rng = random.Random(args.seed + k)  # the same global order on every rank
        losses: list[float] = []
        done = False
        accum = args.grad_accum
        group = args.batch_size * world * accum  # cells per optimizer step
        for _epoch in range(args.epochs):
            order = list(train_idx)
            rng.shuffle(order)
            order = order[: len(order) // group * group]  # whole optimizer steps only: fixed shapes
            micro = list(st.rank_batches(order, args.batch_size, rank, world))
            for start in range(0, len(micro), accum):
                t0 = time.perf_counter()
                batches = []
                for rows in micro[start : start + accum]:
                    vals = torch.as_tensor(fold_values[rows], dtype=torch.float32, device=device)
                    ys = torch.as_tensor(y[rows], dtype=torch.long, device=device)
                    gids = gene_ids_t.unsqueeze(0).expand(len(rows), -1).to(device)
                    batches.append((gids, vals, ys))
                losses.append(optimizer_step(model, optimizer, criterion, batches, pad_id, args, torch, kind, world))
                step_seconds.append(time.perf_counter() - t0)
                if args.max_steps and len(losses) >= args.max_steps:
                    done = True
                    break
            if done:
                break
        fold["steps"] = len(losses)
        fold["loss_first"], fold["loss_last"] = (losses[0], losses[-1]) if losses else (None, None)
        fold["trained"] = evaluate(model, fold_values, gene_ids_t, y, test_idx, args, torch, device, kind, pad_id)
        print(f"[scgpt] fold {k + 1}/{len(folds)}: {json.dumps(fold)}", flush=True)
        result["folds"].append(fold)
        del model, optimizer
    result["wall_s"] = round(time.perf_counter() - t_all, 2)
    result.update(st.summarize_steps(step_seconds, args.batch_size * world * args.grad_accum))
    acc = [f["trained"]["accuracy"] for f in result["folds"] if f["trained"]["accuracy"] is not None]
    f1 = [f["trained"]["macro_f1"] for f in result["folds"] if f["trained"]["macro_f1"] is not None]
    result["accuracy"], result["macro_f1"] = mean_std(acc), mean_std(f1)
    result["peak_memory_gb"] = st.device_memory_gb(kind, device)
    result["device"] = kind
    result["data"] = {"cells": len(y), "classes": len(classes), "genes_in_input": len(gene_ids), "npz": npz.name}
    return result


def parse_split_sizes(text: str) -> dict:
    parts = [float(x) for x in str(text).split(",")]
    if len(parts) != 3 or abs(sum(parts) - 1.0) > 1e-6:
        raise ValueError(f"--split-sizes must be three numbers summing to 1, got {text!r}")
    return dict(zip(("train", "valid", "test"), parts))


# --- entry -----------------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", choices=["auto", "xla", "cuda", "cpu"], default="auto")
    p.add_argument("--dataset-dir", default=env("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--weights-dir", default=env("SM_CHANNEL_WEIGHTS", "/opt/ml/input/data/weights"))
    p.add_argument("--weights-manifest-sha256", default="", help="Expected sha256 of the weights SHA256SUMS.")
    p.add_argument("--preset-dir", default="scGPT_human", help="Checkpoint directory inside the weights channel.")
    p.add_argument("--out-dir", default=env("SM_MODEL_DIR", "/opt/ml/model"))
    p.add_argument("--num-crossval-splits", type=int, choices=[1, 5], default=1)
    p.add_argument("--split-sizes", default="0.8,0.1,0.1")
    p.add_argument("--max-seq-len", type=int, default=1200)
    p.add_argument("--n-input-bins", type=int, default=51)
    p.add_argument("--batch-size", type=int, default=6, help="Cells per device per micro-batch.")
    p.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Micro-batches per optimizer step; global batch is batch size x cores x this.",
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=0, help="Stop each fold after N steps (0 = run the epochs).")
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--attn", choices=["eager", "sdpa"], default="eager")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--debug-forward", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    result = run(args)
    result["config"] = {
        k: getattr(args, k)
        for k in ("device", "num_crossval_splits", "max_seq_len", "batch_size", "grad_accum", "epochs", "max_steps",
                  "learning_rate", "dtype", "attn", "seed", "preset_dir")
    }
    if int(os.environ.get("RANK", "0")) != 0:
        return result
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "spike_result.json").write_text(json.dumps(result, indent=2))
    print("SPIKE_RESULT " + json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
