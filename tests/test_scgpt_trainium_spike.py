# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""CPU tests for the scGPT Trainium spike (spikes/trainium/spike_scgpt.py and scgpt_vendor/).

They check that the vendored scGPT files are the unchanged wheel files, that the spike uses the
same folds and checkpoint-loading rule as the GPU backend, that eager attention gives the same
answer as PyTorch's default, and that the packaged archive runs end to end on a tiny random
scGPT-shaped checkpoint. Nothing here touches Neuron, CUDA or AWS.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess  # nosec B404 - runs the packaged spike script with the test interpreter
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parents[1]
SPIKE = ROOT / "spikes" / "trainium"
if str(SPIKE) not in sys.path:
    sys.path.insert(0, str(SPIKE))

import launch_spike as launch
import spike_scgpt as sg
from scgpt_vendor.model import TransformerModel

from scfm_ft.backends.scgpt import _train as gpu
from scfm_ft.integrity import IntegrityError, write_sha256sums

SMALL = {"embsize": 16, "nheads": 2, "d_hid": 32, "nlayers": 2}
DIGEST = "123456789012.dkr.ecr.us-east-1.amazonaws.com/pytorch-training-neuronx@sha256:" + "a" * 64


def _model(vocab, n_cls=3, **kw):
    return TransformerModel(
        ntoken=len(vocab), d_model=SMALL["embsize"], nhead=SMALL["nheads"], d_hid=SMALL["d_hid"],
        nlayers=SMALL["nlayers"], nlayers_cls=3, n_cls=n_cls, vocab=vocab, dropout=0.2,
        pad_token="<pad>", pad_value=vocab["<pad>"], do_mvc=False, do_dab=False,
        use_batch_labels=False, input_emb_style="continuous", n_input_bins=51,
        use_fast_transformer=False, **kw,
    )


def _fixture(tmp_path: Path, n_genes=12, n_cells=60, seed=0):
    """A weights channel with a tiny scGPT-shaped checkpoint, and a tokenized .npz."""
    rng = np.random.default_rng(seed)
    weights = tmp_path / "weights"
    ckpt = weights / "scGPT_human"
    ckpt.mkdir(parents=True)
    genes = [f"G{i}" for i in range(n_genes)]
    stoi = {g: i for i, g in enumerate(genes)}
    stoi["<pad>"] = n_genes
    (ckpt / "vocab.json").write_text(json.dumps(stoi))
    (ckpt / "args.json").write_text(json.dumps(SMALL))
    vocab = sg.GeneVocab.from_file(ckpt / "vocab.json")
    torch.manual_seed(seed)
    state = _model(vocab).state_dict()
    # Like a published checkpoint: FlashAttention tensor names and no classifier head.
    state = {k.replace("in_proj_", "Wqkv."): v for k, v in state.items() if not k.startswith("cls_decoder")}
    torch.save(state, ckpt / "model.pt")
    write_sha256sums(weights)
    data = tmp_path / "train" / "tokenized"
    data.mkdir(parents=True)
    labels = np.array([("B", "T", "NK")[i % 3] for i in range(n_cells)])
    values = rng.integers(0, 51, size=(n_cells, n_genes)).astype(np.int64)
    np.savez(
        data / "demo_scgpt.npz",
        gene_ids=np.arange(n_genes, dtype=np.int64),
        values=values,
        labels=labels.astype(str),
        pad_token_id=np.int64(n_genes),
    )
    return weights, tmp_path / "train", vocab, state


def _args(tmp_path, weights, train, *extra):
    return [
        "--device", "cpu", "--dataset-dir", str(train), "--weights-dir", str(weights),
        "--out-dir", str(tmp_path / "out"), "--max-seq-len", "8", "--batch-size", "4",
        "--epochs", "1", *extra,
    ]


# --- vendored code --------------------------------------------------------------------------


def test_vendored_files_are_the_unchanged_wheel_files():
    source = json.loads((SPIKE / "scgpt_vendor" / "SOURCE.json").read_text())
    assert source["version"] == "0.2.1"
    assert source["wheel_sha256"] == "a0b819c60c39bc96b35c529f527afaf538b4c7eb350fe7593bd09760c6d5cc57"
    for name, digest in source["files"].items():
        data = (SPIKE / "scgpt_vendor" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, name
    assert set(source["files"]) | {"__init__.py", "SOURCE.json"} == set(launch._VENDOR)


def test_vendored_model_imports_nothing_from_scgpt():
    for name in ("model.py", "dsbn.py", "grad_reverse.py"):
        text = (SPIKE / "scgpt_vendor" / name).read_text()
        assert "import scgpt" not in text and "from scgpt" not in text, name


# --- parity with the GPU backend -------------------------------------------------------------


def test_vocab_shim_appends_specials_in_order(tmp_path):
    f = tmp_path / "vocab.json"
    f.write_text(json.dumps({"A": 0, "B": 1, "<pad>": 2}))
    v = sg.GeneVocab.from_file(f)
    assert (v["<pad>"], v["<cls>"], v["<eoc>"], len(v)) == (2, 3, 4, 5)
    with pytest.raises(KeyError):
        v["missing"]
    v.set_default_index(v["<pad>"])
    assert v["missing"] == 2 and "A" in v and "missing" not in v


@pytest.mark.parametrize("n_splits", [1, 5])
def test_folds_match_the_gpu_backend(n_splits):
    y = np.array([i % 4 for i in range(103)])
    sizes = {"train": 0.8, "valid": 0.1, "test": 0.1}
    ours = sg.fold_indices(y, n_splits, sizes, seed=42)
    theirs = gpu._fold_indices(y, n_splits, sizes, 42)
    assert len(ours) == len(theirs) == n_splits
    for (a_tr, a_te), (b_tr, b_te) in zip(ours, theirs):
        assert np.array_equal(a_tr, b_tr) and np.array_equal(a_te, b_te)


def test_gene_selection_keeps_the_highest_variance_training_genes_in_order():
    values = np.array([[0, 5, 1, 9], [0, 0, 1, 0], [0, 5, 1, 9]], dtype=float)
    gene_ids = np.array([10, 11, 12, 13])
    v, g = sg.select_genes(values, gene_ids, np.array([0, 1]), max_seq_len=2)
    assert g.tolist() == [11, 13] and v.shape == (3, 2)
    assert sg.select_genes(values, gene_ids, np.array([0, 1]), max_seq_len=0)[1].tolist() == gene_ids.tolist()


def test_checkpoint_loading_matches_the_gpu_backend(tmp_path):
    _weights, _train_dir, vocab, state = _fixture(tmp_path)
    torch.manual_seed(1)
    ours = _model(vocab)
    torch.manual_seed(2)
    theirs = _model(vocab)
    a = sg.load_pretrained(ours, dict(state))
    b = gpu._load_pretrained_weights(theirs, dict(state), use_fast=False)
    assert a["loaded"] == b["loaded"] and a["left_at_init"] == b["missing"]
    assert {k.split(".")[0] for k in a["left_at_init"]} == {"cls_decoder"}
    for (k, x), (_, z) in zip(ours.state_dict().items(), theirs.state_dict().items()):
        if not k.startswith("cls_decoder"):
            assert torch.equal(x, z), k


def test_checkpoint_without_encoder_weights_is_refused(tmp_path):
    _w, _t, vocab, state = _fixture(tmp_path)
    broken = {k: v for k, v in state.items() if "Wqkv" not in k}
    with pytest.raises(RuntimeError, match="transformer_encoder"):
        sg.load_pretrained(_model(vocab), broken)


def test_eager_attention_gives_the_same_logits(tmp_path):
    _w, _t, vocab, state = _fixture(tmp_path)
    plain = _model(vocab)
    sg.load_pretrained(plain, dict(state))
    eager = _model(vocab)
    eager.load_state_dict(plain.state_dict())
    sg.disable_fast_paths(plain, torch)
    sg.disable_fast_paths(eager, torch)
    assert sg.use_eager_attention(eager) == SMALL["nlayers"]
    assert sg.use_eager_attention(eager) == 0  # idempotent
    import copy

    eager.eval()
    clone = copy.deepcopy(eager)  # the --debug-forward CPU reference is a deepcopy
    clone.train()  # changing the copy's mode must not change the original's
    assert not eager.transformer_encoder.layers[0].self_attn.training
    assert type(clone.transformer_encoder.layers[0].self_attn).__name__.startswith("Eager")
    gids = torch.arange(12).unsqueeze(0).expand(5, -1)
    vals = torch.rand(5, 12) * 50
    plain.eval()
    eager.eval()
    with torch.no_grad():
        a = sg.forward_logits(plain, gids, vals, 12)
        b = sg.forward_logits(eager, gids, vals, 12)
    assert torch.allclose(a, b, atol=1e-5)


def test_gradient_accumulation_gives_the_same_update_as_one_batch(tmp_path):
    from types import SimpleNamespace

    _w, _t, vocab, state = _fixture(tmp_path)
    args = SimpleNamespace(dtype="fp32")
    torch.manual_seed(3)
    gids = torch.arange(12).unsqueeze(0).expand(6, -1)
    vals = torch.rand(6, 12) * 50
    ys = torch.tensor([0, 1, 2, 0, 1, 2])
    updated = []
    for split in ([slice(0, 6)], [slice(0, 3), slice(3, 6)]):
        model = _model(vocab)
        sg.load_pretrained(model, dict(state))
        torch.manual_seed(4)
        model.cls_decoder.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
        model.eval()  # no dropout, so both runs see the same forward
        # Plain SGD: the update is the (clipped) gradient itself. Adam's first step is about
        # lr * sign(gradient), which turns rounding noise in near-zero gradients into full steps.
        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        batches = [(gids[s], vals[s], ys[s]) for s in split]
        loss = sg.optimizer_step(model, opt, torch.nn.CrossEntropyLoss(), batches, 12, args, torch, "cpu", 1)
        assert math.isfinite(loss)
        updated.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    for k in updated[0]:
        assert torch.allclose(updated[0][k], updated[1][k], atol=1e-5), k


# --- the script end to end on CPU -----------------------------------------------------------


def test_single_split_end_to_end(tmp_path):
    weights, train_dir, _v, _s = _fixture(tmp_path)
    r = sg.main(_args(tmp_path, weights, train_dir, "--debug-forward"))
    assert len(r["folds"]) == 1
    fold = r["folds"][0]
    assert fold["genes"] == 8 and fold["train"] + fold["test"] < 60  # the valid slice is unused
    assert fold["untrained"]["n"] == fold["test"] == fold["trained"]["n"]
    assert math.isfinite(fold["loss_first"]) and math.isfinite(fold["loss_last"])
    assert fold["steps"] == fold["train"] // 4  # the last partial batch is dropped
    assert r["load"]["left_at_init_prefixes"] == ["cls_decoder"]
    assert r["debug_forward"]["compare"]["max_abs_diff"] == 0.0
    assert r["debug_forward"]["first_nonfinite_module"]["module"] is None
    assert json.loads((tmp_path / "out" / "spike_result.json").read_text())["accuracy"]["mean"] is not None


def test_grad_accum_counts_optimizer_steps(tmp_path):
    weights, train_dir, _v, _s = _fixture(tmp_path)
    r = sg.main(_args(tmp_path, weights, train_dir, "--batch-size", "2", "--grad-accum", "2"))
    fold = r["folds"][0]
    assert r["grad_accum"] == 2 and r["global_batch"] == 4
    assert fold["steps"] == fold["train"] // 4  # one step per 4 cells; the partial step is dropped


def test_five_fold_covers_every_cell_once(tmp_path):
    weights, train_dir, _v, _s = _fixture(tmp_path)
    r = sg.main(_args(tmp_path, weights, train_dir, "--num-crossval-splits", "5", "--max-steps", "2", "--dtype", "bf16"))
    assert [f["fold"] for f in r["folds"]] == [1, 2, 3, 4, 5]
    assert sum(f["test"] for f in r["folds"]) == 60
    assert all(f["steps"] == 2 for f in r["folds"])
    assert r["accuracy"]["std"] is not None


def test_tampered_or_unpinned_weights_are_refused(tmp_path):
    weights, train_dir, _v, _s = _fixture(tmp_path)
    with pytest.raises(IntegrityError):
        sg.main(_args(tmp_path, weights, train_dir, "--weights-manifest-sha256", "0" * 64))
    (weights / "scGPT_human" / "model.pt").write_bytes(b"not the checkpoint")
    with pytest.raises(IntegrityError):
        sg.main(_args(tmp_path, weights, train_dir))
    (weights / "SHA256SUMS").unlink()
    with pytest.raises(IntegrityError, match="required but missing"):
        sg.main(_args(tmp_path, weights, train_dir))


def test_the_packaged_archive_runs_on_its_own(tmp_path):
    weights, train_dir, _v, _s = _fixture(tmp_path)
    out = tmp_path / "spike-scgpt.tar.gz"
    launch.package("scgpt", str(out))
    run_dir = tmp_path / "s"
    with tarfile.open(out) as tar:
        tar.extractall(run_dir, filter="data")
    proc = subprocess.run(  # nosec B603 - the extracted spike script, test interpreter
        [sys.executable, str(run_dir / "spike_scgpt.py"), *_args(tmp_path, weights, train_dir, "--max-steps", "2")],
        cwd=run_dir, capture_output=True, text=True, check=False,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "SPIKE_RESULT " in proc.stdout and "[integrity]" in proc.stdout


# --- launcher --------------------------------------------------------------------------------


def _run_args(**over):
    base = [
        "run", "--path", "scgpt", "--job-name", "scgpt-trn-01", "--role", "arn:aws:iam::123456789012:role/R",
        "--image-uri", DIGEST, "--source-s3", "s3://bucket/train/spike/spike-scgpt.tar.gz",
        "--data-s3", "s3://bucket/train/spike/scgpt/", "--output-s3", "s3://bucket/out/",
        "--weights-s3", "s3://weights/", "--cores", "2", "--batch-size", "6", "--epochs", "10",
        "--max-steps", "0",
    ]
    for k, v in over.items():
        base += [f"--{k.replace('_', '-')}", str(v)]
    return launch.parse_args(base)


def test_scgpt_request_adds_the_weights_channel_and_runs_the_scgpt_script():
    req = launch.build_request(
        _run_args(dtype="bf16", num_crossval_splits=5, weights_manifest_sha256="b" * 64, grad_accum=2)
    )
    pairs0 = req["AlgorithmSpecification"]["ContainerArguments"]
    assert dict(zip(pairs0[::2], pairs0[1::2]))["--grad-accum"] == "2"
    spec = req["AlgorithmSpecification"]
    assert "torchrun --nproc_per_node=2 /tmp/s/spike_scgpt.py" in spec["ContainerEntrypoint"][2]
    assert all(len(x) <= 256 for x in spec["ContainerEntrypoint"])
    args = spec["ContainerArguments"]
    pairs = dict(zip(args[::2], args[1::2]))
    assert pairs["--device"] == "xla" and pairs["--num-crossval-splits"] == "5" and pairs["--dtype"] == "bf16"
    assert pairs["--weights-manifest-sha256"] == "b" * 64 and "--runner" not in pairs
    channels = {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in req["InputDataConfig"]}
    assert channels["weights"] == "s3://weights/"
    assert set(channels) == {"train", "code", "weights"}


def test_runtime_defaults_to_one_hour_and_allows_two():
    assert launch.build_request(_run_args())["StoppingCondition"]["MaxRuntimeInSeconds"] == 3600
    assert launch.build_request(_run_args(max_runtime=7200))["StoppingCondition"]["MaxRuntimeInSeconds"] == 7200
    with pytest.raises(SystemExit):
        launch.build_request(_run_args(max_runtime=7201))


def test_scgpt_launch_guards():
    with pytest.raises(SystemExit):
        launch.build_request(_run_args(instance_type="ml.g4dn.xlarge", cores=1))
    a = _run_args()
    a.weights_s3 = None
    with pytest.raises(SystemExit):
        launch.build_request(a)
    b = launch.parse_args([
        "run", "--path", "b", "--job-name", "j", "--role", "r", "--image-uri", DIGEST,
        "--source-s3", "s3://b/s", "--data-s3", "s3://b/d", "--output-s3", "s3://b/o",
        "--weights-s3", "s3://w/",
    ])
    with pytest.raises(SystemExit):
        launch.build_request(b)


def test_scgpt_archive_contents_and_reproducibility(tmp_path):
    h1 = launch.package("scgpt", str(tmp_path / "a.tar.gz"))
    h2 = launch.package("scgpt", str(tmp_path / "b.tar.gz"))
    assert h1 == h2
    with tarfile.open(tmp_path / "a.tar.gz") as tar:
        names = set(tar.getnames())
        integrity = tar.extractfile("scfm_integrity.py").read()
    assert {"spike_scgpt.py", "spike_train.py", "requirements.txt", "scfm_integrity.py"} <= names
    assert {f"scgpt_vendor/{f}" for f in launch._VENDOR} <= names
    assert integrity == (ROOT / "src" / "scfm_ft" / "integrity.py").read_bytes()
