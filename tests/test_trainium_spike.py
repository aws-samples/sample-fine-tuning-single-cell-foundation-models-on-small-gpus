# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Pure-logic tests for the throwaway Trainium spike scripts (spikes/trainium/).

These check the split, padding, timing summary, job request guards and archive contents.
They do not touch Neuron, CUDA or AWS.
"""

from __future__ import annotations

import importlib.util
import sys
import tarfile
from pathlib import Path

import pytest

SPIKE = Path(__file__).resolve().parents[1] / "spikes" / "trainium"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SPIKE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


train = _load("spike_train")
launch = _load("launch_spike")

DIGEST = "123456789012.dkr.ecr.us-east-1.amazonaws.com/neuron-spike@sha256:" + "a" * 64


def test_label_map_is_stable_and_sorted():
    assert train.label_map(["b", "a", "b", "c"]) == {"a": 0, "b": 1, "c": 2}


def test_split_is_deterministic_and_disjoint():
    s1 = train.split_indices(100, seed=7)
    assert s1 == train.split_indices(100, seed=7)
    assert s1 != train.split_indices(100, seed=8)
    all_idx = s1["train"] + s1["valid"] + s1["test"]
    assert sorted(all_idx) == list(range(100))
    assert (len(s1["train"]), len(s1["valid"]), len(s1["test"])) == (80, 10, 10)


def test_grouped_split_never_shares_a_group():
    groups = [f"donor{i % 12}" for i in range(120)]
    s = train.split_indices(120, seed=1, groups=groups)
    seen = {k: {groups[i] for i in v} for k, v in s.items()}
    assert not (seen["train"] & seen["valid"]) and not (seen["train"] & seen["test"]) and not (seen["valid"] & seen["test"])
    assert sorted(s["train"] + s["valid"] + s["test"]) == list(range(120))


def test_pad_row_truncates_and_pads_to_a_fixed_length():
    ids, mask = train.pad_row([5, 6, 7], 5, 0)
    assert ids == [5, 6, 7, 0, 0] and mask == [1, 1, 1, 0, 0]
    ids, mask = train.pad_row(list(range(10)), 4, 0)
    assert ids == [0, 1, 2, 3] and mask == [1, 1, 1, 1]


def test_fixed_batches_fill_the_last_batch_and_report_real_rows():
    out = list(train.fixed_batches([10, 11, 12, 13, 14], 4))
    assert out == [([10, 11, 12, 13], 4), ([14, 14, 14, 14], 1)]


def test_summarize_steps_separates_compile_from_steady_state():
    s = train.summarize_steps([30.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5], batch_size=8)
    assert s["first_step_s"] == 30.0
    assert s["steady_step_s"] == 0.5 and s["samples_per_s"] == 16.0 and s["steps"] == 7
    assert train.summarize_steps([], 8)["steps"] == 0


def _args(**over):
    base = [
        "run", "--path", "b", "--job-name", "trn-spike-b", "--role", "arn:aws:iam::123456789012:role/R",
        "--image-uri", DIGEST, "--source-s3", "s3://bucket/spike-b.tar.gz",
        "--data-s3", "s3://bucket/data/", "--output-s3", "s3://bucket/out/",
    ]
    for k, v in over.items():
        base += [f"--{k.replace('_', '-')}", str(v)]
    return launch.parse_args(base)


def _arg(req, flag):
    args = req["AlgorithmSpecification"]["ContainerArguments"]
    return args[args.index(flag) + 1]


def test_request_stages_the_archive_as_a_channel_and_overrides_the_entrypoint():
    req = launch.build_request(_args())
    spec = req["AlgorithmSpecification"]
    assert "HyperParameters" not in req  # script mode is not used
    assert spec["ContainerEntrypoint"][:2] == ["/bin/sh", "-c"]
    assert "spike-b.tar.gz" in spec["ContainerEntrypoint"][2]
    assert all(len(x) <= 256 for x in spec["ContainerEntrypoint"])  # API limit per element
    assert _arg(req, "--runner") == "plain" and _arg(req, "--device") == "xla"
    assert _arg(req, "--batch-size") == "8"
    channels = {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in req["InputDataConfig"]}
    assert channels == {"train": "s3://bucket/data/", "code": "s3://bucket/spike-b.tar.gz"}
    assert req["StoppingCondition"]["MaxRuntimeInSeconds"] == 3600
    assert req["ResourceConfig"]["InstanceType"] == "ml.trn1.2xlarge"
    assert req["EnableNetworkIsolation"] is False


def test_request_has_no_tags_because_the_launcher_policy_lacks_add_tags():
    assert "Tags" not in launch.build_request(_args())


def test_model_dir_is_passed_only_when_given():
    assert "--model-dir" not in launch.build_request(_args())["AlgorithmSpecification"]["ContainerArguments"]
    req = launch.build_request(_args(model_dir="/Geneformer/Geneformer-V1-10M"))
    assert _arg(req, "--model-dir") == "/Geneformer/Geneformer-V1-10M"


def test_path_a_uses_the_optimum_runner_and_ref_uses_cuda():
    assert _arg(launch.build_request(_args(path="a")), "--runner") == "optimum"
    ref = launch.build_request(_args(path="ref", instance_type="ml.g4dn.xlarge"))
    assert _arg(ref, "--device") == "cuda"


@pytest.mark.parametrize(
    "bad",
    [
        {"image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/neuron-spike:latest"},
        {"max_runtime": 7200},
        {"source_s3": "https://example.com/x.tar.gz"},
        {"subnets": "subnet-1"},  # without security groups
    ],
)
def test_request_refuses_unsafe_inputs(bad):
    with pytest.raises(SystemExit):
        launch.build_request(_args(**bad))


def test_instance_types_are_limited_to_the_spike_and_the_reference():
    with pytest.raises(SystemExit):
        launch.parse_args(
            ["run", "--path", "b", "--job-name", "j", "--role", "r", "--image-uri", DIGEST,
             "--source-s3", "s3://b/s", "--data-s3", "s3://b/d", "--output-s3", "s3://b/o",
             "--instance-type", "ml.p4d.24xlarge"]
        )


def test_package_is_reproducible_and_holds_script_and_requirements(tmp_path):
    out1, out2 = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    assert launch.package("b", str(out1)) == launch.package("b", str(out2))
    with tarfile.open(out1) as tar:
        names = sorted(tar.getnames())
        reqs = tar.extractfile("requirements.txt").read().decode()
    assert names == ["requirements.txt", "spike_train.py"]
    assert "transformers>=5.10,<6" in reqs


def test_find_input_prefers_a_tokenized_dataset_and_falls_back_to_loom(tmp_path):
    (tmp_path / "pbmc3k.loom").write_bytes(b"x")
    assert train.find_input(str(tmp_path)) == ("loom", tmp_path / "pbmc3k.loom")
    (tmp_path / "sub" / "spike.dataset").mkdir(parents=True)
    assert train.find_input(str(tmp_path)) == ("dataset", tmp_path / "sub" / "spike.dataset")
    with pytest.raises(FileNotFoundError):
        train.find_input(str(tmp_path / "sub" / "spike.dataset" / "none"))


def test_debug_flags_reach_the_container_arguments():
    req = launch.build_request(_args(attn="eager"))
    assert _arg(req, "--attn") == "eager" and "--debug-forward" not in req["AlgorithmSpecification"]["ContainerArguments"]
    a = _args()
    a.debug_forward = True
    assert "--debug-forward" in launch.build_request(a)["AlgorithmSpecification"]["ContainerArguments"]
    assert "--attn" not in launch.build_request(_args())["AlgorithmSpecification"]["ContainerArguments"]


def test_compare_logits_reports_nan_on_the_device_side():
    torch = pytest.importorskip("torch")
    cpu = torch.tensor([[1.0, 2.0], [0.5, 0.25]])
    dev = torch.tensor([[1.0, float("nan")], [0.5, 0.25]])
    r = train.compare_logits(cpu, dev)
    assert r["cpu_all_finite"] is True and r["device_finite_fraction"] == 0.75 and r["max_abs_diff"] == 0.0


def test_first_nonfinite_module_names_the_first_offender():
    torch = pytest.importorskip("torch")

    class Poison(torch.nn.Module):
        def forward(self, x):
            return x * float("nan")

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(2, 2)
            self.bad = Poison()
            self.c = torch.nn.Linear(2, 2)

        def forward(self, x):
            return self.c(self.bad(self.a(x)))

    r = train.first_nonfinite_module(Net(), {"x": torch.ones(1, 2)})
    assert r["module"] == "bad" and r["nonfinite_fraction"] == 1.0 and r["modules_checked"] == 3

    class Clean(torch.nn.Module):
        def forward(self, x):
            return x

    assert train.first_nonfinite_module(Clean(), {"x": torch.ones(1, 2)})["module"] is None


def test_load_arrow_dir_reads_a_saved_dataset_without_its_metadata(tmp_path):
    datasets = pytest.importorskip("datasets")
    datasets.Dataset.from_dict({"input_ids": [[1, 2, 3], [4, 5]], "cell_type": ["B", "T"]}).save_to_disk(
        str(tmp_path / "d.dataset")
    )
    ds = train.load_arrow_dir(str(tmp_path / "d.dataset"))
    assert len(ds) == 2 and ds[0]["input_ids"] == [1, 2, 3] and ds["cell_type"] == ["B", "T"]
    with pytest.raises(FileNotFoundError):
        train.load_arrow_dir(str(tmp_path))


def test_rank_batches_are_disjoint_full_and_cover_whole_global_steps():
    order = list(range(37))
    r0 = list(train.rank_batches(order, 4, 0, 2))
    r1 = list(train.rank_batches(order, 4, 1, 2))
    assert r0 == [[0, 1, 2, 3], [8, 9, 10, 11], [16, 17, 18, 19], [24, 25, 26, 27]]
    assert r1 == [[4, 5, 6, 7], [12, 13, 14, 15], [20, 21, 22, 23], [28, 29, 30, 31]]
    assert list(train.rank_batches(order, 4, 0, 1))[-1] == [32, 33, 34, 35]


def test_two_cores_use_torchrun_and_are_limited_to_path_b_on_trn1():
    req = launch.build_request(_args(cores=2))
    assert "torchrun --nproc_per_node=2" in req["AlgorithmSpecification"]["ContainerEntrypoint"][2]
    assert len(req["AlgorithmSpecification"]["ContainerEntrypoint"][2]) <= 256
    assert "exec python3 " in launch.build_request(_args())["AlgorithmSpecification"]["ContainerEntrypoint"][2]
    with pytest.raises(SystemExit):
        launch.build_request(_args(cores=2, path="a"))
