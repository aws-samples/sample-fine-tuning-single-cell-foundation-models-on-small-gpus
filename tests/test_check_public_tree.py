# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""scripts/check_public_tree.py finds account-specific or private details before a release.

The rule tests use made-up values. ``test_this_tree_is_publishable`` scans the repository
itself and runs only when ``SCFM_PUBLIC_TREE=1``, because the development tree is allowed to
hold account-specific records that the release copy replaces. Set ``SCFM_PRIVATE_PATTERNS`` to
a patterns file kept outside the repository to include private names in that scan.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess  # nosec B404 - runs git and the script itself with fixed arguments
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_public_tree.py"
_spec = importlib.util.spec_from_file_location("check_public_tree", SCRIPT)
cpt = importlib.util.module_from_spec(_spec)
sys.modules["check_public_tree"] = cpt  # dataclasses look the module up while defining Finding
_spec.loader.exec_module(cpt)


# Made-up values, assembled at runtime so that this file itself passes the check it tests.
ACCT = "2109" + "87654321"
EMAIL_CORP = "jane.doe" + "@corp.internal"
EMAIL_AMZN = "someone" + "@amazon.com"
HOME = "/ho" + "me/jdoe"
MAC_HOME = "/Us" + "ers/jdoe"
ACCESS_KEY = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
PRIVATE_KEY = "-----BEGIN RSA " + "PRIVATE KEY-----"


def _rules(text: str, extra=()) -> list[str]:
    return [f.rule for f in cpt.scan_text("f.md", text, list(extra))]


def test_flags_account_ids_but_not_documentation_examples():
    assert _rules(f"arn:aws:iam::{ACCT}:role/X") == ["account-id"]
    assert _rules(f"s3://bucket-{ACCT}/key") == ["account-id"]
    for ok in ("111122223333", "123456789012", "555566667777", "763104351884"):
        assert _rules(f"arn:aws:iam::{ok}:role/X") == []


def test_ignores_uuids_hashes_and_other_lengths():
    assert _rules(f'"id": "bb3b4df9-2c21-52d9-b4c3-{ACCT}"') == []
    assert _rules(f"sha256:ab{ACCT}cd and a1{ACCT}") == []
    assert _rules(f"1796071450 and {ACCT}0") == []


def test_flags_emails_outside_the_allowed_ones():
    assert _rules(f"contact {EMAIL_CORP}") == ["email"]
    assert _rules("you@example.com alerts@example.org opensource-codeofconduct@amazon.com") == []
    assert _rules(EMAIL_AMZN) == ["email"]


def test_flags_named_home_directories_only():
    assert _rules(f"PYENV={HOME}/.pyenv") == ["home-path"]
    assert _rules(f"open {MAC_HOME}/repo") == ["home-path"]
    assert _rules("/home/user/x /home/ec2-user/y /home/<you>/z /Users/$USER/w") == []


def test_flags_access_keys_and_private_keys():
    assert _rules(f"key {ACCESS_KEY} here") == ["access-key-id"]
    assert _rules(PRIVATE_KEY) == ["private-key"]
    assert _rules("AKIA is the prefix of an access key ID") == []


def test_extra_patterns_also_match_paths(tmp_path):
    (tmp_path / ".scanner-out").mkdir()
    (tmp_path / ".scanner-out" / "config.yaml").write_text("fine\n")
    found = cpt.scan(cpt.iter_dir(tmp_path), [cpt.re.compile(r"\.scanner-out", cpt.re.I)])
    assert [f.rule for f in found] == ["pattern '\\\\.scanner-out' in path"]


def test_extra_patterns_file(tmp_path):
    f = tmp_path / "private.txt"
    f.write_text("# private names\n\nJane Doe\n\\binternal-tool\\b\n")
    pats = cpt.load_patterns(f)
    assert len(pats) == 2
    assert _rules("written by jane doe", pats) == ["pattern 'Jane Doe'"]
    assert _rules("uses internal-tool here", pats) == ["pattern '\\\\binternal-tool\\\\b'"]
    assert _rules("uses internal-tooling", pats) == []


def test_forbidden_directories_and_binary_files(tmp_path):
    (tmp_path / ".threatmodel").mkdir()
    (tmp_path / ".threatmodel" / "model.md").write_text("fine text\n")
    (tmp_path / "blob.bin").write_bytes(b"\x00" + f"arn:aws:iam::{ACCT}:role/R".encode())
    found = cpt.scan(cpt.iter_dir(tmp_path))
    assert [(f.path, f.rule) for f in found] == [(".threatmodel/model.md", "forbidden-directory")]


def _run(*args) -> subprocess.CompletedProcess:
    return subprocess.run(  # nosec B603 - the repository's own script
        [sys.executable, str(SCRIPT), *args], check=False, capture_output=True, text=True
    )


def test_cli_exit_codes(tmp_path):
    (tmp_path / "ok.md").write_text("arn:aws:iam::111122223333:role/R\n")
    assert _run(str(tmp_path)).returncode == 0
    (tmp_path / "bad.md").write_text(f"arn:aws:iam::{ACCT}:role/R\n")
    r = _run(str(tmp_path))
    assert r.returncode == 1
    assert f"bad.md:1: account-id: {ACCT}" in r.stdout


def test_scans_a_git_ref_without_checkout(tmp_path):
    def git(*a):
        subprocess.run(  # nosec B603 B607
            ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
            check=True, capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "a.md").write_text("clean\n")
    git("add", "a.md")
    git("commit", "-q", "-m", "clean")
    git("tag", "clean")
    (tmp_path / "a.md").write_text(f"arn:aws:iam::{ACCT}:role/R\n")
    git("commit", "-q", "-am", "leak")
    assert _run("--ref", "clean", str(tmp_path)).returncode == 0
    assert _run("--ref", "HEAD", str(tmp_path)).returncode == 1
    git("checkout", "-q", "clean")
    assert _run("--ref", "HEAD~0", str(tmp_path)).returncode == 0  # the checked-out tree is clean


@pytest.mark.skipif(os.environ.get("SCFM_PUBLIC_TREE") != "1", reason="set SCFM_PUBLIC_TREE=1 on a release branch")
def test_this_tree_is_publishable():
    extra = os.environ.get("SCFM_PRIVATE_PATTERNS")
    pats = cpt.load_patterns(extra) if extra else []
    found = cpt.scan(cpt.iter_tracked(ROOT), pats)
    assert not found, "\n".join(str(f) for f in found)


def test_a_work_tree_scans_tracked_files_only(tmp_path):
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)  # nosec B603 B607
    (tmp_path / "tracked.md").write_text("clean\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tracked.md"], check=True)  # nosec B603 B607
    (tmp_path / "scratch.md").write_text(f"arn:aws:iam::{ACCT}:role/R\n")  # untracked
    assert _run(str(tmp_path)).returncode == 0
    assert _run("--all-files", str(tmp_path)).returncode == 1
