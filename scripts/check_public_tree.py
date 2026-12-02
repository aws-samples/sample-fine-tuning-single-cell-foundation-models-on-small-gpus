#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Find account-specific or private details in a tree before it is published.

Scans a directory, or a git ref without checking it out, and exits 1 if it finds any of:

- a ``.threatmodel/`` directory (threat-model exports carry account details);
- a 12-digit number that looks like an AWS account ID and is not one of the AWS
  documentation examples or a known AWS-owned registry account;
- an email address outside ``example.com``/``example.org`` and the published AWS
  contact addresses;
- a path inside a named user's home directory (``/home/<name>/``, ``/Users/<name>/``);
- an AWS access key ID or a private key block;
- a match for any regular expression in ``--extra-patterns FILE``, in file contents or
  in file paths.

Names that are private to one organisation (people, internal roles, internal tools and
their output directories) are not built in, because listing them here would publish them. Keep them in a patterns file
outside the repository, one regular expression per line (case-insensitive; lines starting
with ``#`` are comments), and pass it with ``--extra-patterns``.

    python scripts/check_public_tree.py                      # tracked files in the work tree
    python scripts/check_public_tree.py --ref <branch>       # a git ref, no checkout
    python scripts/check_public_tree.py --extra-patterns ~/private-terms.txt --ref <branch>

Uses the standard library only.
"""

from __future__ import annotations

import argparse
import re
import subprocess  # nosec B404 - runs git with a fixed argument list, no shell
import sys
from dataclasses import dataclass
from pathlib import Path

#: Path components that must never be published.
FORBIDDEN_DIRS = (".threatmodel",)

#: 12-digit numbers that are safe to publish: AWS documentation example accounts, and
#: 763104351884, the AWS-owned registry that serves AWS Deep Learning Containers.
ALLOWED_ACCOUNT_IDS = frozenset({"111122223333", "123456789012", "555566667777", "763104351884"})

#: Email domains and addresses that are safe to publish.
ALLOWED_EMAIL_DOMAINS = frozenset({"example.com", "example.org", "example.net"})
ALLOWED_EMAILS = frozenset({"opensource-codeofconduct@amazon.com", "aws-security@amazon.com"})

#: Home-directory names that are placeholders or stock image users, not people.
ALLOWED_HOME_NAMES = frozenset({"user", "username", "you", "me", "ec2-user", "ubuntu", "runner"})

_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_ACCOUNT_ID = re.compile(r"(?<![0-9A-Za-z])[0-9]{12}(?![0-9A-Za-z])")
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
_HOME = re.compile(r"/(?:home|Users)/([A-Za-z0-9_.-]+)")
_ACCESS_KEY = re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])")
_PRIVATE_KEY = re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    text: str

    def __str__(self) -> str:
        where = f"{self.path}:{self.line}" if self.line else self.path
        return f"{where}: {self.rule}: {self.text}"


def load_patterns(path: str | Path) -> list[re.Pattern]:
    """Compile one case-insensitive regular expression per line; blank lines and lines
    starting with ``#`` are skipped."""
    out = []
    for raw in Path(path).expanduser().read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            out.append(re.compile(line, re.IGNORECASE))
    return out


def scan_text(path: str, text: str, extra: list[re.Pattern] = ()) -> list[Finding]:
    """Findings for one file's text."""
    found: list[Finding] = []
    for n, line in enumerate(text.splitlines(), 1):
        stripped = _UUID.sub("", line)
        for m in _ACCOUNT_ID.finditer(stripped):
            if m.group(0) not in ALLOWED_ACCOUNT_IDS:
                found.append(Finding(path, n, "account-id", m.group(0)))
        for m in _EMAIL.finditer(line):
            addr, domain = m.group(0), m.group(1).lower()
            if addr.lower() not in ALLOWED_EMAILS and domain not in ALLOWED_EMAIL_DOMAINS:
                found.append(Finding(path, n, "email", addr))
        for m in _HOME.finditer(line):
            if m.group(1) not in ALLOWED_HOME_NAMES and not m.group(1).startswith(("<", "$")):
                found.append(Finding(path, n, "home-path", m.group(0)))
        for m in _ACCESS_KEY.finditer(line):
            found.append(Finding(path, n, "access-key-id", m.group(0)[:8] + "..."))
        if _PRIVATE_KEY.search(line):
            found.append(Finding(path, n, "private-key", "private key block"))
        for pat in extra:
            for m in pat.finditer(line):
                found.append(Finding(path, n, f"pattern {pat.pattern!r}", m.group(0)))
    return found


def scan_path_name(path: str, extra: list[re.Pattern] = ()) -> list[Finding]:
    parts = Path(path).parts
    found = [Finding(path, 0, "forbidden-directory", d) for d in FORBIDDEN_DIRS if d in parts]
    for pat in extra:
        m = pat.search(path)
        if m:
            found.append(Finding(path, 0, f"pattern {pat.pattern!r} in path", m.group(0)))
    return found


def _decode(data: bytes) -> str | None:
    """Text of a file, or None for a binary file (one that holds a NUL byte)."""
    if b"\0" in data:
        return None
    return data.decode("utf-8", errors="replace")


def iter_dir(root: Path):
    """(relative path, bytes) for every file under ``root``, skipping ``.git``."""
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".git" not in p.relative_to(root).parts:
            yield p.relative_to(root).as_posix(), p.read_bytes()


def iter_tracked(repo: Path):
    """(path, bytes) for every file git tracks in the work tree at ``repo``, read from disk
    (so staged and unstaged edits count, but untracked files such as virtualenvs do not)."""
    listing = subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
        ["git", "-C", str(repo), "ls-files", "-z"], check=True, capture_output=True
    ).stdout.decode()
    for path in listing.split("\0"):
        p = repo / path
        if path and p.is_file():
            yield path, p.read_bytes()


def iter_ref(ref: str, repo: Path):
    """(path, bytes) for every file in git ``ref``, read without a checkout."""
    def git(*args: str) -> bytes:
        return subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
            ["git", "-C", str(repo), *args], check=True, capture_output=True
        ).stdout

    for path in git("ls-tree", "-r", "-z", "--name-only", ref).decode().split("\0"):
        if path:
            yield path, git("show", f"{ref}:{path}")


def scan(files, extra: list[re.Pattern] = ()) -> list[Finding]:
    found: list[Finding] = []
    for path, data in files:
        found += scan_path_name(path, extra)
        text = _decode(data)
        if text is not None:
            found += scan_text(path, text, extra)
    return found


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("path", nargs="?", default=".", help="Directory to scan (default: current directory).")
    p.add_argument("--ref", help="Scan this git ref of the repository at PATH instead of the files on disk.")
    p.add_argument("--extra-patterns", help="File of extra regular expressions to flag, one per line.")
    p.add_argument(
        "--all-files",
        action="store_true",
        help="In a git work tree, also scan untracked files (default: tracked files only).",
    )
    a = p.parse_args(argv)
    extra = load_patterns(a.extra_patterns) if a.extra_patterns else []
    root = Path(a.path)
    if a.ref:
        files = iter_ref(a.ref, root)
    elif (root / ".git").exists() and not a.all_files:
        files = iter_tracked(root)
    else:
        files = iter_dir(root)
    found = scan(files, extra)
    for f in found:
        print(f)
    target = a.ref or str(root)
    if found:
        print(f"{len(found)} finding(s) in {target}.", file=sys.stderr)
        return 1
    print(f"No account-specific or private details found in {target}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
