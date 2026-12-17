# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Replay held-out encrypted sampling summaries from projected observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

MANIFEST = "TREE.json"
OBSERVATIONS = "data/held_out_draws.json"
REFERENCE = "reference/held_out_summary.json"
GROUPS = {"real_projection": 30, "uniform_ternary": 10}
DRAW_COUNT = 32
DIGEST = re.compile(r"[0-9a-f]{64}")
PATH_PART = re.compile(r"[A-Za-z0-9_.-]+")
FLAGS = re.compile(r"[01]{32}")
RESERVED = {".git", ".hg", ".sl", "__pycache__", ".venv", ".pytest_cache"}
MAX_FILE_BYTES = 256 * 1024


def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def reject_constant(value: str) -> NoReturn:
    raise ValueError(f"invalid JSON constant: {value}")


def decode(blob: bytes) -> Any:
    return json.loads(blob, object_pairs_hook=unique_pairs, parse_constant=reject_constant)


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def canonical_path(name: object) -> str:
    if not isinstance(name, str) or not 0 < len(name) <= 160:
        raise ValueError("invalid manifest path")
    parts = name.split("/")
    if len(parts) > 5 or any(
        not PATH_PART.fullmatch(part)
        or part in {".", ".."}
        or part.lower() in RESERVED
        or part.lower().endswith((".pyc", ".pyo"))
        for part in parts
    ):
        raise ValueError("noncanonical or reserved manifest path")
    return name


@contextmanager
def directory(path: str, parent: int | None = None) -> Iterator[int]:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def read_regular(fd: int, name: str) -> bytes:
    file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(file_fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or stat.S_IMODE(info.st_mode) != 0o644
            or info.st_nlink != 1
            or not 0 < info.st_size <= MAX_FILE_BYTES
        ):
            raise ValueError("invalid file type, mode, link count, or size")
        blob = stream.read(MAX_FILE_BYTES + 1)
        if len(blob) != info.st_size or os.fstat(stream.fileno()).st_ctime_ns != info.st_ctime_ns:
            raise ValueError("file changed during read")
        return blob


def parse_manifest(blob: bytes) -> dict[str, tuple[int, str]]:
    obj = decode(blob)
    if (
        not isinstance(obj, dict)
        or set(obj) != {"schema", "files"}
        or type(obj["schema"]) is not int
        or obj["schema"] != 1
        or not isinstance(obj["files"], list)
        or not 0 < len(obj["files"]) <= 32
    ):
        raise ValueError("invalid manifest schema")
    files = {}
    for row in obj["files"]:
        if not isinstance(row, dict) or set(row) != {"path", "size", "sha256"}:
            raise ValueError("invalid manifest record")
        path = canonical_path(row["path"])
        size, digest = row["size"], row["sha256"]
        if (
            path == MANIFEST
            or path in files
            or type(size) is not int
            or not 0 < size <= MAX_FILE_BYTES
            or not isinstance(digest, str)
            or not DIGEST.fullmatch(digest)
        ):
            raise ValueError("invalid or duplicate manifest member")
        files[path] = (size, digest)
    if list(files) != sorted(files) or not {OBSERVATIONS, REFERENCE} <= files.keys():
        raise ValueError("manifest ordering or replay inputs differ")
    return files


def visit(
    fd: int, prefix: str, files: dict[str, tuple[int, str]], dirs: set[str]
) -> dict[str, bytes]:
    wanted = {
        path[len(prefix) :]
        for path in (*files, *dirs)
        if path.startswith(prefix) and "/" not in path[len(prefix) :]
    }
    found = set(os.listdir(fd))
    if not prefix:
        found.discard(MANIFEST)
        if ".git" in found and stat.S_ISDIR(
            os.stat(".git", dir_fd=fd, follow_symlinks=False).st_mode
        ):
            found.remove(".git")
    if found != wanted:
        raise ValueError("missing or undeclared export member")
    result = {}
    for name in sorted(wanted):
        path = prefix + name
        if path in dirs:
            with directory(name, fd) as child:
                result.update(visit(child, path + "/", files, dirs))
        else:
            blob = read_regular(fd, name)
            if (len(blob), sha256(blob)) != files[path]:
                raise ValueError(f"export member differs: {path}")
            result[path] = blob
    return result


def snapshot(root: Path, pin: str | None = None) -> tuple[str, dict[str, bytes]]:
    if ".." in root.parts:
        raise ValueError("export root must not traverse parent paths")
    anchored = root.absolute()
    with ExitStack() as stack:
        fd = stack.enter_context(directory(anchored.anchor))
        for part in anchored.parts[1:]:
            fd = stack.enter_context(directory(part, fd))
        manifest = read_regular(fd, MANIFEST)
        actual = sha256(manifest)
        if pin is not None and actual != pin:
            raise ValueError("manifest does not match the trusted pin")
        files = parse_manifest(manifest)
        dirs = {
            str(parent)
            for path in files
            for parent in PurePosixPath(path).parents
            if parent != PurePosixPath(".")
        }
        if dirs & files.keys():
            raise ValueError("file and directory overlap")
        return actual, visit(fd, "", files, dirs)


@dataclass(frozen=True)
class Observation:
    mask_tv: float
    softmax_tv: float
    mask_matches: bool
    in_support: str
    near_one_hot: str
    agrees: str


def parse_position(row: Any, configuration: str, index: int) -> Observation:
    if not isinstance(row, dict) or set(row) != {
        "configuration", "position", "mask_tv", "softmax_tv", "mask_matches",
        "in_support", "near_one_hot", "agrees",
    }:
        raise ValueError("invalid observation fields")
    if (
        row["configuration"] != configuration
        or type(row["position"]) is not int
        or row["position"] != index
        or type(row["mask_matches"]) is not bool
    ):
        raise ValueError("unexpected position identity or mask flag")
    for field in ("mask_tv", "softmax_tv"):
        value = row[field]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("TV distance must be a finite number in [0, 1]")
    for field in ("in_support", "near_one_hot", "agrees"):
        if not isinstance(row[field], str) or not FLAGS.fullmatch(row[field]):
            raise ValueError("draw flags must contain exactly 32 bits")
    return Observation(**{field: row[field] for field in Observation.__dataclass_fields__})


def wilson(successes: int, count: int) -> list[float]:
    # Keep the frozen analyzer's operation order for exact binary64 agreement.
    z = 1.959963984540054
    fraction = successes / count
    denominator = 1 + z * z / count
    center = (fraction + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(
        fraction * (1 - fraction) / count + z * z / (4 * count * count)
    ) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(rows: list[Observation], expected: int) -> dict[str, object]:
    draws = DRAW_COUNT * len(rows)
    in_support = sum(row.in_support.count("1") for row in rows)
    near_one_hot = sum(row.near_one_hot.count("1") for row in rows)
    clean = sum(
        support == hot == "1"
        for row in rows
        for support, hot in zip(row.in_support, row.near_one_hot, strict=True)
    )
    small_tv = sum(row.mask_tv <= 0.01 for row in rows)
    pass_a = len(rows) >= math.ceil(0.9 * expected)
    pass_b = small_tv >= 0.9 * len(rows)
    pass_c = in_support >= 0.99 * draws and near_one_hot >= 0.95 * draws
    return {
        "positions": expected, "completed": len(rows),
        "completion_wilson95": wilson(len(rows), expected),
        "tv_mask_le_0p01": small_tv, "tv_mask_max": max(row.mask_tv for row in rows),
        "mask_eq_H": sum(row.mask_matches for row in rows),
        "tv_soft_max": max(row.softmax_tv for row in rows),
        "draws": draws, "in_H": in_support, "noh": near_one_hot,
        "agree": sum(row.agrees.count("1") for row in rows),
        "clean_draws": clean, "clean_wilson95": wilson(clean, draws),
        "corrupted_total": draws - clean, "pass_a": pass_a, "pass_b": pass_b,
        "pass_c": pass_c, "verdict": "ACCEPT" if pass_a and pass_b and pass_c else "NOT-ACCEPT",
    }


def replay(blob: bytes) -> dict[str, dict[str, object]]:
    obj = decode(blob)
    if (
        not isinstance(obj, dict)
        or set(obj) != {"schema", "positions"}
        or type(obj["schema"]) is not int
        or obj["schema"] != 1
        or not isinstance(obj["positions"], list)
        or len(obj["positions"]) != sum(GROUPS.values())
    ):
        raise ValueError("held-out records must contain all declared positions")
    ordered = iter(obj["positions"])
    return {
        group: summarize([parse_position(next(ordered), group, i) for i in range(n)], n)
        for group, n in GROUPS.items()
    }


def canonical_json(data: object) -> str:
    return json.dumps(data, sort_keys=True, allow_nan=False)


def run(root: Path, action: str, pin: str | None = None) -> dict[str, object]:
    actual, files = snapshot(root, pin)
    result: dict[str, object] = {"manifest_sha256": actual, "files": len(files) + 1}
    if action == "replay":
        measured = replay(files[OBSERVATIONS])
        # The producer receives only observations, never its reference aggregate.
        if canonical_json(measured) != canonical_json(decode(files[REFERENCE])):
            raise ValueError("replayed aggregates differ from frozen reference")
        result["held_out_summary"] = measured
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "replay"))
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    try:
        result = run(Path(__file__).absolute().parent, args.action, args.manifest_sha256)
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
