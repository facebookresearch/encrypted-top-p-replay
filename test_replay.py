# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise the recorded reader and its integrity checks."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar, TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .replay import decode, MANIFEST, OBSERVATIONS, REFERENCE, replay, run, sha256, snapshot
else:
    from replay import decode, MANIFEST, OBSERVATIONS, REFERENCE, replay, run, sha256, snapshot


class ReaderTest(unittest.TestCase):
    reader_root: ClassVar[Path | None] = None

    def setUp(self) -> None:
        origin = self.reader_root or Path(__file__).absolute().parent
        self.pin, self.entries = snapshot(origin)
        work = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(work) / "reader"
        self.root.mkdir()
        for name, blob in self.entries.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
            path.chmod(0o644)
        (self.root / MANIFEST).write_bytes((origin / MANIFEST).read_bytes())
        (self.root / MANIFEST).chmod(0o644)

    def repin(self, name: str, content: object) -> str:
        blob = json.dumps(content).encode()
        (self.root / name).write_bytes(blob)
        manifest = self.root / MANIFEST
        doc = decode(manifest.read_bytes())
        for row in doc["files"]:
            if row["path"] == name:
                row.update(size=len(blob), sha256=sha256(blob))
        data = json.dumps(doc).encode()
        manifest.write_bytes(data)
        return sha256(data)

    def test_replay_matches_frozen_reference(self) -> None:
        result = run(self.root, "replay", self.pin)
        self.assertEqual(result["held_out_summary"], decode(self.entries[REFERENCE]))
        self.assertEqual(snapshot(self.root, self.pin)[1], self.entries)

    def test_repinned_draw_change_fails_comparison(self) -> None:
        obj = decode(self.entries[OBSERVATIONS])
        row = obj["positions"][0]
        row["in_support"] = "0" + row["in_support"][1:]
        pin = self.repin(OBSERVATIONS, obj)
        self.assertIn(OBSERVATIONS, snapshot(self.root, pin)[1])
        with self.assertRaisesRegex(ValueError, "aggregates differ"):
            run(self.root, "replay", pin)

    def test_gate_uses_draws_not_position_count(self) -> None:
        obj = decode(self.entries[OBSERVATIONS])
        obj["positions"][0]["in_support"] = "0" * 32
        group = replay(json.dumps(obj).encode())["real_projection"]
        self.assertEqual(group["in_H"], 928)
        self.assertEqual(group["draws"], 960)
        self.assertFalse(group["pass_c"])
        self.assertEqual(group["verdict"], "NOT-ACCEPT")

    def test_invalid_records_fail(self) -> None:
        for field, value, error in (
            ("position", True, "position identity"),
            ("position", 1, "position identity"),
            ("mask_matches", 1, "mask flag"),
            ("mask_tv", 1.5, "TV distance"),
            ("agrees", "1" * 31, "32 bits"),
        ):
            with self.subTest(field=field, value=value):
                obj = decode(self.entries[OBSERVATIONS])
                obj["positions"][0][field] = value
                with self.assertRaisesRegex(ValueError, error):
                    replay(json.dumps(obj).encode())
        obj = decode(self.entries[OBSERVATIONS])
        obj["positions"].pop()
        with self.assertRaisesRegex(ValueError, "all declared positions"):
            replay(json.dumps(obj).encode())

    def test_duplicate_and_nonfinite_json_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            decode(b'{"schema":1,"schema":2}')
        with self.assertRaisesRegex(ValueError, "invalid JSON constant"):
            decode(b'{"distance":NaN}')

    def test_wrong_pin_and_tampered_file_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "trusted pin"):
            snapshot(self.root, "0" * 64)
        path = self.root / OBSERVATIONS
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "export member differs"):
            snapshot(self.root, self.pin)

    def test_checkout_metadata_is_not_staged(self) -> None:
        meta = self.root / ".git"
        meta.mkdir()
        (meta / "unused").symlink_to(self.root / "absent")
        self.assertEqual(snapshot(self.root, self.pin)[1], self.entries)
        (self.root / "data" / ".git").mkdir()
        with self.assertRaisesRegex(ValueError, "undeclared export member"):
            snapshot(self.root, self.pin)

    def test_links_and_wrong_modes_rejected(self) -> None:
        path = self.root / OBSERVATIONS
        path.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "file type, mode"):
            snapshot(self.root, self.pin)
        path.chmod(0o644)
        alias = self.root.parent / "alias"
        os.link(path, alias)
        with self.assertRaisesRegex(ValueError, "link count"):
            snapshot(self.root, self.pin)
        path.unlink()
        path.symlink_to(alias)
        with self.assertRaises(OSError):
            snapshot(self.root, self.pin)

    def test_manifest_cannot_declare_unsafe_paths(self) -> None:
        manifest = self.root / MANIFEST
        original = manifest.read_bytes()
        for name in ("../elsewhere", ".git/config", "data/__pycache__/cache.pyc"):
            doc = decode(original)
            doc["files"][0]["path"] = name
            manifest.write_text(json.dumps(doc))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "noncanonical or reserved"):
                snapshot(self.root)

    def test_verified_bytes_do_not_follow_later_replacement(self) -> None:
        _, files = snapshot(self.root, self.pin)
        (self.root / OBSERVATIONS).write_bytes(b"corrupt")
        self.assertEqual(replay(files[OBSERVATIONS]), decode(self.entries[REFERENCE]))
