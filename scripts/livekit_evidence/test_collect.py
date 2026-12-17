# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from collect import LIBRARIES, collect, request_text


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "lib").mkdir()
        self.archive = self.root / "sdk.tar.gz"
        self.url = (
            "https://github.com/livekit/client-sdk-cpp/releases/download/v1/sdk.tar.gz"
        )
        self.make_archive()

    def make_archive(self, duplicate=False, linked=False):
        with tarfile.open(self.archive, "w:gz") as bundle:
            for name in LIBRARIES:
                data = name.encode()
                (self.root / "lib" / name).write_bytes(data)
                member = tarfile.TarInfo("sdk/lib/" + name)
                member.size = len(data)
                if linked:
                    member.type = tarfile.SYMTYPE
                    member.linkname = "../../outside"
                    member.size = 0
                bundle.addfile(member, io.BytesIO(data))
                if duplicate:
                    bundle.addfile(member, io.BytesIO(data))
        self.sha = hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def run_collect(self, **kwargs):
        return collect(
            self.root,
            self.archive,
            kwargs.get("sha", self.sha),
            kwargs.get("url", self.url),
        )

    def test_identity_and_request(self):
        report = self.run_collect()
        self.assertEqual(len(report["libraries"]), 2)
        self.assertIn(self.sha, request_text(report))
        self.assertNotIn(str(self.root), str(report))
        self.assertTrue(report["unresolved"])

    def test_digest_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Archive SHA256"):
            self.run_collect(sha="0" * 64)

    def test_installed_mismatch(self):
        (self.root / "lib" / LIBRARIES[0]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.run_collect()

    def test_ambiguous_archive(self):
        self.make_archive(duplicate=True)
        with self.assertRaisesRegex(ValueError, "one regular"):
            self.run_collect()

    def test_linked_archive(self):
        self.make_archive(linked=True)
        with self.assertRaisesRegex(ValueError, "one regular"):
            self.run_collect()

    def test_private_url_rejected(self):
        with self.assertRaisesRegex(ValueError, "public"):
            self.run_collect(url=self.url + "?token=private")


if __name__ == "__main__":
    unittest.main()
