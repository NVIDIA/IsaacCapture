# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Identify an external Linux SDK without redistributing it or inferring its licenses."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from urllib.parse import urlsplit


LIBRARIES = ("liblivekit.so", "liblivekit_ffi.so")


def digest(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def collect(sdk, archive, expected, url):
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError(
            "Expected archive SHA256 must contain 64 hexadecimal characters"
        )
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "github.com"
        or not parsed.path.startswith("/livekit/client-sdk-cpp/releases/download/")
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use a public LiveKit C++ SDK GitHub release asset URL")
    with archive.open("rb") as stream:
        archive_hash = digest(stream)
    if archive_hash != expected.lower():
        raise ValueError("Archive SHA256 does not match the supplied release digest")
    libraries = []
    # Never extract archive paths. Ambiguous or linked members need manual review.
    with tarfile.open(archive, "r:*") as bundle:
        members = bundle.getmembers()
        for name in LIBRARIES:
            matches = [m for m in members if PurePosixPath(m.name).name == name]
            if len(matches) != 1 or not matches[0].isfile():
                raise ValueError(f"Expected one regular archive member for {name}")
            with bundle.extractfile(matches[0]) as stream:
                upstream = digest(stream)
            with (sdk / "lib" / name).open("rb") as stream:
                installed = digest(stream)
            if installed != upstream:
                raise ValueError(f"Installed {name} differs from the release archive")
            libraries.append(
                {"name": name, "sha256": installed, "archive_member": matches[0].name}
            )
    return {
        "schema_version": 1,
        "scope": "external SDK identity evidence; not a contents SBOM or approval",
        "distribution_intent": "SDK installed separately by the user",
        "archive": {"url": url, "sha256": archive_hash},
        "digest_authority": "caller-supplied; verify against upstream release metadata",
        "libraries": libraries,
        "unresolved": [
            "Vendor artifact-specific dependency and license closure",
            "Corresponding native sources, build configuration and notices",
            "Internal review of intended use and distribution",
        ],
    }


def request_text(report):
    archive = report["archive"]
    lines = "\n".join(f"- {p['name']}: `{p['sha256']}`" for p in report["libraries"])
    return f"""# Request to LiveKit SDK maintainers: native SDK dependency evidence

We build an optional integration against a separately installed LiveKit C++ SDK.
Could you provide an artifact-specific SPDX or CycloneDX SBOM, license/notice bundle,
and corresponding source/build information for this release asset?

Asset: {archive["url"]}
Archive SHA256: `{archive["sha256"]}`
Verified installed library SHA256 values:
{lines}

Please include dependencies compiled into liblivekit_ffi, notably Rust crates,
WebRTC's native components, the SoX resampler and FFmpeg where included. Please
identify relevant versions, license selections, build features and corresponding
source locations. If no SBOM exists, the release dependency manifest, native build
configuration and third-party notices would help us prepare our review.

This is a request for upstream technical evidence, not for approval of our use
under company policy. We will handle that review internally.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--release-url", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = collect(
            args.sdk_dir, args.archive, args.archive_sha256, args.release_url
        )
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Evidence collection failed: {error}\n")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "external-sdk.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "UPSTREAM_REQUEST.md").write_text(
        request_text(report), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
