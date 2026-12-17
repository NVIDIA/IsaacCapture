<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# External LiveKit SDK evidence

The media bridge builds against a user-installed native LiveKit SDK. This tool
records that SDK's identity without copying its libraries into a deliverable,
inventing license conclusions, or maintaining a dependency registry. It produces
supplementary review evidence, not a wheel contents SBOM or distribution approval.

## Collect identity and prepare the upstream request

Obtain the Linux SDK release archive and its SHA256 digest from LiveKit's release
metadata. Use the archive for the actual installed architecture and variant; an
x64 report does not cover ARM64. Python 3.11+ and the standard library suffice.

```bash
python3 scripts/livekit_evidence/collect.py \
  --sdk-dir /path/to/installed-sdk \
  --archive /path/to/downloaded-sdk.tar.gz \
  --archive-sha256 RELEASE_ASSET_SHA256 \
  --release-url https://github.com/livekit/client-sdk-cpp/releases/download/TAG/ASSET.tar.gz \
  --out-dir /path/to/review-evidence
```

Replace the example paths, digest, tag and asset. The tool checks the archive
against the supplied digest, then checks both installed libraries against regular
archive members without extracting the archive. It rejects mismatches and ambiguous
members. The caller must obtain the digest from upstream: a self-computed digest
alone provides integrity, not independent provenance. Source builds and releases
using symlinked library members require separate evidence; this tool fails closed.

Outputs are `external-sdk.json` and `UPSTREAM_REQUEST.md`. Keep them with release
review artifacts, not as a checked-in list. Regenerate when the SDK changes.
Nothing is sent to LiveKit automatically. These checks do not establish which SDK
a particular binary linked against, inspect a final package, or enforce exclusion
of SDK libraries from a package.

## Who does what next?

1. **The integration owner** collects evidence and describes the intended use:
   optional backend, external SDK installation, and any executables we distribute.
2. **LiveKit's SDK maintainers or support contact** provide the artifact-specific
   dependency/license inventory and corresponding source/build information. Send
   the generated request via the [C++ SDK repository](https://github.com/livekit/client-sdk-cpp)
   issue channel, or an existing vendor support relationship. If issue creation is
   unavailable, ask the vendor contact to route it to the native SDK maintainers.
3. **Isaac Capture's release owners** identify the company's open-source review
   contact and route the evidence through the applicable internal process. This
   document does not prescribe an internal portal or establish an approval rule.
4. **The designated internal reviewers** determine requirements for the intended
   use/distribution. Technical inventory alone does not grant approval.

The vendor supplies facts about its binaries; the company's review process decides
whether our intended use meets internal requirements. Neither request must wait
for the other to start. Preserve unresolved items rather than guessing licenses.

## Packaging boundary

A separately installed SDK is an external dependency, not automatically part of
our wheel contents. Do not add every package from its Cargo.lock to a wheel SBOM:
build tools and unlinked source packages are not proven contents. Preserve any
verified external dependency relationships supported by the actual build evidence.

The Go RTP helper is different: its Go dependencies are compiled into the helper.
If distributing that executable, inventory its actual build and ship applicable
notices. Separate installation of the native SDK does not cover that obligation.

Before release, inspect the **final** wheel/container/install bundle. Repair or
packaging tools can copy shared libraries even when CMake originally found an
external SDK. If SDK libraries are included, revisit the distribution decision and
obtain the evidence/approval appropriate to redistribution; do not suppress their
SBOM entries to match the intended policy.

For wheels, retain the existing build-derived workflow in
[the SBOM collector README](../sbom/README.md). This initial tool does not change
that collector, ingest a vendor SBOM, or claim coverage of dependencies hidden in
the external FFI. Vendor SBOM ingestion and final-artifact packaging enforcement
remain follow-up work once the evidence format and release deliverable are known.

## Tests

```bash
python3 -m unittest discover -s scripts/livekit_evidence -p 'test_*.py'
```
