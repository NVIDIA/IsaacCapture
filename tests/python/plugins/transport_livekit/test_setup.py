# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import stat
import subprocess

import jwt
import pytest
import yaml


class Setup:
    @staticmethod
    def generate(output, address, hours=24, *, replace=False):
        executable = os.environ.get("MEDIA_BRIDGE_SETUP_NETWORK")
        if not executable:
            pytest.skip(
                "Set MEDIA_BRIDGE_SETUP_NETWORK to the built C++ setup executable"
            )
        args = [
            executable,
            "--output",
            str(output),
            "--host-ip",
            address,
            "--hours",
            str(hours),
        ]
        if replace:
            args.append("--replace")
        subprocess.run(args, check=True, capture_output=True, text=True)
        return output


setup = Setup()


def test_matched_credentials_permissions_and_tls(tmp_path):
    bundle = setup.generate(tmp_path / "bundle", "192.168.90.1")
    server = yaml.safe_load((bundle / "host/livekit.yaml").read_text())
    key, secret = next(iter(server["keys"].items()))
    rooms = set()
    for role in ("host", "client"):
        for kind in ("video", "messages"):
            claims = jwt.decode(
                (bundle / role / f"{kind}.token").read_text(),
                secret,
                algorithms=["HS256"],
                issuer=key,
            )
            rooms.add(claims["video"]["room"])
            assert claims["video"]["roomJoin"]
            assert claims["video"]["canPublishData"] == (kind == "messages")
            assert claims["video"]["canPublish"] == (
                kind == "video" and role == "client"
            )
            assert claims["video"]["canSubscribe"] == (
                kind == "video" and role == "host"
            )
            # nbf includes skew tolerance; expiry remains relative to generation.
            assert claims["exp"] - claims["nbf"] == 86400 + 60
        assert not list((bundle / role).glob("*.key"))
    assert len(rooms) == 1
    compose = yaml.safe_load((bundle / "host/compose.yaml").read_text())
    assert compose["name"] == next(iter(rooms))
    assert compose["name"] == compose["name"].lower()
    assert not (bundle / "host/tls/ca.key").exists()
    mounts = compose["services"]["signaling"]["volumes"]
    assert "./tls/server.crt:/etc/nginx/tls/server.crt:ro" in mounts
    assert "./tls/server.key:/etc/nginx/tls/server.key:ro" in mounts
    assert all("ca.key" not in mount and "./tls:" not in mount for mount in mounts)
    for path in bundle.rglob("*"):
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)
    subprocess.run(
        [
            "openssl",
            "verify",
            "-CAfile",
            str(bundle / "client/ca.crt"),
            "-verify_ip",
            "192.168.90.1",
            str(bundle / "host/tls/server.crt"),
        ],
        check=True,
        capture_output=True,
    )
    before = (bundle / "client/video.token").read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        setup.generate(bundle, "192.168.90.1")
    assert before == (bundle / "client/video.token").read_bytes()


@pytest.mark.parametrize(
    "address,hours",
    [("127.0.0.1", 24), ("::1", 24), ("192.168.90.1", 0), ("192.168.90.1", 169)],
)
def test_invalid_input_leaves_no_bundle(tmp_path, address, hours):
    with pytest.raises(subprocess.CalledProcessError):
        setup.generate(tmp_path / "bundle", address, hours)
    assert not (tmp_path / "bundle").exists()


def test_replacement_rotates_credentials_without_archives(tmp_path):
    bundle = setup.generate(tmp_path / "bundle", "192.168.90.1")
    before = (bundle / "host/ca.crt").read_bytes()
    assert setup.generate(bundle, "192.168.90.1", replace=True) == bundle
    assert before != (bundle / "host/ca.crt").read_bytes()
    assert (bundle / "host/ca.crt").read_bytes() == (
        bundle / "client/ca.crt"
    ).read_bytes()
    assert list(tmp_path.iterdir()) == [bundle]


@pytest.mark.parametrize("alteration", ["extra", "symlink", "root_link"])
def test_replacement_refuses_unexpected_content(tmp_path, alteration):
    bundle = setup.generate(tmp_path / "bundle", "192.168.90.1")
    if alteration == "extra":
        (bundle / "notes.txt").write_text("keep")
    elif alteration == "symlink":
        token = bundle / "client/video.token"
        token.unlink()
        token.symlink_to(bundle / "host/video.token")
    else:
        link = tmp_path / "linked"
        link.symlink_to(bundle, target_is_directory=True)
        bundle = link
    before = (bundle / "host/ca.crt").read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        setup.generate(bundle, "192.168.90.1", replace=True)
    assert before == (bundle / "host/ca.crt").read_bytes()
