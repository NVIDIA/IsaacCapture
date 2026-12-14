# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Video access without the optional decoder: nothing imports PyAV until pixels or packet timing are requested.

PyAV was not installed in the test environment, so decoding itself (frame equality, timestamps, corrupt media) is
not covered here; the tests that need its absence skip when it is importable."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from data_quality_toolkit.human1m import reader

REPO_ROOT = Path(__file__).resolve().parents[4]
HAVE_AV = importlib.util.find_spec("av") is not None
without_av = pytest.mark.skipif(HAVE_AV, reason="PyAV is installed")


def video_of(shard, view="observation.images.main", index=0):
    ref = list(shard.episodes())[index]
    return shard.open_episode(ref).videos[view]


@without_av
@pytest.mark.parametrize(
    "call",
    [
        lambda v: v.read_frame(0),
        lambda v: v.read(),
        lambda v: v.read(1, 2),
        lambda v: v.timestamps(),
        lambda v: next(v.scan()),
    ],
)
def test_decoding_without_pyav_raises_media_error_with_the_install_hint(rich, call):
    with reader.open_shard(rich.path) as shard:
        with pytest.raises(reader.MediaError, match="pip install av"):
            call(video_of(shard))


def test_media_error_is_a_reader_error():
    assert issubclass(reader.MediaError, reader.ReaderError)


@pytest.mark.parametrize("first,count", [(0, 0), (3, 0), (7, 0)])
def test_empty_video_ranges_need_no_decoder_and_no_file(rich, copy_of, first, count, mp4_opens):
    copy = copy_of(rich.path)
    shutil.rmtree(copy / "videos")
    mp4_opens.clear()
    with reader.open_shard(copy) as shard:
        video = video_of(shard)
        out = video.read(first, count)
        assert out.shape == (0, video.height, video.width, 3) and out.dtype == np.uint8
        assert list(video.scan(first, count)) == []
    assert mp4_opens == []


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((-1,), {}),
        ((8,), {}),
        ((0, 8), {}),
        ((5, 3), {}),
        ((0, -1), {}),
        ((True,), {}),
        ((1.0,), {}),
        ((0, 2.0), {}),
        ((0, 2), {"batch_size": 0}),
        ((0, 2), {"batch_size": -1}),
        ((0, 2), {"batch_size": True}),
        ((0, 2), {"batch_size": 1.5}),
    ],
)
def test_invalid_video_arguments_raise_at_the_call(rich, args, kwargs):
    with reader.open_shard(rich.path) as shard:
        video = video_of(shard)
        assert video.frame_count == 7
        with pytest.raises(ValueError):
            video.scan(*args, **kwargs)  # checked at the call, before any decoding
        if not kwargs:
            with pytest.raises(ValueError):
                video.read(*args)


@pytest.mark.parametrize("frame", [-1, 7, True, 1.0, None, "0"])
def test_read_frame_validates_its_ordinal_before_touching_media(rich, frame):
    with reader.open_shard(rich.path) as shard, pytest.raises(ValueError):
        video_of(shard).read_frame(frame)


def test_video_refs_are_equal_by_value_not_by_shard(rich):
    with reader.open_shard(rich.path) as a, reader.open_shard(rich.path) as b:
        assert video_of(a) == video_of(b)
        assert "_shard" not in repr(video_of(a))


def run_isolated(code, *args):
    return subprocess.run(
        [sys.executable, "-I", "-c", code, str(REPO_ROOT), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_importing_the_reader_does_not_import_av():
    result = run_isolated(
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import data_quality_toolkit.human1m.reader;"
        "assert 'av' not in sys.modules and 'cv2' not in sys.modules"
    )
    assert result.returncode == 0, result.stderr


def test_metadata_and_numeric_use_import_no_av_and_open_no_mp4(rich, copy_of):
    copy = copy_of(rich.path)
    shutil.rmtree(copy / "videos")
    code = (
        "import sys, builtins, io, os; sys.path.insert(0, sys.argv[1]);"
        "opened = [];"
        "real = builtins.open;"
        "note = lambda f: opened.append(str(f)) if str(f).endswith('.mp4') else None;"
        "builtins.open = lambda f, *a, **k: (note(f), real(f, *a, **k))[1];"
        "from data_quality_toolkit.human1m import reader;"
        "paths = list(reader.discover_shards(sys.argv[2]));"
        "refs = reader.discover_episodes(sys.argv[2]);"
        "s = reader.open_shard(paths[0]);"
        "e = s.open_episode(next(s.episodes()));"
        "v = e.videos; e.reference_view; e.capabilities; e.calibration;"
        "e.read(); list(e.scan(batch_size=2));"
        "next(iter(v.values())).read(0, 0);"
        "assert 'av' not in sys.modules, 'av imported';"
        "assert not opened, opened"
    )
    result = run_isolated(code, copy)
    assert result.returncode == 0, result.stderr
