# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A calibration take, started by backend code, is exempt from the capture checks; a page command never is.

Takes are recorded through the real coordinator and the real service from frames built in the test.
"""

from __future__ import annotations

import zarr

from egocap_web.recording_command import RecordingContext, handle_recording_command, parse_recording_command
from recording_service import Disposition, QcDecision
from tests.backend.qc_takes import make_coordinator, offer, take_frames

TOKEN = "<test-token>"
#: A take the checks would reject (a stalled camera) and mark bad (a frozen headset).
DEFECTIVE = dict(camera_hole=1.0, frozen_head=True)


async def test_a_take_started_as_exempt_through_the_coordinator_is_kept_unjudged(tmp_path):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("calibrate the headset")
    episode = await coordinator.start_episode("alex", exempt_from_capture_checks=True)
    offer(coordinator, take_frames(**DEFECTIVE))
    result = await coordinator.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.SKIPPED
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    assert attrs["capture_qc_exempt"] is True and attrs["domain_checks"] == "SKIPPED"
    # The next take, started the ordinary way, is judged again.
    episode = await coordinator.start_episode("alex")
    offer(coordinator, take_frames(**DEFECTIVE))
    assert (await coordinator.stop_episode(episode.episode_id)).disposition is Disposition.REJECTED
    await coordinator.close()


async def test_the_pages_start_command_can_never_make_a_take_exempt(tmp_path):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)

    async def send(action, **payload):
        raw = {
            "request_id": "r",
            "action": action,
            "payload": {"batch_id": context.batch_id, **payload},
            "operator_token": "alex",
            "control_token": TOKEN,
            # Fields a page could add to the envelope: none of them is read.
            "exempt_from_capture_checks": True,
            "calibration": True,
        }
        return await handle_recording_command(parse_recording_command(raw), context)

    # Whatever the payload claims, the handler starts the take with no flag at all.
    started = await send(
        "start_episode", exempt_from_capture_checks=True, calibration=True, capture_qc_exempt=True
    )
    assert started["outcome"] == "ok"
    offer(coordinator, take_frames(**DEFECTIVE))
    stopped = await send("stop_episode", episode_id=started["snapshot"]["current_episode_id"])
    result = stopped["snapshot"]["last_result"]
    assert (result["outcome"], result["qc_decision"], result["media_removed"]) == (
        "rejected",
        "REJECTED_CAMERA",
        True,
    )
    await coordinator.close()
