# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A calibration take, started by backend code, is exempt from the capture checks; a page command never is.

Takes are recorded through the real coordinator and the real service from frames built in the test. The
calibration tools are the backend code that starts exempt takes: their routes are asked through the real router,
over the calibration service on the same coordinator.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import zarr
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.recording.episode_layout import read_manifest
from egocap_web import calibration_routes
from egocap_web.recording_command import RecordingContext, handle_recording_command, parse_recording_command
from recording_service import Disposition, QcDecision
from tests.backend.qc_takes import CAMERA_NAME, make_coordinator, offer, take_frames, with_verdict
from tests.backend.test_calibration_service import CAMERA_TAKE, GLOVE_TAKE, World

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
        reply = await handle_recording_command(parse_recording_command(raw), context)
        return await with_verdict(context, reply) if action == "stop_episode" else reply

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


#: What a page might send to say how a take is to be judged. No route and no command reads any of it.
CLAIMS = ("exempt_from_capture_checks", "capture_checks_exempt", "capture_qc_exempt", "calibration", "exempt")


def test_no_field_sent_to_the_calibration_routes_or_with_a_command_decides_which_takes_are_exempt(tmp_path):
    """The calibration routes on the real router, and the page's commands, over one real coordinator."""
    root = tmp_path / "recordings"
    coordinator = make_coordinator(root)
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    world = World(tmp_path, context=context)
    world.roles["ego"] = CAMERA_NAME
    world.offered = frozenset({CAMERA_NAME})
    world.calibrate_headset()
    context.settle_tools = world.service.settle

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await world.service.aclose()
        await coordinator.close(final=True)

    application = FastAPI(lifespan=lifespan)
    application.include_router(calibration_routes.router)
    application.state.calibration, application.state.recording_context = world.service, context
    auth = {"X-Control-Token": TOKEN}

    def manifest(take_or_episode_id: str):
        session, episode = take_or_episode_id.split("/")
        return read_manifest(root / session / ".recording" / f"{episode}.json")

    with TestClient(application) as client:
        # A take either tool starts is exempt whatever its request says of the checks, one way or the other.
        for request, said in ((CAMERA_TAKE, False), (GLOVE_TAKE, True), (CAMERA_TAKE, "no")):
            claims = dict.fromkeys(CLAIMS, said)
            started = client.post("/api/calibration/recording", json={**request, **claims}, headers=auth)
            assert started.status_code == 200, started.json()
            client.portal.call(offer, coordinator, take_frames(**DEFECTIVE))
            stopped = client.post("/api/calibration/recording/stop", json=claims, headers=auth).json()
            assert (stopped["phase"], stopped["problem"]) == ("saved", None), stopped
            # A tool's stop, the glove offset tool's as the headset tool's, is answered with the verdict itself:
            # the take is filed when the reply comes, and nothing of it is left being checked.
            assert manifest(stopped["take"]).storage_phase == "FINALIZED"
            assert coordinator.takes_being_checked() == () and context.checking_takes == []
            assert manifest(stopped["take"]).capture_checks_exempt is True
            assert manifest(stopped["take"]).qc_decision == "SKIPPED"

        # A page command is never exempt, though it carries every field a calibration request does and names
        # the calibration tool in its envelope and its payload.
        def send(action, **payload):
            raw = {
                "request_id": "r",
                "action": action,
                "payload": {"batch_id": context.batch_id, **CAMERA_TAKE, **dict.fromkeys(CLAIMS, True), **payload},
                "operator_token": "alex",
                "control_token": TOKEN,
                **CAMERA_TAKE,
                **dict.fromkeys(CLAIMS, True),
            }
            return client.portal.call(handle_recording_command, parse_recording_command(raw), context)

        started = send("start_episode")
        assert started["outcome"] == "ok", started["reason"]
        client.portal.call(offer, coordinator, take_frames(**DEFECTIVE))
        stopped = send("stop_episode", episode_id=started["snapshot"]["current_episode_id"])
        result = client.portal.call(with_verdict, context, stopped)["snapshot"]["last_result"]
        assert (result["outcome"], result["qc_decision"], result["media_removed"]) == (
            "rejected",
            "REJECTED_CAMERA",
            True,
        )
        assert manifest(result["episode_id"]).capture_checks_exempt is False
        # A pending take's commands carry the fields too, and they change nothing about a take either.
        assert send("recover_pending", episode_id=result["episode_id"])["outcome"] == "rejected"
