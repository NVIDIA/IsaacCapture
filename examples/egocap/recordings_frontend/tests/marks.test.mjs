// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

// Run with `npm test`: Node's own test runner, which reads the TypeScript source as it is.

import assert from "node:assert/strict";
import { test } from "node:test";
import { recordedMarks } from "../src/marks.ts";

const entry = (more) => ({ name: "episode_0", is_dir: true, size: null, mtime: 0, ...more });

test("a take's folder carries one mark for each camera, in the words an operator reads", () => {
  const cameras = [
    { name: "head_camera", recorded: "corrected" },
    { name: "left_wrist_camera", recorded: "as_received" },
    { name: "right_wrist_camera", recorded: "unknown" },
  ];
  assert.deepEqual(recordedMarks(entry({ cameras })), [
    { camera: "head_camera", kind: "corrected", text: "Corrected", title: "This camera's video in this take holds the corrected picture." },
    { camera: "left_wrist_camera", kind: "as_received", text: "As received", title: "This camera's video in this take holds the picture as the camera sent it." },
    {
      camera: "right_wrist_camera",
      kind: "unknown",
      text: "Not known",
      title: "Whether this camera's video was recorded corrected cannot be told from the take's records.",
    },
  ]);
});

test("a take with one camera has one mark, and a take that holds no video has none", () => {
  assert.deepEqual(
    recordedMarks(entry({ cameras: [{ name: "head_camera", recorded: "as_received" }] })).map((mark) => [mark.camera, mark.text]),
    [["head_camera", "As received"]],
  );
  assert.deepEqual(recordedMarks(entry({ cameras: [] })), []);
});

test("a camera's video inside a take carries its own mark, without the camera's name again", () => {
  const video = { name: "head_camera.mp4", is_dir: false, size: 5, mtime: 0 };
  assert.deepEqual(
    recordedMarks({ ...video, recorded: "corrected" }).map((mark) => [mark.camera, mark.text]),
    [[null, "Corrected"]],
  );
  assert.deepEqual(
    recordedMarks({ ...video, recorded: "as_received" }).map((mark) => [mark.camera, mark.text]),
    [[null, "As received"]],
  );
});

test("an entry the backend says nothing of has no mark, whatever it is named", () => {
  assert.deepEqual(recordedMarks(entry({})), []);
  assert.deepEqual(recordedMarks({ name: "head_camera.mp4", is_dir: false, size: 5, mtime: 0 }), []);
  assert.deepEqual(recordedMarks({ name: "rectification.json", is_dir: false, size: 5, mtime: 0 }), []);
});

test("an answer that is not one of the three is not known, and never corrected", () => {
  for (const recorded of [true, "Corrected", "rectified", null, 1, {}]) {
    assert.equal(recordedMarks(entry({ cameras: [{ name: "head_camera", recorded }] }))[0].kind, "unknown");
    assert.equal(recordedMarks({ name: "head_camera.mp4", is_dir: false, size: 5, mtime: 0, recorded })[0].text, "Not known");
  }
  // A camera the reply does not name is not drawn at all.
  assert.deepEqual(recordedMarks(entry({ cameras: [null, { recorded: "corrected" }] })), []);
});
