# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Optional overlays for a completed three-stage EgoHand clip."""

from contextlib import closing
from itertools import repeat

import numpy as np

from inference import video_io
from inference.preprocessing.crop import crop_uint8
from inference.visualization import overlay


class _OverlayFrames:
    """Each traversal owns its decoder; bbox and full-image rendering overlap."""

    def __init__(self, clip, boxes=None):
        self.request = clip.request
        self.count = len(clip.image_ids)
        self.boxes = boxes

    def __len__(self):
        return self.count

    def _source(self):
        if self.request.frames is not None:
            yield from self.request.frames
            return
        with closing(
            video_io.read_video_frames_batched(
                str(self.request.video), batch_size=1, max_frames=self.count
            )
        ) as batches:
            for batch in batches:
                for _, frame in batch:
                    yield frame

    def __iter__(self):
        # Stage 1 may have stopped at --max_seconds, even with pre-decoded input.
        with closing(self._source()) as frames:
            for i in range(self.count):
                frame = next(frames, None)
                if frame is None:
                    raise RuntimeError(
                        f"{self.request.video}: overlay decoded {i} frames, "
                        f"expected {self.count}"
                    )
                if self.boxes is not None:
                    box = self.boxes[i]
                    frame = None if box is None else crop_uint8(frame, box)
                yield frame


def render_prepared_clip(clip, results_per_hand, predictor, config):
    """Render source-frame overlays after Stage 3 has finalized and saved results."""
    if not (config.save_images or config.save_videos):
        return

    ids = clip.image_ids
    camera = clip.intrinsics_per_image[ids[0]]
    pinhole = getattr(camera, "model_name", "PINHOLE") == "PINHOLE"
    no_mesh = config.no_mesh or not pinhole
    save_crops = (
        config.save_crop_overlays and not config.use_perspective_cropping and pinhole
    )
    results, boxes, faces, crops = {}, {}, {}, {}
    for hand in config.hands:
        by_id = results_per_hand.get(hand, {})
        results[hand] = [
            {**r, "pred_cam_t": r["transl"], "hand_poses": r["poses"]}
            if (r := by_id.get(fid)) is not None
            else None
            for fid in ids
        ]
        boxes[hand] = [clip.bboxes_per_image.get(fid, {}).get(hand) for fid in ids]
        if not no_mesh or save_crops:
            f = predictor.model.soma_hand.faces(hand)
            faces[hand] = f.cpu().numpy() if hasattr(f, "cpu") else np.asarray(f)
        if save_crops:
            # Results are already in source-camera coordinates, including right hands.
            crops[hand] = (
                _OverlayFrames(clip, boxes[hand]),
                boxes[hand],
                repeat(getattr(camera, "K", camera), len(ids)),
            )

    overlay.render_clip(
        out_dir=clip.out_dir,
        frames=_OverlayFrames(clip),
        frame_names=ids,
        results_per_hand=results,
        crops_per_hand=crops,
        bbx_per_hand=boxes,
        faces_by_hand=faces,
        hands=config.hands,
        W=clip.width,
        H=clip.height,
        camera_fullimg=camera,
        fps=clip.fps,
        mesh_color=(1.0, 1.0, 0.9),
        save_images=config.save_images,
        save_videos=config.save_videos,
        draw_skeleton=config.draw_skeleton,
        no_mesh=no_mesh,
        save_crop_overlays=save_crops,
    )
