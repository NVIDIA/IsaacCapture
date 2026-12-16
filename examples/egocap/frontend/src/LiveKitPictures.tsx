// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The live pictures the Station tab shows of the run's cameras, received over LiveKit.
 *
 * It joins the room once, for as long as it is mounted, beside the recording screen's own connection: each viewer
 * token carries an identity of its own, so neither displaces the other. This connection receives video and sends
 * nothing: no media, and no clock exchange with the publisher either, since no latency is shown here. Mount it
 * only while pictures are on screen.
 */
import type { ReactNode } from "react";
import { NO_PICTURE_NOTE, type RenderPicture } from "./CameraAssignment";
import type { LiveKitStreamDescriptor } from "./captureProtocol";
import { LiveKitCameraTile } from "./LiveKitCameraTile";
import { useLiveKitPreview } from "./useLiveKitPreview";

export interface LiveKitPicturesProps {
  /** The LiveKit streams the capture session offers; each is named after the camera it shows. With none, no room is joined. */
  streams: LiveKitStreamDescriptor[];
  /** Whether the children place the line that says why the video cannot be had, which they are then handed. By
   * default it is drawn above them. A caller whose pictures sit inside a panel of its own places it there, so that
   * the line belongs to what the panel brings into view. */
  placesNotice?: boolean;
  /** Draws what needs the pictures, with the function that draws one camera's and, for a caller that places it, the
   * line that says why the video cannot be had (null while it can). */
  children: (renderPicture: RenderPicture, notice: ReactNode) => ReactNode;
}

/** Receive the offered streams once and hand the children a way to draw any camera's picture from them. */
export function LiveKitPictures({ streams, placesNotice = false, children }: LiveKitPicturesProps) {
  // The clock exchange serves the recording screen's latency figure; here it would only be a message a second to the camera host.
  const preview = useLiveKitPreview(streams, { clockSync: false });
  /** The live tile of the stream named after the camera, or words where the session offers no such stream. */
  const renderPicture: RenderPicture = (camera, large) => {
    const tile = preview.tiles.find((candidate) => candidate.name === camera);
    if (tile === undefined) return <p className="camera-picture-none">{NO_PICTURE_NOTE}</p>;
    return <LiveKitCameraTile name={tile.name} track={tile.track} phase={preview.phase} primary={large} />;
  };
  // Each picture says only that it is disconnected; why the video cannot be had is said once, in words.
  const notice = preview.phase === "error" && preview.message !== null ? <p className="settings-note tone-warning camera-pictures-note">Live pictures unavailable: {preview.message}</p> : null;
  return (
    <>
      {!placesNotice && notice}
      {children(renderPicture, placesNotice ? notice : null)}
    </>
  );
}
