// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The selected cameras' LiveKit preview tiles. Extracted from App.tsx into its own module;
 * App mounts this once as the one generic camera display -- the Ego Capture UI
 * recording panel (RecordingPanel.tsx) does not render its own copy.
 */

import type { CSSProperties } from "react";
import { liveKitStreams } from "./captureProtocol";
import type { PreviewSnapshot } from "./captureProtocol";
import { LiveKitCameraTile } from "./LiveKitCameraTile";
import { useLiveKitSightReports } from "./livekitSightings";
import { useStreamCorrections } from "./streamCorrection";
import { useLiveKitPreview } from "./useLiveKitPreview";

/** The responsive grid of selected cameras' preview tiles, or a quiet
 * empty note when none are selected. */
export function CameraGrid({
  snapshot,
  cameraRoles = null,
  controlToken = null,
}: {
  snapshot: PreviewSnapshot | null;
  /** The assigned ego camera owns the primary tile when it is available. */
  cameraRoles?: Record<string, string | null> | null;
  /** The run's control token; with it the page tells the backend what its preview receives of each LiveKit camera. */
  controlToken?: string | null;
}) {
  // Each LiveKit tile has its own connection and readiness.
  const livekit = useLiveKitPreview(liveKitStreams(snapshot?.started));
  // The backend is in the room only during a take or a live calibration check, so the station checklist learns
  // from this page whether each LiveKit camera's frames are arriving.
  const noteSight = useLiveKitSightReports(controlToken);
  // Only a camera the bridge carries can be corrected, so nothing is asked on a page that shows none.
  const corrections = useStreamCorrections(controlToken, livekit.tiles.length > 0 ? (snapshot?.backend_instance_id ?? null) : null);
  const livekitShown = livekit.tiles.length > 0 || livekit.phase === "error";
  if (!livekitShown) {
    return (
      <section className="camera-grid">
        <h2 className="group-label">Cameras</h2>
        <p className="empty-note">No cameras selected.</p>
      </section>
    );
  }
  // Every head camera is a main view of equal size; any other camera (a wrist camera) stacks smaller beside
  // them. With no more than one named head, the main view is the assigned ego camera, else the one named
  // head, else the first tile.
  const isHeadTile = (name: string): boolean => /head/i.test(name);
  const headTiles = livekit.tiles.filter((tile) => isHeadTile(tile.name)).length;
  const equalHeads = headTiles >= 2;
  const liveKitEgoIndex = livekit.tiles.findIndex((tile) => tile.name === cameraRoles?.ego);
  const liveKitHeadIndex = livekit.tiles.findIndex((tile) => isHeadTile(tile.name));
  const liveKitPrimaryIndex = liveKitEgoIndex !== -1 ? liveKitEgoIndex : liveKitHeadIndex === -1 ? 0 : liveKitHeadIndex;
  const sideTiles = livekit.tiles.length - headTiles;
  const tileCount = livekit.tiles.length;
  // Beyond four tiles the side column gets a row for each tile beside the main view, so none falls outside
  // the rows the grid has: a station may bridge more cameras than it has camera roles.
  const manyTiles = tileCount > 4;
  const gridClass = equalHeads
    ? `camera-grid-items--heads${sideTiles === 0 ? " camera-grid-items--heads-only" : ""}`
    : `camera-grid-items--n${Math.min(tileCount, 4)}${manyTiles ? " camera-grid-items--many" : ""}`;
  const gridStyle = equalHeads
    ? ({ "--head-count": headTiles, "--side-count": Math.max(sideTiles, 1) } as CSSProperties)
    : manyTiles
      ? ({ "--side-count": tileCount - 1 } as CSSProperties)
      : undefined;
  return (
    <section className="camera-grid">
      <h2 className="group-label">Cameras</h2>
      {livekit.phase === "error" && livekit.message !== null && (
        <p className="empty-note">LiveKit preview unavailable: {livekit.message}</p>
      )}
      <div className={`camera-grid-items ${gridClass}`} style={gridStyle}>
        {livekit.tiles.map((tile, index) => (
          <LiveKitCameraTile
            key={`livekit-${tile.name}`}
            name={tile.name}
            track={tile.track}
            phase={livekit.phase}
            clock={livekit.clock}
            basis={tile.basis}
            onSight={(sight) => noteSight(tile.name, sight)}
            corrected={corrections[tile.name] ?? null}
            // A main view is every head camera when there are several, otherwise the one chosen above.
            primary={equalHeads ? isHeadTile(tile.name) : index === liveKitPrimaryIndex}
          />
        ))}
      </div>
    </section>
  );
}
