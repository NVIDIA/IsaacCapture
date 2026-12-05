// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * How the controller–glove offset tool shows a frame in the room it has: fitted whole and letterboxed, or
 * magnified about a point and moved. One function says where the picture's box lies for a view, and the page
 * both lays the picture out with it and turns a pointer position into an image pixel with it, so a click lands
 * on the pixel that is drawn under it at any magnification.
 *
 * Positions in the frame are image pixels as the backend counts them (see `PICTURE_CORNER_PX`); positions on
 * screen are CSS pixels from the viewport's top left corner.
 */
import { PICTURE_CORNER_PX, type PixelPoint } from "./gloveOffsetApi";

/** How a frame is shown in its viewport. */
export interface PictureView {
  /** How many times larger than fitted whole into the viewport the frame is shown; 1 is fitted. */
  zoom: number;
  /** The image pixel shown in the middle of the viewport, where the frame is larger than the viewport. */
  centre: PixelPoint;
}

/** A width and a height, on screen or of an image. */
export interface Extent {
  /** Across. */
  width: number;
  /** Down. */
  height: number;
}

/** A box on screen, from the viewport's corner. */
export interface ViewBox extends Extent {
  /** Its left edge. */
  left: number;
  /** Its top edge. */
  top: number;
}

/** The most a frame is magnified over fitted: a fingertip a few pixels across then fills a thumbnail. */
export const MAX_ZOOM = 8;
/** What one press of a zoom button or key multiplies the magnification by. */
export const ZOOM_STEP = 1.5;
/** How much of the viewport one press of a key moves a magnified frame by. */
export const PAN_STEP = 0.2;
/** How fast the wheel magnifies: the magnification doubles about every 460 pixels of scroll. */
const WHEEL_RATE = 0.0015;

/** The view that shows a frame whole. */
export function fittedView(imageSizeWh: readonly [number, number]): PictureView {
  return { zoom: 1, centre: [PICTURE_CORNER_PX + imageSizeWh[0] / 2, PICTURE_CORNER_PX + imageSizeWh[1] / 2] };
}

/** How many screen pixels one image pixel takes at a view: fitted whole at a zoom of 1, whichever side that binds. */
export function pixelScale(viewport: Extent, imageSizeWh: readonly [number, number], zoom: number): number {
  return Math.min(viewport.width / imageSizeWh[0], viewport.height / imageSizeWh[1]) * zoom;
}

/**
 * A view as it can be shown: its zoom between fitted and `MAX_ZOOM`, and its centre moved so that the frame is
 * never pulled away from an edge of the viewport it could cover. Along a side where the frame is no larger than
 * the viewport the centre is the frame's own, which letterboxes it evenly.
 */
export function heldView(view: PictureView, viewport: Extent, imageSizeWh: readonly [number, number]): PictureView {
  const zoom = Math.min(MAX_ZOOM, Math.max(1, Number.isFinite(view.zoom) ? view.zoom : 1));
  const scale = pixelScale(viewport, imageSizeWh, zoom);
  const fitted = fittedView(imageSizeWh).centre;
  /** The centre along one side: free while the frame overhangs the viewport, by no more than the overhang. */
  const along = (centre: number, middle: number, image: number, room: number) => {
    const slack = (image * scale - room) / (2 * scale);
    return slack > 0 ? Math.min(middle + slack, Math.max(middle - slack, centre)) : middle;
  };
  return { zoom, centre: [along(view.centre[0], fitted[0], imageSizeWh[0], viewport.width), along(view.centre[1], fitted[1], imageSizeWh[1], viewport.height)] };
}

/** Where a frame's box lies in its viewport at a view; the view is held to what can be shown first. */
export function pictureBox(viewport: Extent, imageSizeWh: readonly [number, number], view: PictureView): ViewBox {
  const shown = heldView(view, viewport, imageSizeWh);
  const scale = pixelScale(viewport, imageSizeWh, shown.zoom);
  return {
    // The centre pixel's middle sits in the middle of the viewport; the frame's corner is half a pixel before pixel 0.
    left: viewport.width / 2 - (shown.centre[0] - PICTURE_CORNER_PX) * scale,
    top: viewport.height / 2 - (shown.centre[1] - PICTURE_CORNER_PX) * scale,
    width: imageSizeWh[0] * scale,
    height: imageSizeWh[1] * scale,
  };
}

/** The image pixel under a position in the viewport, not rounded. */
export function imagePointAt(x: number, y: number, viewport: Extent, imageSizeWh: readonly [number, number], view: PictureView): PixelPoint {
  const box = pictureBox(viewport, imageSizeWh, view);
  return [PICTURE_CORNER_PX + ((x - box.left) / box.width) * imageSizeWh[0], PICTURE_CORNER_PX + ((y - box.top) / box.height) * imageSizeWh[1]];
}

/**
 * A view magnified by `factor` about a position in the viewport: the image pixel under that position stays under
 * it, as far as the frame's edges allow. With no position, about the middle of the viewport.
 */
export function zoomedAbout(view: PictureView, factor: number, viewport: Extent, imageSizeWh: readonly [number, number], at?: { x: number; y: number }): PictureView {
  const from = heldView(view, viewport, imageSizeWh);
  const zoom = Math.min(MAX_ZOOM, Math.max(1, from.zoom * factor));
  const [x, y] = at === undefined ? [viewport.width / 2, viewport.height / 2] : [at.x, at.y];
  const under = imagePointAt(x, y, viewport, imageSizeWh, from);
  const scale = pixelScale(viewport, imageSizeWh, zoom);
  // The centre that puts `under` back at the same place: it is that far from the viewport's middle, in image pixels.
  const centre: PixelPoint = [under[0] - (x - viewport.width / 2) / scale, under[1] - (y - viewport.height / 2) / scale];
  return heldView({ zoom, centre }, viewport, imageSizeWh);
}

/** A view moved so that the frame follows a drag across the screen by `dx` and `dy` screen pixels. */
export function panned(view: PictureView, dx: number, dy: number, viewport: Extent, imageSizeWh: readonly [number, number]): PictureView {
  const from = heldView(view, viewport, imageSizeWh);
  const scale = pixelScale(viewport, imageSizeWh, from.zoom);
  return heldView({ zoom: from.zoom, centre: [from.centre[0] - dx / scale, from.centre[1] - dy / scale] }, viewport, imageSizeWh);
}

/** What a turn of the wheel multiplies the magnification by: up magnifies. Lines and pages count as many pixels. */
export function wheelFactor(deltaY: number, deltaMode: number): number {
  const pixels = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * 400 : deltaY;
  return Math.exp(-pixels * WHEEL_RATE);
}

/** A magnification as the page says it: "100%" fitted. */
export function zoomWords(zoom: number): string {
  return `${Math.round(zoom * 100)}%`;
}
