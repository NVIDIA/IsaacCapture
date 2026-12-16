// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** How a frame is fitted into its room, magnified and moved, and which image pixel lies under a place on screen. */
import { describe, expect, it } from "vitest";
import { MAX_ZOOM, fittedView, heldView, imagePointAt, panned, pictureBox, pixelScale, wheelFactor, zoomWords, zoomedAbout, type Extent, type PictureView } from "./glovePictureView";

const IMAGE: [number, number] = [640, 480];
/** Wider than the frame's shape, so a fitted frame has bars at its sides. */
const WIDE: Extent = { width: 1000, height: 600 };
/** Taller than the frame's shape, so a fitted frame has bars above and below. */
const TALL: Extent = { width: 400, height: 900 };

/** Where the middle of an image pixel is drawn in the room at a view. */
function onScreen(pixel: [number, number], room: Extent, view: PictureView): [number, number] {
  const box = pictureBox(room, IMAGE, view);
  return [box.left + ((pixel[0] + 0.5) / IMAGE[0]) * box.width, box.top + ((pixel[1] + 0.5) / IMAGE[1]) * box.height];
}

describe("a frame fitted whole", () => {
  it("is as large as the room allows and letterboxed evenly on the side that has room over", () => {
    // 600 high bounds it: 1.25 screen pixels a pixel, 800 wide, with 100 at either side.
    expect(pictureBox(WIDE, IMAGE, fittedView(IMAGE))).toEqual({ left: 100, top: 0, width: 800, height: 600 });
    // 400 wide bounds it: 0.625 a pixel, 300 high, with 300 above and below.
    expect(pictureBox(TALL, IMAGE, fittedView(IMAGE))).toEqual({ left: 0, top: 300, width: 400, height: 300 });
    expect(pixelScale(WIDE, IMAGE, 1)).toBe(1.25);
    expect(pixelScale(TALL, IMAGE, 2)).toBe(1.25);
  });

  it("has the frame's middle as its centre, half a pixel before the middle of the pixel past it", () => {
    expect(fittedView(IMAGE)).toEqual({ zoom: 1, centre: [319.5, 239.5] });
    expect(fittedView([5, 3]).centre).toEqual([2, 1]);
  });
});

describe("the image pixel under a place on screen", () => {
  const views: PictureView[] = [fittedView(IMAGE), { zoom: 1.5, centre: [100, 400] }, { zoom: 2.5, centre: [612.25, 31.75] }, { zoom: 4, centre: [320, 240] }, { zoom: MAX_ZOOM, centre: [3, 477] }, { zoom: MAX_ZOOM, centre: [639, 0] }];
  const pixels: Array<[number, number]> = [
    [0, 0],
    [639, 479],
    [320, 240],
    [17, 401],
    [601, 33],
  ];

  it.each([
    ["a room wider than the frame", WIDE],
    ["a room taller than the frame", TALL],
    ["a room of the frame's own shape", { width: 320, height: 240 }],
    ["a room whose size is no whole number", { width: 913.5, height: 517.25 }],
  ])("is the pixel drawn there, at every zoom and wherever the frame was moved to, in %s", (_name, room) => {
    for (const view of views) {
      for (const pixel of pixels) {
        // The middle of a pixel on screen is that pixel's whole number, to far below a tenth of a pixel.
        const [x, y] = onScreen(pixel, room, view);
        const [u, v] = imagePointAt(x, y, room, IMAGE, view);
        expect(u).toBeCloseTo(pixel[0], 9);
        expect(v).toBeCloseTo(pixel[1], 9);
      }
    }
  });

  it("runs from half a pixel before the first pixel's middle at the frame's corner to half a pixel past the last one's", () => {
    for (const view of views) {
      const box = pictureBox(WIDE, IMAGE, view);
      const [left, top] = imagePointAt(box.left, box.top, WIDE, IMAGE, view);
      const [right, bottom] = imagePointAt(box.left + box.width, box.top + box.height, WIDE, IMAGE, view);
      expect([left, top, right, bottom].map((value) => Math.round(value * 1e6) / 1e6)).toEqual([-0.5, -0.5, 639.5, 479.5]);
    }
  });

  it("is outside the frame for a place in the bars beside a fitted frame", () => {
    expect(imagePointAt(50, 300, WIDE, IMAGE, fittedView(IMAGE))[0]).toBeLessThan(-0.5);
    expect(imagePointAt(950, 300, WIDE, IMAGE, fittedView(IMAGE))[0]).toBeGreaterThan(639.5);
  });
});

describe("a view as it can be shown", () => {
  it("keeps its zoom between fitted and the most there is, and takes a zoom that is no number as fitted", () => {
    expect(heldView({ zoom: 0.3, centre: [0, 0] }, WIDE, IMAGE).zoom).toBe(1);
    expect(heldView({ zoom: 50, centre: [0, 0] }, WIDE, IMAGE).zoom).toBe(MAX_ZOOM);
    expect(heldView({ zoom: Number.NaN, centre: [0, 0] }, WIDE, IMAGE).zoom).toBe(1);
    expect(MAX_ZOOM).toBe(8);
  });

  it("centres the frame along a side where it is no larger than the room, wherever the view's centre is", () => {
    expect(heldView({ zoom: 1, centre: [0, 0] }, WIDE, IMAGE)).toEqual(fittedView(IMAGE));
    // At 1.2 the frame is 960 by 720 in a room 1000 by 600: free down the room, still centred across it.
    const held = heldView({ zoom: 1.2, centre: [0, 100] }, WIDE, IMAGE);
    expect(held.centre[0]).toBe(319.5);
    const box = pictureBox(WIDE, IMAGE, held);
    expect(box.left).toBeCloseTo(20);
    expect(box.width).toBeCloseTo(960);
  });

  it("never pulls a magnified frame away from an edge of the room it can cover", () => {
    for (const centre of [
      [-500, -500],
      [5000, 5000],
      [-500, 5000],
    ] as Array<[number, number]>) {
      const box = pictureBox(WIDE, IMAGE, { zoom: 3, centre });
      expect(box.left).toBeLessThanOrEqual(1e-9);
      expect(box.top).toBeLessThanOrEqual(1e-9);
      expect(box.left + box.width).toBeGreaterThanOrEqual(WIDE.width - 1e-9);
      expect(box.top + box.height).toBeGreaterThanOrEqual(WIDE.height - 1e-9);
    }
    // Pulled as far as it goes toward the top left, the frame's corner is the room's corner.
    const corner = pictureBox(WIDE, IMAGE, { zoom: 3, centre: [-500, -500] });
    expect(corner.left).toBeCloseTo(0, 9);
    expect(corner.top).toBeCloseTo(0, 9);
  });
});

describe("magnifying", () => {
  it("keeps the pixel under the pointer under the pointer", () => {
    // Near enough the middle that no edge of the frame comes into the room on the way.
    const at = { x: 560, y: 330 };
    let view = fittedView(IMAGE);
    const under = imagePointAt(at.x, at.y, WIDE, IMAGE, view);
    for (const factor of [1.5, 1.5, 2, 0.8, 1.3]) {
      view = zoomedAbout(view, factor, WIDE, IMAGE, at);
      const now = imagePointAt(at.x, at.y, WIDE, IMAGE, view);
      expect(now[0]).toBeCloseTo(under[0], 9);
      expect(now[1]).toBeCloseTo(under[1], 9);
    }
    expect(view.zoom).toBeCloseTo(1.5 * 1.5 * 2 * 0.8 * 1.3);
  });

  it("is about the middle of the room when no place is given", () => {
    const view = zoomedAbout({ zoom: 2, centre: [200, 150] }, 2, WIDE, IMAGE);
    expect(view.zoom).toBe(4);
    expect(view.centre[0]).toBeCloseTo(200);
    expect(view.centre[1]).toBeCloseTo(150);
  });

  it("stops at the most and at fitted, where the frame is whole again whatever it was magnified about", () => {
    expect(zoomedAbout({ zoom: 6, centre: [320, 240] }, 4, WIDE, IMAGE).zoom).toBe(MAX_ZOOM);
    const back = zoomedAbout({ zoom: 1.2, centre: [10, 10] }, 0.1, WIDE, IMAGE, { x: 5, y: 5 });
    expect(back).toEqual(fittedView(IMAGE));
  });

  it("gives up the pixel under the pointer only where keeping it would pull the frame off the room's edge", () => {
    // Magnified about the room's top left corner, in the bar beside a fitted frame: the frame's corner comes to the room's.
    const view = zoomedAbout(fittedView(IMAGE), 4, WIDE, IMAGE, { x: 0, y: 0 });
    const box = pictureBox(WIDE, IMAGE, view);
    expect(box.left).toBeCloseTo(0);
    expect(box.top).toBeCloseTo(0);
  });
});

describe("moving a magnified frame", () => {
  it("follows the drag by as many screen pixels, and stops at the frame's edge", () => {
    const from: PictureView = { zoom: 4, centre: [320, 240] };
    const before = pictureBox(WIDE, IMAGE, from);
    const after = pictureBox(WIDE, IMAGE, panned(from, 120, -45, WIDE, IMAGE));
    expect(after.left - before.left).toBeCloseTo(120);
    expect(after.top - before.top).toBeCloseTo(-45);
    const far = pictureBox(WIDE, IMAGE, panned(from, 100000, 100000, WIDE, IMAGE));
    expect(far.left).toBeCloseTo(0, 9);
    expect(far.top).toBeCloseTo(0, 9);
  });

  it("moves a fitted frame nowhere", () => {
    expect(panned(fittedView(IMAGE), 300, 200, WIDE, IMAGE)).toEqual(fittedView(IMAGE));
  });
});

describe("the wheel", () => {
  it("magnifies when turned up and shows less when turned down, by the same share either way", () => {
    expect(wheelFactor(-100, 0)).toBeGreaterThan(1);
    expect(wheelFactor(100, 0)).toBeLessThan(1);
    expect(wheelFactor(-100, 0) * wheelFactor(100, 0)).toBeCloseTo(1);
    expect(wheelFactor(0, 0)).toBe(1);
  });

  it("counts a line as sixteen pixels and a page as four hundred", () => {
    expect(wheelFactor(-3, 1)).toBeCloseTo(wheelFactor(-48, 0));
    expect(wheelFactor(1, 2)).toBeCloseTo(wheelFactor(400, 0));
  });
});

describe("a magnification in words", () => {
  it("is a whole percentage of fitted", () => {
    expect(zoomWords(1)).toBe("100%");
    expect(zoomWords(2.254)).toBe("225%");
    expect(zoomWords(MAX_ZOOM)).toBe("800%");
  });
});
