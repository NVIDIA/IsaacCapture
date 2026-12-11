/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  CanvasTexture,
  LinearFilter,
  Mesh,
  MeshBasicMaterial,
  PlaneGeometry,
  SRGBColorSpace,
  type Object3D,
} from 'three';

import type { LayoutNode } from './layout/index.js';
import { createLeafLayoutNode } from './layout/index.js';
import { Node } from './Node.js';
import { RENDER_ORDER_DECORATION } from './render/renderOrder.js';
import type { CanvasSurfaceParams } from './types.js';

/** `CanvasSurfaceParams`' displayed-size default when neither `width` nor `height` is given — same rough scale as `Icon`'s own `DEFAULT_ICON_SIZE`, for the same "reads as roughly one line of text" reasoning. */
const DEFAULT_CANVAS_SURFACE_SIZE = 0.2;

/** `CanvasSurfaceParams`' backing-store resolution default, per axis, when omitted — big enough for legible small text/gauge strokes at typical panel-HUD scale, small enough that a HUD nobody looks at closely doesn't burn more raster/upload cost than it needs to. Deliberately *not* derived from `width`/`height` (meters) — see the class doc comment for why displayed size and pixel resolution are independent knobs here, unlike most of this library's other size-driven geometry. */
const DEFAULT_CANVAS_RESOLUTION = 256;

/**
 * A live-drawable 2D surface: this node creates and owns an off-DOM
 * `HTMLCanvasElement` + `CanvasRenderingContext2D`, wraps it in a
 * `THREE.CanvasTexture`, and displays it as a single textured quad — the
 * `Icon` pattern (unbatched `Mesh` + `PlaneGeometry` + `MeshBasicMaterial`,
 * built once, a leaf in layout), except the texture's *pixels* come from
 * whatever the app draws into `.context` afterward, not a pre-registered
 * static image.
 *
 * **Why the node owns the canvas, not the app.** An app-supplied canvas
 * would need this node to track two independently-changing things: this
 * node's own displayed `width`/`height` (meters, driven by layout) and the
 * canvas's pixel dimensions (driven by whatever the app resized it to,
 * whenever). A HUD/gauge/graph overwhelmingly wants a *fixed* pixel
 * resolution regardless of how big it's displayed or how often its parent
 * `Container` re-`render()`s — re-creating (or even just re-sizing, which
 * clears) a canvas on every layout pass would be wasteful and would lose
 * whatever was drawn. So resolution (`resolutionWidth`/`resolutionHeight`,
 * pixels) and displayed size (`width`/`height`, meters) are two independent,
 * construction-time-only knobs: displayed size feeds this node's plane
 * geometry and its parent's layout, same as `Icon`; resolution feeds the
 * canvas's own backing store. Neither is resizable after construction —
 * exactly like `Icon`'s own fixed `width`/`height` — so there's no "resize"
 * code path to keep in sync with the app's own draw calls at all.
 *
 * **The update contract — read this before drawing anything.** Drawing into
 * `.context` (`fillRect`, `drawImage`, whatever) only touches the CPU-side
 * canvas backing store; it does **not** by itself touch the GPU texture this
 * node actually renders. You must call `.update()` yourself, exactly once,
 * after you finish a batch of drawing — there is no automatic per-frame
 * redraw, and deliberately so:
 *
 * Setting `texture.needsUpdate = true` isn't a cheap flag flip: it makes three.js re-upload the
 * whole canvas to the GPU, and in Chromium that upload shares a GPU-process thread with the main
 * render flush. Doing it every frame whether or not the content changed measurably stalls
 * rendering on a headset. So this class makes an explicit `.update()` the *only* way to trigger
 * an upload. An app updates a HUD's numbers on a cadence it already controls (once a second,
 * once per N frames, on a `setInterval`) and calls `.update()` right after, not from inside its
 * per-frame render callback.
 *
 * @category Nodes
 */
export class CanvasSurface extends Node {
  /** The params this surface was constructed with. */
  readonly params: CanvasSurfaceParams;
  /** The off-DOM canvas this node owns — draw into `.context` (below), not this directly. Exposed mainly so `.context.canvas.width`/`.height` (the actual resolution) is easy to read back without this class needing its own redundant getters. */
  readonly canvas: HTMLCanvasElement;
  /** The 2D drawing context the app draws into. Reading/writing pixels here never touches the GPU by itself — see the class doc comment's update contract. */
  readonly context: CanvasRenderingContext2D;
  private readonly texture: CanvasTexture;
  private readonly mesh: Mesh;

  constructor(parent: Object3D, params: CanvasSurfaceParams = {}) {
    super(parent);
    this.params = params;

    const width = params.width ?? DEFAULT_CANVAS_SURFACE_SIZE;
    const height = params.height ?? DEFAULT_CANVAS_SURFACE_SIZE;
    const resolutionWidth = params.resolutionWidth ?? DEFAULT_CANVAS_RESOLUTION;
    const resolutionHeight = params.resolutionHeight ?? DEFAULT_CANVAS_RESOLUTION;

    this.canvas = document.createElement('canvas');
    this.canvas.width = resolutionWidth;
    this.canvas.height = resolutionHeight;
    // Only realistically fails in an environment with no 2D canvas backend at all (e.g. a
    // headless test runner missing a canvas polyfill) — a real browser/WebXR target always has
    // one. Fail loudly rather than handing back a node whose `.context` would otherwise be
    // unusable, and detach this half-built node while doing so.
    const context = this.guard(() => {
      const found = this.canvas.getContext('2d');
      if (!found) {
        throw new Error('CanvasSurface: failed to acquire a 2D rendering context from its canvas.');
      }
      return found;
    });
    this.context = context;

    this.texture = new CanvasTexture(this.canvas);
    // Canvas-drawn content is ordinary color imagery (not e.g. a normal/data map), same as any
    // other texture this library displays — matches how three.js's own loaders default image
    // textures to sRGB since r152, and keeps this node's colors consistent with Icon's (which
    // inherits sRGB from whatever texture the app registered).
    this.texture.colorSpace = SRGBColorSpace;
    // Mipmaps deliberately disabled — a real, non-obvious per-`.update()` cost that isn't just the
    // raster upload the class doc comment above already covers. `THREE.Texture`'s own default
    // (`generateMipmaps: true`, `minFilter: LinearMipmapLinearFilter`) means every single
    // `.update()` call — not just the initial upload — regenerates the WHOLE mipmap chain: traced
    // directly in three.js's own source, both backends actually do this on every re-upload, not
    // just once (`WebGLTextures.js`'s `uploadTexture()` calls `gl.generateMipmap()` whenever
    // `textureNeedsGenerateMipmaps()` is true; `WebGPUBackend.js`'s own `updateTexture()` does the
    // same via a compute-shader mipmap pass). A HUD/gauge/graph quad is a flat, typically
    // near-1:1-pixel-scale UI element, not something that gets dramatically minified the way a
    // receding 3D object's texture would — mipmapping buys it little visual benefit while still
    // paying this real, avoidable cost on every throttled redraw. `LinearFilter` (no mip chain
    // needed) is used for `minFilter` instead of the default `LinearMipmapLinearFilter`, which
    // would otherwise sample an unpopulated mip chain incorrectly once mipmap generation is off.
    this.texture.generateMipmaps = false;
    this.texture.minFilter = LinearFilter;
    // `CanvasTexture`'s own constructor already sets `needsUpdate = true` unconditionally (it
    // needs at least one real upload to ever show anything) — that one, one-time initial upload
    // is not the per-frame regression this class's own doc comment describes. This constructor
    // deliberately does nothing further to that flag: the canvas starts out transparent black
    // (nothing has been drawn onto it yet), and every upload after this first implicit one only
    // ever happens because the app called `.update()`.

    // Same depthWrite/transparent/renderOrder reasoning as Icon.ts: canvas content may have
    // transparent pixels (an app that only partially fills its gauge), and depthWrite: false
    // avoids a transparent pixel wrongly depth-culling whatever's meant to be visible behind it.
    const material = new MeshBasicMaterial({
      map: this.texture,
      transparent: true,
      depthWrite: false,
    });
    this.mesh = new Mesh(new PlaneGeometry(width, height), material);
    this.mesh.renderOrder = RENDER_ORDER_DECORATION;
    this.object3D.add(this.mesh);
  }

  /**
   * Uploads the canvas's current pixel contents to the GPU texture this node
   * renders. Call this exactly once after a batch of drawing into
   * `.context`, never unconditionally on a per-frame cadence — see the class
   * doc comment for the measured, real perf cost of getting this wrong.
   */
  update(): void {
    this.texture.needsUpdate = true;
  }

  /**

   * `Node.toLayoutNode` — see that method's own doc comment. A fixed-size leaf, like `Icon`.

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    const width = this.params.width ?? DEFAULT_CANVAS_SURFACE_SIZE;
    const height = this.params.height ?? DEFAULT_CANVAS_SURFACE_SIZE;
    const node = createLeafLayoutNode(() => ({ width, height }));
    layoutNodeOf.set(this, node);
    return node;
  }

  /** Disposes this node's own texture/geometry/material before detaching it from the scene graph — nothing here is shared/batched with any other node, unlike e.g. `DynamicText`'s glyph batch slots. */
  override destroy(): void {
    this.texture.dispose();
    this.mesh.geometry.dispose();
    (this.mesh.material as MeshBasicMaterial).dispose();
    super.destroy();
  }
}
