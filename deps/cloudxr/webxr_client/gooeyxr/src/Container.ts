/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BoxGeometry,
  Color,
  Group,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  Plane,
  Quaternion,
  Vector3,
  type Object3D,
  type Raycaster,
} from 'three';

import { Button } from './Button.js';
import { CanvasSurface } from './CanvasSurface.js';
import { Checkbox } from './Checkbox.js';
import { DynamicText } from './DynamicText.js';
import { Icon } from './Icon.js';
import {
  COLLISION_LAYER,
  createPressHandle,
  type Interactive,
  type PressHandle,
} from './interact.js';
import { computeLayout, type LayoutNode, type LayoutStyle, type Rect } from './layout/index.js';
import { Node } from './Node.js';
import { Polygon } from './Polygon.js';
import {
  parseColor,
  findTreeRoot,
  getSharedRoundedRectBatch,
  getSharedTranslucentRoundedRectBatch,
  createRoundedRectGeometry,
  createGradedFrameGeometry,
  createRoundedRectFrameGeometry,
  setGradedFrameColors,
  type RoundedRectBatch,
  type RoundedRectSlot,
} from './render/index.js';
import { Select } from './Select.js';
import { Slider } from './Slider.js';
import { Text } from './Text.js';
import { TextBlock } from './TextBlock.js';
import type {
  ContainerParams,
  TextParams,
  TextBlockParams,
  IconParams,
  ButtonParams,
  ButtonCallbacks,
  SliderParams,
  SliderCallbacks,
  CheckboxParams,
  CheckboxCallbacks,
  SelectParams,
  SelectCallbacks,
  DynamicTextTemplate,
  PolygonParams,
  CanvasSurfaceParams,
  Align,
} from './types.js';
import { ViewSet, type ViewBuilder } from './ViewSet.js';

/**
 * 3D world space has no natural "viewport" the way a browser does — a root
 * Container is positioned by its own `position` param, not stretched to
 * fill some ambient available size. This is only ever consulted if a root
 * Container's own width/height is styled `'100%'`, which has no meaningful
 * reference to resolve against; a fixed or `'auto'` root size is the normal
 * case, so this is a defensive sentinel, not a real viewport concept.
 */
const ROOT_AVAILABLE_SIZE = 100_000;

/** `align`'s `'left'|'center'|'right'` expressed in `alignItems`/`justifyContent`'s `'start'|'center'|'end'` vocabulary. */
function alignToStartCenterEnd(align: Align): 'start' | 'center' | 'end' {
  return align === 'left' ? 'start' : align === 'right' ? 'end' : 'center';
}

/**
 * Fills in every `LayoutStyle` field `ContainerParams` leaves optional.
 * `align` (default `'center'`) sets whichever of `alignItems`/`justifyContent`
 * is actually horizontal for this container's `direction` — the cross axis
 * for `'column'`, the main axis for `'row'` — so it reads as "horizontal
 * alignment" regardless of direction. An explicit `alignItems`/
 * `justifyContent` for that same axis overrides it; the other (vertical)
 * axis keeps its own independent default of `'start'`.
 */
function toLayoutStyle(params: ContainerParams): LayoutStyle {
  const direction = params.direction ?? 'column';
  const isRow = direction === 'row';
  const align = alignToStartCenterEnd(params.align ?? 'center');

  return {
    direction,
    width: params.width ?? 'auto',
    height: params.height ?? 'auto',
    gap: params.gap ?? 0,
    // A handled Container's own effective padding is never allowed to be smaller than its own
    // border assembly's total depth (see DEFAULT_HANDLE_BORDER_WIDTH's own doc comment) — this is
    // what GUARANTEES the panel's content can never visually overlap its own border, automatically,
    // regardless of what padding the app configures (or omits), rather than relying on an app
    // author to separately, manually pick a padding value that happens to be big enough. Computed
    // from absolute (not panel-size-relative) constants specifically so this is never circular for
    // an 'auto'-sized dimension, whose own final size depends on this same padding value.
    padding: Math.max(params.padding ?? 0, params.handle ? handleReservedDepth(params) : 0),
    alignItems: params.alignItems ?? (isRow ? 'start' : align),
    justifyContent: params.justifyContent ?? (isRow ? align : 'start'),
  };
}

/** The total depth a handled Container's own border assembly reserves — see `toLayoutStyle`'s own doc comment for why this is folded directly into the effective `padding`. */
function handleReservedDepth(params: ContainerParams): number {
  const borderWidth = params.handleBorderWidth ?? DEFAULT_HANDLE_BORDER_WIDTH;
  // The faded style has no inner line to clear.
  const innerLine = params.handleStyle === 'fade' ? 0 : HANDLE_INNER_WIDTH_RATIO;
  return borderWidth * (1 + innerLine) + HANDLE_CONTENT_CLEARANCE;
}

/**
 * How far every child is nudged toward the camera (local +Z), relative to
 * its parent, each time it's positioned by layout. A fixed, unconditional
 * step applied identically at every level — nesting depth then resolves
 * itself for free through ordinary parent-child transform composition (a
 * grandchild ends up two nudges closer to the camera than its grandparent),
 * with no depth counter tracked or passed anywhere. This is what keeps a
 * Container's own fill from ever being exactly coplanar with — and
 * z-fighting against — anything nested inside it, at any depth.
 */
const CHILD_Z_STEP = 0.001;

/**
 * A `handle: true` Container's own draggable border is two concentric rounded-rect rings, not
 * one — from the panel's own outer edge inward:
 *
 * 1. **The outer band** (`handleBorderWidth` thick, flush against the panel's own edge — no gap
 *    before it). This is the real, generously-sized drag target. At rest it's a clearly visible
 *    dark grey (`handleColor`) — an obvious, discoverable "this is clickable/draggable"
 *    affordance, not something camouflaged into invisibility — and on hover or during a drag, the
 *    ENTIRE band lights up to `handleHoverColor` as one uniform color change.
 * 2. **The inner line** (`handleBorderWidth * HANDLE_INNER_WIDTH_RATIO` thick, sitting immediately
 *    inside the outer band's own inner edge) — a thin, constant `handleInnerColor` (white by
 *    default) accent marking the boundary between the border and the panel's own content area.
 *    It never changes color; only the outer band reacts to hover/drag.
 *
 * After both rings comes `HANDLE_CONTENT_CLEARANCE` of genuinely empty padding (the panel's own
 * plain background, no border elements at all) before the panel's own content begins — enforced
 * automatically by `toLayoutStyle` bumping the effective `padding` up to cover the whole border
 * assembly's own depth whenever `handle: true`, so a panel's content can never visually overlap
 * its own border regardless of what `padding` the app itself configures.
 */
const DEFAULT_HANDLE_BORDER_WIDTH = 0.03;

/** The inner line's own thickness, as a fraction of `handleBorderWidth` (the outer band's own thickness) — see `DEFAULT_HANDLE_BORDER_WIDTH`'s own doc comment for the full two-ring design. */
const HANDLE_INNER_WIDTH_RATIO = 0.2;

/** The genuinely empty gap between the inner line's own inner edge and where a handled panel's content begins — see `DEFAULT_HANDLE_BORDER_WIDTH`'s own doc comment. A fixed absolute value, not a fraction of panel size: `toLayoutStyle` folds this into the panel's own effective padding, which would be circular for an `'auto'`-sized dimension if this scaled with the panel's own (not-yet-resolved) size. */
const HANDLE_CONTENT_CLEARANCE = 0.012;

/**
 * Positions across a faded handle's band (`0` outer edge, `1` inner edge) and how much of the ridge
 * color each carries, the rest being the panel's own fill: a slightly soft outer edge, the ridge
 * just inside it, then a smooth fade into the panel.
 */
const HANDLE_FADE_STOPS = [0, 0.2, 0.65, 1] as const;
const HANDLE_FADE_RIDGE_WEIGHTS = [0.6, 1, 0.25, 0] as const;

/** `ContainerParams.handleInnerColor`'s default — a thin, constant white line, never affected by hover/drag state (only the outer band is) — see `DEFAULT_HANDLE_BORDER_WIDTH`'s own doc comment. */
const DEFAULT_HANDLE_INNER_COLOR = '#ffffff';
/**
 * `ContainerParams.handleColor`'s default — the outer band's own resting color. Deliberately a
 * clearly visible dark grey, not the panel's own `backgroundColor` (which would blend the band
 * into total invisibility against a typically-similar-toned dark panel) — the border needs to
 * read as an obvious, clickable/draggable affordance at rest, not disappear until hovered.
 */
const DEFAULT_HANDLE_COLOR = '#3a3a3a';
/** Rays whose direction has less than this cosine with the drag plane's normal (about 5.7° from the plane) are ignored: the hit distance scales as 1/cosine, so below this a pointer jitter moves the panel by more than ~10x. */
const MIN_HANDLE_RAY_COSINE = 0.1;

/** `ContainerParams.handleHoverColor`'s default — also the color the outer band stays pinned to for the ENTIRE duration of a drag (see `Container.startHandleDrag`'s own doc comment), regardless of any transient hover state change mid-drag. */
const DEFAULT_HANDLE_HOVER_COLOR = 'yellow';

/** Horizontal distance, in meters, and remaining turn, in radians, below which yaw billboarding treats the aim as reached. */
const YAW_EPSILON = 1e-4;

/** Reused across every `refreshBatchTransforms` call to avoid allocating a fresh `Matrix4` per Container per resync — this library is not re-entrant across an async boundary, so a single module-level scratch is safe. */
const scratchMatrix = new Matrix4();

/** A handle proxy strip's thickness along Z — thin, only needs to catch a roughly head-on ray, same reasoning as every other widget's own collision proxy in this file. */
const HANDLE_PROXY_DEPTH = 0.01;

/**
 * A `handle: true` Container's own visible, draggable border: one flat
 * rounded-rectangle *ring* mesh (`createRoundedRectFrameGeometry`) around
 * its outer edge for looks — sharing the exact same corner radius as the
 * Container's own fill (`borderRadius`), so a rounded panel's handle
 * doesn't look squared-off — plus 4 plain invisible `BoxGeometry` strips
 * (top/bottom/left/right) on `COLLISION_LAYER` for hit-testing, the same
 * "real geometry for looks, cheap separate proxy for raycasting" split
 * every other widget's own collision proxy in this file already uses
 * (`Button`'s `collisionProxy`, etc.) — never the same object doing both.
 * A ring's own earcut-triangulated geometry is fine to render (it's cheap
 * and only ever built once per resize), but 4 flat boxes are simpler and
 * more predictable to raycast against than an arbitrary triangulated
 * shape, and match this file's own established proxy convention.
 */
interface HandleBorder {
  /** The outer band — the real drag target's own visual, hover/drag-reactive (see `DEFAULT_HANDLE_BORDER_WIDTH`'s own doc comment). */
  outer: Mesh;
  outerMaterial: MeshBasicMaterial;
  /** The inner line — a thin, constant accent, never repainted. `null` in the faded style, which has none. */
  inner: Mesh | null;
  /** The panel color the faded style fades into, or `null` for the solid style. */
  fadeEnd: Color | null;
  /** The size the faded ring was last built at, so an unchanged layout rebuilds nothing. */
  fadeBuilt: { width: number; height: number; radius: number } | null;
  collision: Group;
  collisionTop: Mesh;
  collisionBottom: Mesh;
  collisionLeft: Mesh;
  collisionRight: Mesh;
  /** This border's own thickness and colors — every instance can be tuned independently via `ContainerParams.handleBorderWidth`/`handleColor`/`handleHoverColor`, so these live per-`HandleBorder`, not as shared module constants. */
  borderWidth: number;
  defaultColor: Color;
  hoverColor: Color;
}

/** Builds a zero-sized `HandleBorder` at the given thickness/colors — resized to its real dimensions by `resizeHandleBorder` on the first layout pass, same "zero until first layout" convention as this file's other lazily-sized visuals. */
function createHandleBorder(
  borderWidth: number,
  defaultColor: Color,
  hoverColor: Color,
  innerColor: Color,
  fadeEnd: Color | null
): HandleBorder {
  // The faded style colors its vertices, so its material must not tint them.
  const outerMaterial = new MeshBasicMaterial(
    fadeEnd ? { vertexColors: true } : { color: defaultColor }
  );
  const outer = new Mesh(createRoundedRectFrameGeometry(0, 0, 0, borderWidth), outerMaterial);
  // Nudged in front of this Container's own background fill (at local z=0, same plane the border
  // would otherwise be coplanar with and z-fight against) — same nudge ordinary child content
  // gets via CHILD_Z_STEP. Set once: unlike width/height, this never changes across a resize.
  outer.position.z = CHILD_Z_STEP;

  let inner: Mesh | null = null;
  if (!fadeEnd) {
    inner = new Mesh(
      createRoundedRectFrameGeometry(0, 0, 0, borderWidth),
      new MeshBasicMaterial({ color: innerColor })
    );
    // Nudged one step further forward than the outer band, so the two never z-fight where their
    // footprints could coincide at a rounded corner.
    inner.position.z = CHILD_Z_STEP * 2;
  }

  const collisionMaterial = new MeshBasicMaterial();
  const collisionTop = new Mesh(new BoxGeometry(0, 0, HANDLE_PROXY_DEPTH), collisionMaterial);
  const collisionBottom = new Mesh(new BoxGeometry(0, 0, HANDLE_PROXY_DEPTH), collisionMaterial);
  const collisionLeft = new Mesh(new BoxGeometry(0, 0, HANDLE_PROXY_DEPTH), collisionMaterial);
  const collisionRight = new Mesh(new BoxGeometry(0, 0, HANDLE_PROXY_DEPTH), collisionMaterial);
  const collision = new Group();
  for (const strip of [collisionTop, collisionBottom, collisionLeft, collisionRight]) {
    strip.layers.set(COLLISION_LAYER);
    collision.add(strip);
  }

  return {
    outer,
    outerMaterial,
    inner,
    collision,
    collisionTop,
    collisionBottom,
    collisionLeft,
    collisionRight,
    fadeEnd,
    fadeBuilt: null,
    borderWidth,
    defaultColor,
    hoverColor,
  };
}

/** Whether the point (`x`, `y`), relative to the box's center, lies inside a rounded rectangle of the given size and corner radius. */
function insideRoundedRect(
  x: number,
  y: number,
  box: { width: number; height: number; radius: number }
): boolean {
  const radius = Math.min(box.radius, box.width / 2, box.height / 2);
  // Distance past the corner arcs' centers; at most zero means the straight part of an edge.
  const dx = Math.abs(x) - (box.width / 2 - radius);
  const dy = Math.abs(y) - (box.height / 2 - radius);
  if (dx <= 0 || dy <= 0) return Math.abs(x) <= box.width / 2 && Math.abs(y) <= box.height / 2;
  return dx * dx + dy * dy <= radius * radius;
}

/** The faded ring's color at each stop for the given ridge color: the ridge blended into the panel fill by each stop's weight. */
function fadeColors(border: HandleBorder, ridge: Color): Color[] {
  return HANDLE_FADE_RIDGE_WEIGHTS.map(weight =>
    new Color().copy(border.fadeEnd!).lerp(ridge, weight)
  );
}

/**
 * Resizes a `HandleBorder`'s two visible rings and its 4 collision strips to
 * frame a `width` x `height` box at the given corner `radius` — geometry
 * can't be resized in place, so each is disposed and replaced. The
 * collision strips approximate the rings' own rounded shape as a plain
 * rectangle frame (not itself rounded) — a raycaster landing in a rounded
 * corner's own missing triangle is a deliberately accepted, cosmetic-only
 * inaccuracy (a few extra hit-testable pixels right at a rounded corner),
 * not a correctness bug: hit-testing doesn't need to match the visual
 * shape pixel-for-pixel, only "close enough to feel right," which is
 * exactly the tradeoff every other widget's own box proxy in this file
 * already makes against its own (differently-shaped) real geometry.
 */
function resizeHandleBorder(
  border: HandleBorder,
  panelWidth: number,
  panelHeight: number,
  panelRadius: number,
  ridge: Color
): void {
  const borderWidth = border.borderWidth;
  const innerWidth = border.inner ? borderWidth * HANDLE_INNER_WIDTH_RATIO : 0;

  if (border.fadeEnd) {
    // The faded ring is one strip; rebuild it only when the box actually changed.
    const built = border.fadeBuilt;
    if (
      !built ||
      built.width !== panelWidth ||
      built.height !== panelHeight ||
      built.radius !== panelRadius
    ) {
      border.outer.geometry.dispose();
      border.outer.geometry = createGradedFrameGeometry(
        panelWidth,
        panelHeight,
        panelRadius,
        borderWidth,
        HANDLE_FADE_STOPS,
        fadeColors(border, ridge)
      );
      border.fadeBuilt = { width: panelWidth, height: panelHeight, radius: panelRadius };
    }
  } else if (border.inner) {
    // The outer band is flush against the panel's own outer edge — no gap before it, see
    // DEFAULT_HANDLE_BORDER_WIDTH's own doc comment for the full two-ring design.
    border.outer.geometry.dispose();
    border.outer.geometry = createRoundedRectFrameGeometry(
      panelWidth,
      panelHeight,
      panelRadius,
      borderWidth
    );

    // The inner line sits immediately inside the outer band's own inner edge — reduced by the
    // outer band's own thickness on every side, radius reduced by the same amount to stay
    // concentric with it (unlike the outer band's own radius, which is the panel's own full
    // radius, since it starts at the panel's own edge with no reduction needed).
    border.inner.geometry.dispose();
    border.inner.geometry = createRoundedRectFrameGeometry(
      Math.max(0, panelWidth - borderWidth * 2),
      Math.max(0, panelHeight - borderWidth * 2),
      Math.max(0, panelRadius - borderWidth),
      innerWidth
    );
  }

  // The hit-test region spans BOTH rings together — the entire outer band plus the inner line,
  // from the panel's own true outer edge inward — so hovering/pressing anywhere in that whole
  // visible border assembly counts as hovering/dragging the handle, not only a precise hit on
  // the thin inner line.
  const hitThickness = borderWidth + innerWidth;

  border.collisionTop.geometry.dispose();
  border.collisionTop.geometry = new BoxGeometry(panelWidth, hitThickness, HANDLE_PROXY_DEPTH);
  border.collisionTop.position.set(0, panelHeight / 2 - hitThickness / 2, 0);

  border.collisionBottom.geometry.dispose();
  border.collisionBottom.geometry = new BoxGeometry(panelWidth, hitThickness, HANDLE_PROXY_DEPTH);
  border.collisionBottom.position.set(0, -(panelHeight / 2 - hitThickness / 2), 0);

  const sideHeight = Math.max(0, panelHeight - hitThickness * 2);
  border.collisionLeft.geometry.dispose();
  border.collisionLeft.geometry = new BoxGeometry(hitThickness, sideHeight, HANDLE_PROXY_DEPTH);
  border.collisionLeft.position.set(-(panelWidth / 2 - hitThickness / 2), 0, 0);

  border.collisionRight.geometry.dispose();
  border.collisionRight.geometry = new BoxGeometry(hitThickness, sideHeight, HANDLE_PROXY_DEPTH);
  border.collisionRight.position.set(panelWidth / 2 - hitThickness / 2, 0, 0);
}

/**
 * `ContainerParams` plus one internal-only knob apps never set directly:
 * `batched: false` opts a Container's fill out of the shared
 * `RoundedRectBatch` entirely, falling back to its own individually-meshed
 * fill instead. Only used by widgets composing their own inherently
 * high-frequency-moving sub-element (currently `Slider`'s thumb) — putting
 * something that gets a fresh transform on every drag pointermove in the
 * SAME shared batch as everything else would force `BatchedMesh`'s entire
 * shared matrices/colors texture to re-upload on every one of those frames
 * (`setMatrixAt`/`setColorAt` mark the whole texture dirty, not just the
 * changed instance — confirmed directly in three.js's own source, no
 * partial-range update exists for either), for zero benefit: a lone,
 * constantly-moving instance gains nothing from being batched with static
 * content in the first place.
 *
 * @internal
 */
type InternalContainerParams = ContainerParams & { batched?: boolean };

/** A `batched: false` Container's own individually-meshed fill — the pre-batching approach, kept only for the rare case where sharing a batch is actively counterproductive (see `InternalContainerParams`'s own doc comment). */
interface UnbatchedFill {
  mesh: Mesh;
  color: Color;
  opacity: number;
  width: number;
  height: number;
  radius: number;
}

/**
 * Makes an individually-meshed fill's material blend at `opacity`: opaque (depth-written, as ever)
 * at 1, otherwise transparent and depth-tested but not depth-written, matching the translucent batch.
 */
function applyFillBlend(material: MeshBasicMaterial, opacity: number): void {
  const translucent = opacity < 1;
  // A transparent flag change needs a program/state refresh; opacity alone does not.
  if (material.transparent !== translucent) material.needsUpdate = true;
  material.transparent = translucent;
  material.depthWrite = !translucent;
  material.opacity = opacity;
}

/**
 * Computes each child's local position relative to `parentRect`, expressed
 * from both boxes' own centers (not their top-left layout corners) — every
 * node's visual is centered on its own object3D origin, so this is the
 * offset that keeps that convention consistent at every nesting level.
 * Layout space is top-left-origin with Y increasing downward; three.js
 * local space is Y-up, hence the negation on the Y axis. Also applies
 * `CHILD_Z_STEP` (see its own doc comment).
 */
function positionRelativeTo(object3D: Object3D, rect: Rect, parentRect: Rect): void {
  const childCenterX = rect.x + rect.width / 2;
  const childCenterY = rect.y + rect.height / 2;
  const parentCenterX = parentRect.x + parentRect.width / 2;
  const parentCenterY = parentRect.y + parentRect.height / 2;
  object3D.position.x = childCenterX - parentCenterX;
  object3D.position.y = -(childCenterY - parentCenterY);
  object3D.position.z = CHILD_Z_STEP;
}

/**
 * A layout box that can also carry a visual fill — both on one node, and the only
 * node kind that other content is nested inside. `addPanel` is sugar over this,
 * not a separate render primitive.
 *
 * Apps never construct a Container directly: make the root with {@link createContainer}, then
 * build the tree with the `add*` methods. Children are laid out like CSS flexbox (`direction`,
 * `gap`, `padding`, `align`...), and `render()` computes that layout. Call it once after
 * building a subtree and again after any structural change. A rendered Container must not be
 * reparented to a different top-level group (its fill belongs to the shared batch of the group it
 * was rendered under); destroy it and rebuild under the new group instead.
 *
 * @example
 * ```ts
 * const root = createContainer(scene, { position: [0, 1.4, -1], handle: true });
 * const row = root.addContainer({ direction: 'row', gap: 0.02 });
 * row.addButton('OK', { backgroundColor: '#2d6cdf', padding: 0.01 }, { onClick });
 * row.addCheckbox('Remember me');
 * root.render();
 * ```
 *
 * @category Nodes
 */
export class Container extends Node implements Interactive {
  /** The params this Container was constructed with. */
  readonly params: ContainerParams;
  private readonly children: Node[] = [];
  private readonly layoutStyle: LayoutStyle;
  private readonly batched: boolean;
  private fillSlot: RoundedRectSlot | null = null;
  private unbatchedFill: UnbatchedFill | null = null;
  private fillOpacity = 1;
  /** Whether `fillSlot` lives in the translucent batch (opacity below 1) rather than the opaque one. */
  private fillTranslucent = false;
  private readonly handleBorder: HandleBorder | null;
  private handleHovered = false;
  private handleDragging = false;
  /** The handle that currently owns this container's drag handle, or `null` when none does. */
  private pressHandle: PressHandle | null = null;
  // Scratch objects reused across every handle-drag call (fires on every pointermove while
  // dragging) — see the identical reasoning on Slider's own drag scratch fields.
  private readonly handleLastLocalPoint = new Vector3();
  private readonly handleDragPoint = new Vector3();
  private handleHasLastPoint = false;
  private readonly handleNormal = new Vector3();
  private readonly handleQuaternion = new Quaternion();
  private readonly handleOrigin = new Vector3();
  private readonly handlePlane = new Plane();
  // World-space viewer state is separate from billboardTarget, which yaw converts to parent space.
  private readonly handleViewerWorld = new Vector3();
  private readonly handleHitLocal = new Vector3();
  private handleHasViewer = false;
  private handleViewerRadius = 0;
  private handleRayDistance = 0;
  private readonly handleGrabOffsetWorld = new Vector3();
  private readonly handleCandidateWorld = new Vector3();
  private readonly lastBillboardTarget = new Vector3();
  private readonly billboardTarget = new Vector3();
  private hasBillboardTarget = false;
  /** The yaw last written by `billboard: 'yaw'`; tracked here so damping never reads pitch or roll back from the rotation. */
  private yaw = 0;
  private hasYaw = false;

  constructor(parent: Object3D, params: ContainerParams = {}) {
    super(parent);
    this.params = params;
    this.batched = (params as InternalContainerParams).batched ?? true;
    this.layoutStyle = toLayoutStyle(params);
    // Unset means "leave at the default local origin" — a root Container otherwise placed by an
    // app-controlled transform, or a nested Container positioned entirely by its parent's layout.
    if (params.position) this.object3D.position.set(...params.position);

    if (params.handle) {
      // Zero-sized until the first layout pass resizes it (see updateVisual) — only Containers
      // built with `handle: true` pay for a border frame at all.
      this.handleBorder = createHandleBorder(
        params.handleBorderWidth ?? DEFAULT_HANDLE_BORDER_WIDTH,
        parseColor(params.handleColor ?? DEFAULT_HANDLE_COLOR).color,
        parseColor(params.handleHoverColor ?? DEFAULT_HANDLE_HOVER_COLOR).color,
        parseColor(params.handleInnerColor ?? DEFAULT_HANDLE_INNER_COLOR).color,
        // The faded style fades into the panel's own fill.
        params.handleStyle === 'fade'
          ? parseColor(params.backgroundColor ?? DEFAULT_HANDLE_COLOR).color
          : null
      );
      this.object3D.add(this.handleBorder.outer, this.handleBorder.collision);
      if (this.handleBorder.inner) this.object3D.add(this.handleBorder.inner);
    } else {
      this.handleBorder = null;
    }
  }

  /**
   * Adds a nested layout box (no fill styling implied — use `addPanel` for that).
   *
   * @param params - Layout and fill params.
   * @returns The new Container.
   */
  addContainer(params: ContainerParams = {}): Container {
    return this.track(new Container(this.object3D, params));
  }

  /**
   * Adds a nested Container intended to carry a fill — sugar over `addContainer`,
   * not a second render primitive. The underlying node is identical either way.
   *
   * @param params - Layout and fill params; set `backgroundColor` to draw the fill.
   * @returns The new Container.
   */
  addPanel(params: ContainerParams = {}): Container {
    return this.addContainer(params);
  }

  /**
   * Adds a static text label.
   *
   * @param text - The label content.
   * @param params - Font size and color.
   * @returns The new Text node; set its `text` to change the content.
   * @throws If `loadFont()` has not resolved yet.
   */
  addText(text: string, params: TextParams = {}): Text {
    return this.track(new Text(this.object3D, text, params));
  }

  /**
   * Adds a wrapped, multi-line message: `text` split at explicit newlines and wrapped to
   * `params.width`, one batched `Text` row per line. See `TextBlock` for when rows are rebuilt.
   *
   * @param text - The message.
   * @param params - Maximum line width, line spacing, font size and color.
   * @returns The new TextBlock; its `container` is the node to lay out.
   * @throws If `loadFont()` has not resolved yet, or `params.width` is not positive.
   */
  addTextBlock(text: string, params: TextBlockParams): TextBlock {
    return new TextBlock(this, text, params);
  }

  /**
   * Adds a static image drawn from an icon registered with `registerIcon`.
   *
   * @param source - The name the icon was registered under.
   * @param params - Displayed size.
   * @returns The new Icon node.
   * @throws If no icon is registered under `source`.
   */
  addIcon(source: string, params: IconParams = {}): Icon {
    return this.track(new Icon(this.object3D, source, params));
  }

  /**
   * Adds a live-drawable 2D canvas surface — draw into the returned node's
   * `.context`, then call `.update()` yourself to push it to the GPU (see
   * `CanvasSurface` for why that call is never automatic).
   *
   * @param params - Displayed size and canvas resolution.
   * @returns The new CanvasSurface.
   */
  addCanvasSurface(params: CanvasSurfaceParams = {}): CanvasSurface {
    return this.track(new CanvasSurface(this.object3D, params));
  }

  /**
   * Adds a clickable Container with a label.
   *
   * @param text - The label content.
   * @param params - Layout, fill and feedback colors.
   * @param callbacks - Hover, press and click handlers.
   * @returns The new Button.
   * @throws If `loadFont()` has not resolved yet.
   */
  addButton(text: string, params: ButtonParams = {}, callbacks: ButtonCallbacks = {}): Button {
    return this.track(new Button(this.object3D, text, params, callbacks));
  }

  /**
   * Adds a label whose marked slots can change cheaply every frame, such as a counter or FPS
   * readout, or whose slots switch between a fixed set of options such as a status word. See
   * `DynamicText` for the template syntax and its restrictions.
   *
   * @param template - The label text, with `~` (digit) or `^` (alphanumeric) runs marking each
   *   changeable slot; or an array of strings and `{ choices }` parts to also declare choice slots.
   * @param params - Font size and color.
   * @returns The new DynamicText node.
   * @throws If `loadFont()` has not resolved yet.
   *
   * @example
   * ```ts
   * const frames = panel.addDynamicText('Frame: ~~~~~~'); // a number slot
   * const status = panel.addDynamicText(['State: ', { choices: ['started', 'stopped'] }]); // options
   * frames.set(0, '1204');
   * status.setOption(0, 1);
   * ```
   */
  addDynamicText(template: DynamicTextTemplate, params: TextParams = {}): DynamicText {
    return this.track(new DynamicText(this.object3D, template, params));
  }

  /**
   * Adds a slider whose value is editable by dragging a thumb.
   *
   * @param params - Range, value, size and colors.
   * @param callbacks - Called when the user changes the value.
   * @returns The new Slider.
   * @throws If `params.min` is not less than `params.max`.
   */
  addSlider(params: SliderParams, callbacks: SliderCallbacks = {}): Slider {
    return this.track(new Slider(this.object3D, params, callbacks));
  }

  /**
   * Adds a labeled toggle.
   *
   * @param label - The text shown beside the box.
   * @param params - Initial state, size and colors.
   * @param callbacks - Called when the user toggles the box.
   * @returns The new Checkbox.
   * @throws If `loadFont()` has not resolved yet.
   */
  addCheckbox(
    label: string,
    params: CheckboxParams = {},
    callbacks: CheckboxCallbacks = {}
  ): Checkbox {
    return this.track(new Checkbox(this.object3D, label, params, callbacks));
  }

  /**
   * Adds a set of named views that share this Container, such as a full, a compact and a hidden
   * body of one panel. This Container's pose, fill and drag handle never change when the view does.
   *
   * @param builders - One function per view name; each fills the (empty) body it is given.
   * @param initial - The view shown first.
   * @returns The ViewSet; call `set(name)` to switch and `rebuild()` to refill the current view.
   *
   * @example
   * ```ts
   * const views = root.addViews(
   *   {
   *     full: body => body.addText('Everything'),
   *     hidden: body => body.addButton('Show', {}, { onClick: () => views.set('full') }),
   *   },
   *   'full',
   * );
   * ```
   */
  addViews<Views extends Record<string, ViewBuilder>>(
    builders: Views,
    initial: keyof Views & string
  ): ViewSet<keyof Views & string> {
    return new ViewSet(this, builders, initial);
  }

  /**
   * Adds a column of mutually-exclusive options, always fully expanded.
   *
   * @param options - The row labels. Must not be empty.
   * @param params - Initial selection, spacing and colors.
   * @param callbacks - Called when the user picks a different row.
   * @returns The new Select.
   * @throws If `options` is empty.
   */
  addSelect(options: string[], params: SelectParams = {}, callbacks: SelectCallbacks = {}): Select {
    return this.track(new Select(this.object3D, options, params, callbacks));
  }

  /**
   * Adds a flat-filled convex polygon, positioned/sized directly from `vertices` rather than by
   * layout (see `Polygon` for the exact coordinate convention).
   *
   * @param vertices - The polygon's corners as `[x, y]` pairs.
   * @param params - Fill color and visibility.
   * @returns The new Polygon.
   */
  addPolygon(
    vertices: readonly (readonly [number, number])[],
    params: PolygonParams = {}
  ): Polygon {
    return this.track(new Polygon(this.object3D, vertices, params));
  }

  /** This container's direct children, in add order. */
  get childNodes(): readonly Node[] {
    return this.children;
  }

  /** Whether this Container currently has an allocated fill (i.e. `backgroundColor` was set and it's been laid out at least once). Introspection only. */
  get hasFill(): boolean {
    return this.fillSlot !== null || this.unbatchedFill !== null;
  }

  /** The shared batch `fillSlot` was allocated from — opaque or translucent depending on the fill's alpha. */
  private fillBatch(): RoundedRectBatch {
    return this.fillTranslucent
      ? getSharedTranslucentRoundedRectBatch(this.object3D)
      : getSharedRoundedRectBatch(this.object3D);
  }

  /** This Container's current fill color/opacity, or `null` if it has no fill. Introspection only (tests, debugging) — never part of the paint-write path. */
  getFillColor(): {
    /** The fill's current color. A copy for an unbatched fill; mutate it freely. */
    color: Color;
    /** The fill's alpha: 1 is drawn opaque, below 1 is blended over what is behind it. */
    opacity: number;
  } | null {
    if (this.fillSlot) return this.fillBatch().getColor(this.fillSlot);
    if (this.unbatchedFill) {
      return { color: this.unbatchedFill.color.clone(), opacity: this.unbatchedFill.opacity };
    }
    return null;
  }

  /** This Container's current fill size/radius, or `null` if it has no fill. Introspection only (tests, debugging). */
  getFillSize(): {
    /** The fill's width in meters. */
    width: number;
    /** The fill's height in meters. */
    height: number;
    /** The fill's corner radius in meters. */
    radius: number;
  } | null {
    if (this.fillSlot) return this.fillBatch().getShape(this.fillSlot);
    if (this.unbatchedFill) {
      const { width, height, radius } = this.unbatchedFill;
      return { width, height, radius };
    }
    return null;
  }

  /**
   * Sets the fill color in place — a paint-only write, not a rebuild — for
   * live feedback (e.g. `Button`'s hover/press state). A no-op if
   * `backgroundColor` was never set, since there's no fill to repaint.
   * Crossing between opaque and translucent (`opacity` reaching or leaving 1)
   * moves the fill to the other batch.
   *
   * @param color - The new fill color.
   * @param opacity - The new fill alpha; defaults to the current one.
   */
  setFillColor(color: Color, opacity = this.fillOpacity): void {
    if (this.fillSlot) {
      this.fillOpacity = opacity;
      // A fill's batch is fixed by whether it blends, so a change of class means a new slot.
      if (opacity < 1 !== this.fillTranslucent) {
        const { width, height, radius } = this.fillBatch().getShape(this.fillSlot);
        this.fillBatch().free(this.fillSlot);
        this.fillSlot = null;
        this.allocateFill(width, height, radius, opacity < 1);
        this.object3D.updateWorldMatrix(true, false);
        this.writeFillTransform();
      }
      this.fillBatch().setColor(this.fillSlot!, color, opacity);
    } else if (this.unbatchedFill) {
      const material = this.unbatchedFill.mesh.material as MeshBasicMaterial;
      material.color.copy(color);
      applyFillBlend(material, opacity);
      this.unbatchedFill.color.copy(color);
      this.unbatchedFill.opacity = opacity;
      // Shared with the batched path so a later setFillColor(color) with no alpha keeps this one.
      this.fillOpacity = opacity;
    }
  }

  /**
   * Orients every billboarded Container in this subtree toward `camera`. Call it once per frame
   * (`createGooeyInput(...).update` and `attachInteraction(...).update` already do); this library
   * owns no render loop.
   *
   * - `billboard: true` is a full look-at: the Container snaps to face the camera, pitch included.
   *   A no-op while the camera's world position has not moved.
   * - `billboard: 'yaw'` turns about the parent's Y axis only, so the panel stays upright. It
   *   writes only `rotation.y`; pitch and roll are never touched, and the position (including a
   *   dragged one) is never reset. With `billboardDamping` set and a `deltaSeconds` supplied, the
   *   yaw eases toward the camera by `1 - exp(-damping * deltaSeconds)` per call, so the motion
   *   is the same at 60, 72 or 90 Hz. Without damping or without a delta it snaps. The first call
   *   always snaps, so a panel never swings in from a stale angle.
   *
   * When the turned Container is the tree root that owns the shared batches, the batched fills
   * and glyphs inherit the turn through the scene graph and no batch slot is rewritten (see
   * `syncAfterMove`); a nested Container resyncs its subtree instead.
   *
   * @param camera - The camera to face; only its world position is read.
   * @param deltaSeconds - Seconds since the previous call, used only for yaw damping.
   */
  updateBillboards(camera: Object3D, deltaSeconds = 0): void {
    // Cache the host's current viewer before pointer updates; never infer head position from a hand ray.
    if (this.params.handleDragMode === 'viewer-distance') {
      camera.getWorldPosition(this.handleViewerWorld);
      this.handleHasViewer = true;
    }
    if (this.params.billboard === 'yaw') {
      this.updateYaw(camera, deltaSeconds);
    } else if (this.params.billboard) {
      camera.getWorldPosition(this.billboardTarget);
      if (!this.hasBillboardTarget || !this.lastBillboardTarget.equals(this.billboardTarget)) {
        this.object3D.lookAt(this.billboardTarget);
        this.syncAfterMove(); // rotation changed
        this.lastBillboardTarget.copy(this.billboardTarget);
        this.hasBillboardTarget = true;
      }
    }
    for (const child of this.children) {
      if (child instanceof Container) child.updateBillboards(camera, deltaSeconds);
    }
  }

  /** Eases this Container's yaw toward the camera; see `updateBillboards`. Allocation-free: reuses this Container's own scratch vector and writes `rotation.y` only. */
  private updateYaw(camera: Object3D, deltaSeconds: number): void {
    camera.getWorldPosition(this.billboardTarget);
    // The yaw is measured in the parent's space, so a rotated or scaled ancestor does not skew it.
    this.object3D.parent?.worldToLocal(this.billboardTarget);
    const dx = this.billboardTarget.x - this.object3D.position.x;
    const dz = this.billboardTarget.z - this.object3D.position.z;
    // Directly above or below the panel there is no yaw to aim at; hold the current one.
    if (Math.abs(dx) < YAW_EPSILON && Math.abs(dz) < YAW_EPSILON) return;
    const targetYaw = Math.atan2(dx, dz); // +Z is the face that looks at the target, as in lookAt
    if (!this.hasYaw) {
      this.yaw = targetYaw;
      this.hasYaw = true;
    } else {
      // The shortest signed turn, so crossing +-PI never spins the long way round.
      const diff = Math.atan2(Math.sin(targetYaw - this.yaw), Math.cos(targetYaw - this.yaw));
      const damping = this.params.billboardDamping ?? 0;
      const alpha = damping > 0 && deltaSeconds > 0 ? 1 - Math.exp(-damping * deltaSeconds) : 1;
      // Settle exactly once the remaining turn is invisible, so a still camera costs nothing.
      this.yaw = Math.abs(diff) * (1 - alpha) < YAW_EPSILON ? targetYaw : this.yaw + diff * alpha;
    }
    if (this.object3D.rotation.y === this.yaw) return; // already there: no matrix or batch work
    this.object3D.rotation.y = this.yaw;
    this.syncAfterMove();
  }

  /**
   * Moves this Container to `(x, y, z)` in its parent's space (the space of `params.position`)
   * and brings transforms up to date with the same cheap synchronization a drag uses: for the
   * tree's root nothing stored in a batch is rewritten, so this performs no layout and no
   * per-instance writes and allocates nothing. Does not notify `onHandleMove` (only a drag does),
   * so a host can reposition from its own frame loop without a feedback loop. Does not touch a
   * drag in progress: the drag keeps applying its own deltas on top of the new position.
   *
   * @param x - New x.
   * @param y - New y.
   * @param z - New z.
   */
  setPosition(x: number, y: number, z: number): void {
    const position = this.object3D.position;
    // Skip an identical pose, so a host that sets its target every frame costs nothing when still.
    if (position.x === x && position.y === y && position.z === z) return;
    position.set(x, y, z);
    this.syncAfterMove();
  }

  /**
   * Brings transforms up to date after this Container's own position or rotation changed.
   * The shared batches hang off the tree root (see `findTreeRoot`) and their instance matrices
   * are stored relative to it, so when this Container IS that root nothing stored in a batch has
   * changed: the scene graph moves the batch meshes, the dynamic glyph runs and the collision
   * proxies, and only the world matrices need refreshing for the next hit test. Any other
   * Container moves relative to the batch owner, so its subtree's slots must be rewritten.
   */
  private syncAfterMove(): void {
    if (findTreeRoot(this.object3D) === this.object3D) this.object3D.updateMatrixWorld(true);
    else this.refreshBatchTransforms();
  }

  /**
   * Recomputes this Container's own `matrixWorld` (and, transitively, every
   * descendant's), then rewrites its fill's current world transform into
   * its batch slot, if it has one, and recurses into every child so any
   * nested fill anywhere in the subtree stays in sync too. See this
   * method's own doc comment on `Node` for why this is needed at all —
   * called automatically after layout (`render`), a handle drag
   * (`dragHandleTo`), or a billboard rotation (`updateBillboards`); callers
   * never need to call this themselves. See `Node.refreshBatchTransforms`'s
   * own doc comment for `matrixWorldFresh`.
   */
  override refreshBatchTransforms(matrixWorldFresh = false): void {
    if (!matrixWorldFresh) this.object3D.updateMatrixWorld(true);
    this.writeFillTransform();
    // updateMatrixWorld(true) above (or the caller's own, if matrixWorldFresh) already recursed
    // through every descendant's matrixWorld, so every child resyncs with matrixWorldFresh=true —
    // none of them need to redo that walk themselves.
    for (const child of this.children) child.refreshBatchTransforms(true);
  }

  /** Writes this fill's slot transform from the already-fresh `matrixWorld`; a no-op without a batched fill. */
  private writeFillTransform(): void {
    if (!this.fillSlot) return;
    const batch = this.fillBatch();
    // The batch's own Object3D (batch.mesh.parent) is parented at the Container tree's root —
    // see findTreeRoot's own doc comment — so every instance's matrix must be expressed relative
    // to THAT root, not the full world matrix: the root's own transform (a billboard rotation, a
    // root-level drag) is already applied once, for free, via the batch mesh's own ordinary
    // scene-graph parenting under it. Writing a full world matrix here would double-apply it.
    const root = batch.mesh.parent!;
    scratchMatrix.copy(root.matrixWorld).invert().multiply(this.object3D.matrixWorld);
    batch.setTransform(this.fillSlot, scratchMatrix);
  }

  /** Destroys every descendant, then frees this Container's fill (batched or not) before detaching it from the scene graph, so a destroyed Container's subtree doesn't keep occupying batch capacity — or leaking geometry/materials — forever. */
  override destroy(): void {
    // Snapshot first: children release their own batch slots and resources, which a live iteration
    // over the array would not tolerate if any destroy ever edited it.
    for (const child of [...this.children]) child.destroy();
    this.handleDragging = false; // a drag still held can no longer move a destroyed panel
    this.pressHandle = null;
    if (this.fillSlot) {
      this.fillBatch().free(this.fillSlot);
      this.fillSlot = null;
    }
    if (this.unbatchedFill) {
      this.unbatchedFill.mesh.geometry.dispose();
      (this.unbatchedFill.mesh.material as MeshBasicMaterial).dispose();
      this.unbatchedFill = null;
    }
    if (this.handleBorder) {
      this.handleBorder.outer.geometry.dispose();
      this.handleBorder.outerMaterial.dispose();
      if (this.handleBorder.inner) {
        this.handleBorder.inner.geometry.dispose();
        (this.handleBorder.inner.material as MeshBasicMaterial).dispose();
      }
      for (const strip of [
        this.handleBorder.collisionTop,
        this.handleBorder.collisionBottom,
        this.handleBorder.collisionLeft,
        this.handleBorder.collisionRight,
      ]) {
        strip.geometry.dispose();
        (strip.material as MeshBasicMaterial).dispose();
      }
    }
    super.destroy();
  }

  /**
   * Raycasts this Container's handle border's collision proxy — its 4
   * invisible box strips, never the visible ring mesh itself (see
   * `HandleBorder`'s own doc comment for why they're separate). Always
   * `false` if `params.handle` wasn't set (no border exists), and — by
   * construction, since the collision strips only cover a thin frame
   * around the outer edge — always `false` for a ray that lands anywhere
   * in this Container's interior, so clicking the rest of the Container
   * never starts a drag.
   */
  hitTestHandle(raycaster: Raycaster): boolean {
    const border = this.handleBorder;
    if (!border) return false;
    const hits = raycaster.intersectObject(border.collision, true);
    const built = border.fadeBuilt;
    if (!built) return hits.length > 0;
    // The strips are a rectangle frame; the faded ring is rounded, so a hit in the square corner
    // outside the arc must not grab the panel.
    return hits.some(hit => {
      this.object3D.worldToLocal(this.handleHitLocal.copy(hit.point));
      return insideRoundedRect(this.handleHitLocal.x, this.handleHitLocal.y, built);
    });
  }

  /**
   * Repaints the handle border's OUTER band (never the inner line, which is a constant accent
   * color — see `DEFAULT_HANDLE_BORDER_WIDTH`'s own doc comment) to match its current hover/drag
   * state — `handleHoverColor` while either hovered OR dragging, `handleColor` otherwise.
   * Dragging takes priority over (and is independent of) the live hover state deliberately: a
   * raycaster can easily drift off the handle's own hit region mid-drag (a fast pointer/
   * controller move can still overshoot it even though the region is generously sized) without
   * the drag actually ending — the border should stay pinned to its "actively interacting" color
   * for the ENTIRE drag regardless, not flicker back to its resting color every time hover
   * happens to miss.
   */
  private repaintHandleBorder(): void {
    if (!this.handleBorder) return;
    const border = this.handleBorder;
    const color =
      this.handleDragging || this.handleHovered ? border.hoverColor : border.defaultColor;
    if (border.fadeEnd) {
      // The faded ring is vertex-colored, so a state change recolors its few vertices in place.
      setGradedFrameColors(border.outer.geometry, fadeColors(border, color));
    } else {
      border.outerMaterial.color.copy(color);
    }
  }

  /** Updates the handle border's own tracked hover state and repaints it — see `repaintHandleBorder`'s own doc comment for the exact color rule. A no-op if unchanged, and a no-op entirely if this Container wasn't built with `handle: true`. */
  setHovered(hovered: boolean): void {
    if (!this.handleBorder || hovered === this.handleHovered) return;
    this.handleHovered = hovered;
    this.repaintHandleBorder();
  }

  /** Begins a handle drag — a no-op if `params.handle` wasn't set. Repaints immediately to the drag color (see `repaintHandleBorder`), rather than waiting for the next hover update, so the border reacts the instant a drag actually starts. */
  startHandleDrag(raycaster: Raycaster): void {
    if (!this.handleBorder) return;
    // Distance-constrained dragging needs a current viewer supplied by the host's update path.
    if (this.params.handleDragMode === 'viewer-distance') {
      if (!this.captureViewerDistanceDrag(raycaster)) return;
    } else {
      // Preserve the default planar interaction for existing applications.
      this.captureHandlePlane();
      this.handleHasLastPoint = this.intersectHandlePlane(raycaster, this.handleLastLocalPoint);
    }
    this.handleDragging = true;
    this.repaintHandleBorder();
  }

  /**
   * While dragging, applies the ray's movement directly to this Container's
   * own `position` — translate-only (rotation/scale never follow the
   * drag). The delta is computed in the parent's local space, not world
   * space, so a dragged panel tracks the pointer correctly even inside a
   * scaled or rotated ancestor. A no-op if not currently dragging, or if
   * the ray doesn't hit this Container's own plane (parallel, in
   * principle).
   */
  dragHandleTo(raycaster: Raycaster): void {
    if (!this.handleDragging) return;
    // This mode calculates an absolute target from the grab, so no plane or incremental hit is involved.
    if (this.params.handleDragMode === 'viewer-distance') {
      this.dragAtViewerDistance(raycaster);
      return;
    }
    // Discard the old baseline after an invalid ray, so recovery cannot apply a catch-up jump.
    if (!this.intersectHandlePlane(raycaster, this.handleDragPoint)) {
      this.handleHasLastPoint = false;
      return;
    }
    if (this.handleHasLastPoint) {
      const dx = this.handleDragPoint.x - this.handleLastLocalPoint.x;
      const dy = this.handleDragPoint.y - this.handleLastLocalPoint.y;
      const dz = this.handleDragPoint.z - this.handleLastLocalPoint.z;
      // A pointer event that did not move the handle is not a movement: no sync, no report.
      if (dx !== 0 || dy !== 0 || dz !== 0) {
        this.object3D.position.x += dx;
        this.object3D.position.y += dy;
        this.object3D.position.z += dz;
        this.syncAfterMove(); // position changed
        // After the transforms are current, so the observer can hit-test or read world matrices.
        this.params.onHandleMove?.(this.object3D.position);
      }
    }
    this.handleLastLocalPoint.copy(this.handleDragPoint);
    this.handleHasLastPoint = true;
  }

  /** Ends a handle drag — a no-op if one wasn't in progress. Repaints back to the resting/hover color (see `repaintHandleBorder`), reflecting whatever the real hover state actually is now. */
  endHandleDrag(): void {
    this.handleDragging = false;
    this.pressHandle = null;
    this.handleHasLastPoint = false;
    this.repaintHandleBorder();
  }

  /** `Interactive.updateHover` — see that interface's own doc comment. A safe no-op for a Container built without `handle: true` (see `hitTestHandle`'s own doc comment), so every Container implements this uniformly regardless of whether it actually has a handle. */
  updateHover(raycasters: readonly Raycaster[]): void {
    this.setHovered(raycasters.some(raycaster => this.hitTestHandle(raycaster)));
  }

  /** `Interactive.tryPress` — see that interface's own doc comment. Only this Container's own drag-handle border is a pressable zone; its fill/interior never is (see `hitTestHandle`'s own doc comment) — a safe no-op (returns `null`) for a Container built without `handle: true`. */
  tryPress(raycaster: Raycaster): PressHandle | null {
    if (this.handleDragging || !this.hitTestHandle(raycaster)) return null; // one drag state per handle
    this.startHandleDrag(raycaster);
    // An unavailable viewer cannot start the opted-in distance-constrained gesture.
    if (!this.handleDragging) return null;
    const handle = createPressHandle(
      {
        onDragTo: rc => this.dragHandleTo(rc),
        onPressEnd: () => this.endHandleDrag(),
        onPressCancel: () => this.endHandleDrag(),
      },
      candidate => candidate === this.pressHandle
    );
    this.pressHandle = handle;
    return handle;
  }

  /**
   * Computes layout for this Container and every node nested inside it —
   * every node kind participates in layout now (`Container`, `Text`,
   * `DynamicText`, `Button`, `Icon`, `Slider`, `Checkbox`, and `Select`) —
   * then rebuilds/repositions each one to match. Call this once after
   * building a subtree, and again after any
   * structural change — there's no automatic dirty-tracking yet, so every
   * call recomputes the whole subtree from here down.
   */
  render(): void {
    const layoutNodeOf = new Map<Node, LayoutNode>();
    const layoutRoot = this.toLayoutNode(layoutNodeOf);
    const rects = computeLayout(layoutRoot, ROOT_AVAILABLE_SIZE, ROOT_AVAILABLE_SIZE);
    this.applyRootLayout(layoutNodeOf, rects);
    // Every positioned child's batched fill (see RoundedRectBatch) is a separate top-level
    // object, not a literal child of object3D, so it needs its world transform explicitly
    // resynced after layout — it doesn't inherit position updates through the scene graph the
    // way a plain child Mesh would.
    this.refreshBatchTransforms();
  }

  /**

   * `Node.toLayoutNode` — see that method's own doc comment. Every layout-participating child contributes its own node; a child that opts out (returns `null`) is filtered out below.

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    const node: LayoutNode = {
      style: this.layoutStyle,
      children: this.children
        .map(child => child.toLayoutNode(layoutNodeOf))
        .filter((child): child is LayoutNode => child !== null),
    };
    layoutNodeOf.set(this, node);
    return node;
  }

  /** The root's own position is app-controlled (`params.position`), so unlike `applyOwnLayout`, this never repositions `this.object3D` — only its visual fill and children. */
  private applyRootLayout(layoutNodeOf: Map<Node, LayoutNode>, rects: Map<LayoutNode, Rect>): void {
    const rect = rects.get(layoutNodeOf.get(this)!)!;
    this.finishLayout(layoutNodeOf, rects, rect);
  }

  /**
   * A Container's own further layout, once its parent has positioned it:
   * rebuild its visual fill, then position and recurse into every
   * layout-participating child.
   *
   * @internal
   */
  override applyOwnLayout(layoutNodeOf: Map<Node, LayoutNode>, rects: Map<LayoutNode, Rect>): void {
    const rect = rects.get(layoutNodeOf.get(this)!)!;
    this.finishLayout(layoutNodeOf, rects, rect);
  }

  /**
   * Shared tail of both `applyRootLayout` and `applyOwnLayout`: rebuild this
   * Container's own visual fill at `rect`, then position and recurse into
   * every layout-participating child. Factored out so the root case (which
   * skips repositioning `this.object3D` itself) and the nested case (which
   * doesn't) can each do their own thing first and still share this part.
   */
  private finishLayout(
    layoutNodeOf: Map<Node, LayoutNode>,
    rects: Map<LayoutNode, Rect>,
    rect: Rect
  ): void {
    this.updateVisual(rect);
    for (const child of this.children) {
      // Every child gets this container's own resolved size, regardless of whether it
      // participates in layout at all — the only thing a layout-opted-out child like Polygon
      // needs to position/size itself (see Node.applyContainerSize's own doc comment).
      child.applyContainerSize(rect.width, rect.height);
      const childLayoutNode = layoutNodeOf.get(child);
      if (!childLayoutNode) continue; // this child kind doesn't participate in layout yet
      positionRelativeTo(child.object3D, rects.get(childLayoutNode)!, rect);
      child.applyOwnLayout(layoutNodeOf, rects);
    }
  }

  /**
   * Updates this Container's fill at its resolved size (allocating a batch
   * slot the first time, or resizing/repainting its existing one — never a
   * dispose-and-rebuild, unlike the old one-mesh-per-Container approach
   * this replaced), or frees it if `backgroundColor` is unset. A
   * `batched: false` Container (see `InternalContainerParams`) builds its
   * own individually-meshed fill instead, following that same old
   * approach exactly (a real `Mesh` child, resized/repainted in place, no
   * batch slot at all). Also resizes its handle border (if any) to match.
   */
  private updateVisual(rect: Rect): void {
    if (this.handleBorder) {
      // Same corner radius the fill below uses, so a rounded panel's handle border isn't
      // squared-off relative to it — see HandleBorder's own doc comment.
      resizeHandleBorder(
        this.handleBorder,
        rect.width,
        rect.height,
        this.params.borderRadius ?? 0,
        this.handleDragging || this.handleHovered
          ? this.handleBorder.hoverColor
          : this.handleBorder.defaultColor
      );
    }

    if (!this.params.backgroundColor) {
      // A pure layout wrapper costs nothing to render — free any fill this Container used to have.
      if (this.fillSlot) {
        this.fillBatch().free(this.fillSlot);
        this.fillSlot = null;
      }
      if (this.unbatchedFill) {
        this.object3D.remove(this.unbatchedFill.mesh);
        this.unbatchedFill.mesh.geometry.dispose();
        (this.unbatchedFill.mesh.material as MeshBasicMaterial).dispose();
        this.unbatchedFill = null;
      }
      return;
    }

    const { color, opacity } = parseColor(this.params.backgroundColor);
    this.fillOpacity = opacity;
    const radius = this.params.borderRadius ?? 0;

    if (this.batched) {
      // A fill that changed between opaque and translucent leaves its old batch and joins the other.
      if (this.fillSlot && opacity < 1 !== this.fillTranslucent) {
        this.fillBatch().free(this.fillSlot);
        this.fillSlot = null;
      }
      if (!this.fillSlot) this.allocateFill(rect.width, rect.height, radius, opacity < 1);
      else this.fillBatch().resize(this.fillSlot, rect.width, rect.height, radius);
      this.fillBatch().setColor(this.fillSlot!, color, opacity);
      return;
    }

    if (!this.unbatchedFill) {
      const mesh = new Mesh(
        createRoundedRectGeometry(rect.width, rect.height, radius),
        new MeshBasicMaterial({ color })
      );
      applyFillBlend(mesh.material as MeshBasicMaterial, opacity);
      this.object3D.add(mesh);
      this.unbatchedFill = {
        mesh,
        color: color.clone(),
        opacity,
        width: rect.width,
        height: rect.height,
        radius,
      };
      return;
    }

    this.unbatchedFill.mesh.geometry.dispose();
    this.unbatchedFill.mesh.geometry = createRoundedRectGeometry(rect.width, rect.height, radius);
    const material = this.unbatchedFill.mesh.material as MeshBasicMaterial;
    material.color.copy(color);
    applyFillBlend(material, opacity);
    this.unbatchedFill.color.copy(color);
    this.unbatchedFill.opacity = opacity;
    this.unbatchedFill.width = rect.width;
    this.unbatchedFill.height = rect.height;
    this.unbatchedFill.radius = radius;
  }

  /** Allocates the fill slot in the batch matching `translucent`. */
  private allocateFill(width: number, height: number, radius: number, translucent: boolean): void {
    this.fillTranslucent = translucent;
    this.fillSlot = this.fillBatch().allocate(width, height, radius);
  }

  /** Captures viewer radius, controller-ray depth and the off-center grab offset in world space. */
  private captureViewerDistanceDrag(raycaster: Raycaster): boolean {
    // Calling the host update path before input is required; no implicit fallback to a different model.
    if (!this.handleHasViewer) return false;
    this.object3D.getWorldPosition(this.handleCandidateWorld);
    this.handleViewerRadius = this.handleCandidateWorld.distanceTo(this.handleViewerWorld);

    // A panel at the eye or behind the controller has no useful pointing depth for this gesture.
    this.handleGrabOffsetWorld.copy(this.handleCandidateWorld).sub(raycaster.ray.origin);
    this.handleRayDistance = this.handleGrabOffsetWorld.dot(raycaster.ray.direction);
    if (
      !Number.isFinite(this.handleViewerRadius) ||
      this.handleViewerRadius < 1e-6 ||
      !Number.isFinite(this.handleRayDistance) ||
      this.handleRayDistance <= 0
    )
      return false;

    // P0 = O0 + t0*d0 + offset: grabbing an edge does not snap the panel center onto the ray.
    this.handleGrabOffsetWorld.addScaledVector(raycaster.ray.direction, -this.handleRayDistance);
    return true;
  }

  /** Projects a controller-driven candidate onto the sphere of captured radius around the viewer. */
  private dragAtViewerDistance(raycaster: Raycaster): void {
    // The absolute candidate has no ray/plane division and cannot accumulate numerical drag drift.
    this.handleCandidateWorld
      .copy(raycaster.ray.direction)
      .multiplyScalar(this.handleRayDistance)
      .add(raycaster.ray.origin)
      .add(this.handleGrabOffsetWorld)
      .sub(this.handleViewerWorld);
    const lengthSquared = this.handleCandidateWorld.lengthSq();

    // At the sphere center there is no direction to use; leave the last valid position intact.
    if (!Number.isFinite(lengthSquared) || lengthSquared < 1e-12) return;
    this.handleCandidateWorld
      .multiplyScalar(this.handleViewerRadius / Math.sqrt(lengthSquared))
      .add(this.handleViewerWorld);

    // Keep the world-meter constraint even under a transformed parent, without introducing a wrapper.
    this.object3D.parent?.worldToLocal(this.handleCandidateWorld);
    if (this.object3D.position.distanceToSquared(this.handleCandidateWorld) < 1e-20) return;

    // The root owner moves its batches through the scene graph; only genuine movement notifies the host.
    this.setPosition(
      this.handleCandidateWorld.x,
      this.handleCandidateWorld.y,
      this.handleCandidateWorld.z
    );
    this.params.onHandleMove?.(this.object3D.position);
  }

  /**
   * Freezes the drag plane (through this Container's current world position, facing its own local
   * +Z) for the whole drag. Rebuilding it per sample would let `billboard: 'yaw'` turning the root
   * change the plane between two hits, so a stationary ray would still translate the root.
   */
  private captureHandlePlane(): void {
    this.handleNormal
      .set(0, 0, 1)
      .applyQuaternion(this.object3D.getWorldQuaternion(this.handleQuaternion));
    this.object3D.getWorldPosition(this.handleOrigin);
    this.handlePlane.setFromNormalAndCoplanarPoint(this.handleNormal, this.handleOrigin);
  }

  /**
   * Intersects `raycaster`'s ray against the drag plane frozen by `captureHandlePlane` (this
   * Container's own world-space plane facing its local +Z, the same "front" every other node's
   * fill/content faces), writing the hit point — converted into this
   * Container's PARENT's local space, the same space `object3D.position`
   * lives in — into `target`. Returns whether the ray actually hit the
   * plane at all (`false` if the ray is parallel to it or within
   * `MIN_HANDLE_RAY_COSINE` of parallel) — `target` is left untouched in that case. Writes into a
   * caller-provided `target` rather than returning a new `Vector3`, and
   * uses this Container's own scratch fields for every intermediate, so a
   * drag firing on every pointermove allocates nothing.
   */
  private intersectHandlePlane(raycaster: Raycaster, target: Vector3): boolean {
    // A grazing ray turns a tiny pointer motion into a huge translation, so treat it as a miss.
    if (Math.abs(raycaster.ray.direction.dot(this.handlePlane.normal)) < MIN_HANDLE_RAY_COSINE) {
      return false;
    }
    if (!raycaster.ray.intersectPlane(this.handlePlane, target)) return false;
    if (this.object3D.parent) this.object3D.parent.worldToLocal(target);
    return true;
  }

  /** Records a newly-created child so `childNodes` reflects it, then returns it to the caller. */
  private track<T extends Node>(child: T): T {
    this.children.push(child);
    child.owner = this;
    return child;
  }

  /**
   * Drops a destroyed child from this Container's child list, so later layout passes and
   * `childNodes` no longer see it (its batch slots are already freed).
   *
   * @internal
   */
  removeChildNode(child: Node): void {
    const index = this.children.indexOf(child);
    if (index >= 0) this.children.splice(index, 1);
  }
}
